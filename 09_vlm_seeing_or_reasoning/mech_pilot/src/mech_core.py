# ==== mech_core.py : mechanistic pilot (temporal localization, patching, steering), Qwen2.5-VL-3B, Kaggle T4 x2 ====
# The pilot's src/pidvlm.py is inlined before this file (load_frames, render, canvas_hw, _scale_box, expand_box, _ibox,
# SYSTEM, IMG_W). load_model / build_inputs / set_determinism are copied unchanged from walk_pilot/src/walk_s1_kernel.py
# (= seeing_or_reasoning/src/sor_score.py, qwen path, D14 fp32 head, D24 determinism).
#
# Layer convention: l = 0 is the input to decoder block 1 (token embeddings with the visual-merger outputs scattered in);
# l = 1..36 is the output of decoder block l, before the final norm.
# A pass is split at <|vision_end|>: one prefill over [system, video] (cached), then short text continuations
# ("suffixes") that reuse the cache. Validated against the frozen full pass in the smoke stage (gate V1).
import copy, glob, json, math, os, subprocess, sys, threading, time
import multiprocessing as mp

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==4.51.3", "accelerate==1.6.0"], check=True)
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")   # D24
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import numpy as np  # noqa: E402
import torch  # noqa: E402

OUT = "/kaggle/working"
MODEL_ID, MODEL_REV = "Qwen/Qwen2.5-VL-3B-Instruct", "66285546d2b821cf421d4f5eb2576359d3770cd3"
WIDTH = 672
NBLK = 36
NL = NBLK + 1                      # l = 0..36
T0 = time.time()


def say(*a):
    print(*a, flush=True)
    with open(os.path.join(OUT, "run_log.txt"), "a") as f:
        print(*a, file=f)


def find(name):
    hits = sorted(glob.glob(f"/kaggle/input/**/{name}", recursive=True), key=len)
    return hits[0] if hits else None


def jl(p):
    return [json.loads(l) for l in open(p)]


# ------------------------------------------------------------------ GPU monitor (utilization / memory every 30 s)
def gpu_monitor(stop_evt, path=os.path.join(OUT, "gpu_log.csv"), every=30):
    with open(path, "a") as f:
        f.write("timestamp,index,name,util_gpu_pct,mem_used_mib,mem_total_mib,power_w\n")
    while not stop_evt.is_set():
        q = subprocess.run(["nvidia-smi", "--query-gpu=timestamp,index,name,utilization.gpu,memory.used,memory.total,power.draw",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
        with open(path, "a") as f:
            f.write(q)
        stop_evt.wait(every)


# ------------------------------------------------------------------ data
META = json.load(open(find("mech_meta.json")))
TEXTS = META["texts"]


def frames_root(samples_name):
    hits = glob.glob(f"/kaggle/input/**/{samples_name}", recursive=True)
    assert hits, f"missing {samples_name}"
    ds = os.path.dirname(sorted(hits, key=len)[0])
    ext = os.path.join(ds, "frames", "frames")                       # Kaggle auto-extracts frames.tar (WP-09)
    if os.path.isdir(ext):
        return ds, ext
    if os.path.exists(os.path.join(ds, "frames.tar")):
        dest = f"/tmp/fr_{samples_name.split('_')[1]}"
        if not os.path.isdir(os.path.join(dest, "frames")):
            os.makedirs(dest, exist_ok=True)
            subprocess.run(["tar", "-xf", os.path.join(ds, "frames.tar"), "-C", dest], check=True)
        return ds, os.path.join(dest, "frames")
    hits = sorted(glob.glob(os.path.join(ds, "*", "frames", "w672")))
    assert hits, os.listdir(ds)
    return ds, os.path.dirname(hits[0])


SPLIT_FILES = {"train": "samples_train_S1.jsonl", "val": "samples_val_S1.jsonl", "test": "samples_test_S1.jsonl"}
ROWS, FRD = {}, {}


def load_split(split):
    if split in ROWS:
        return
    ds, fr = frames_root(SPLIT_FILES[split])
    ROWS[split] = {r["ped"]: r for r in jl(os.path.join(ds, SPLIT_FILES[split]))}
    FRD[split] = fr
    import hashlib
    sha = hashlib.sha256(open(os.path.join(ds, SPLIT_FILES[split]), "rb").read()).hexdigest()
    assert sha == META["samples_sha256"][split], f"DATA GATE: {split} samples sha {sha} != {META['samples_sha256'][split]}"
    say(f"data gate passed: {split} {len(ROWS[split])} rows, frames {fr}")


def raw_frames(split, ped):
    r = ROWS[split][ped]
    return load_frames(FRD[split], r, WIDTH), r


# ------------------------------------------------------------------ frozen scorer pieces (sor_score.py, qwen path)
def load_model(dev):
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        MODEL_ID, revision=MODEL_REV, torch_dtype=torch.float16, attn_implementation="sdpa").to(dev).eval()
    proc = AutoProcessor.from_pretrained(MODEL_ID, revision=MODEL_REV)
    lm, head = model.model, model.lm_head
    lm.norm.float()
    lm.norm.register_forward_pre_hook(lambda m, args: (args[0].float(), *args[1:]))
    head.weight = torch.nn.Parameter(head.weight.detach().clone().float(), requires_grad=False)
    if head.bias is not None:
        head.bias = torch.nn.Parameter(head.bias.detach().clone().float(), requires_grad=False)
    emb = model.get_input_embeddings()
    assert emb.weight.dtype == torch.float16 and head.weight.data_ptr() != emb.weight.data_ptr()
    return model, proc


def chat_of(proc, text):
    msgs = [{"role": "system", "content": [{"type": "text", "text": SYSTEM}]},
            {"role": "user", "content": [{"type": "video"}, {"type": "text", "text": text}]}]
    return proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def build_inputs(proc, frames_bgr, text, dev):
    vid = np.stack([f[:, :, ::-1] for f in frames_bgr])
    chat = chat_of(proc, text)
    return chat, proc(text=[chat], videos=[vid], fps=30.0, return_tensors="pt").to(dev)


def set_determinism(on):
    torch.backends.cudnn.benchmark = not on and torch.backends.cudnn.benchmark
    torch.backends.cudnn.deterministic = bool(on)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if on:
        torch.use_deterministic_algorithms(True, warn_only=True)


# ------------------------------------------------------------------ target-box cells on the merged token grid
def box_cells(row, grid, ip):
    """Per temporal group t: raw = merged-grid cells overlapped by the target box in frames 2t, 2t+1 (resized-frame
    coordinates); person = raw dilated by 1 merged cell (8-neighbourhood) = walk-pilot Site A; scene = the rest."""
    T, H, W = [int(x) for x in grid]
    ps, ms, tps = ip.patch_size, ip.merge_size, ip.temporal_patch_size
    Hm, Wm = H // ms, W // ms
    ch, cw = canvas_hw(WIDTH)
    sy, sx = (H * ps) / ch, (W * ps) / cw
    cell = ps * ms
    sc = WIDTH / IMG_W
    raw_l, person_l = [], []
    for t in range(T):
        cells = set()
        for f in range(t * tps, min((t + 1) * tps, len(row["boxes"]))):
            b = _scale_box(row["boxes"][f], sc)
            x1, x2, y1, y2 = b[0] * sx, b[2] * sx, b[1] * sy, b[3] * sy
            c1, c2 = max(0, math.floor(x1 / cell)), min(Wm - 1, math.ceil(x2 / cell) - 1)
            r1, r2 = max(0, math.floor(y1 / cell)), min(Hm - 1, math.ceil(y2 / cell) - 1)
            c2, r2 = max(c1, c2), max(r1, r2)
            cells |= {(r, c) for r in range(r1, r2 + 1) for c in range(c1, c2 + 1)}
        dil = {(r + dr, c + dc) for (r, c) in cells for dr in (-1, 0, 1) for dc in (-1, 0, 1)
               if 0 <= r + dr < Hm and 0 <= c + dc < Wm}
        raw_l.append(sorted(cells))
        person_l.append(sorted(dil))
    info = dict(T=T, H=H, W=W, Hm=Hm, Wm=Wm, patch=ps, merge=ms, temporal_patch=tps, cell_px=cell,
                resized_hw=[H * ps, W * ps], canvas_hw=[ch, cw])
    return raw_l, person_l, info


# ------------------------------------------------------------------ visual counterfactuals (B2)
def paste_person(rec_frames, rec_row, don_frames, don_row, mode):
    """mode 'donor': the donor's expanded box crop (10% margin) resized into the recipient's expanded box, per frame.
    mode 'self': the recipient's own crop resized to the donor crop size and back (same resampling path, own content).
    Done on raw canvas frames, before the red box is drawn. Returns (frames, n_skipped_frames)."""
    import cv2
    H, W = canvas_hw(WIDTH)
    sc = WIDTH / IMG_W
    out, skipped = [], 0
    for k in range(len(rec_frames)):
        im = rec_frames[k].copy()
        rx1, ry1, rx2, ry2 = _ibox(expand_box(_scale_box(rec_row["boxes"][k], sc)), H, W)
        dx1, dy1, dx2, dy2 = _ibox(expand_box(_scale_box(don_row["boxes"][k], sc)), H, W)
        rw, rh, dw, dh = rx2 - rx1, ry2 - ry1, dx2 - dx1, dy2 - dy1
        if min(rw, rh, dw, dh) <= 1:
            out.append(im); skipped += 1
            continue
        if mode == "donor":
            patch = cv2.resize(don_frames[k][dy1:dy2, dx1:dx2], (rw, rh), interpolation=cv2.INTER_LINEAR)
        else:
            own = rec_frames[k][ry1:ry2, rx1:rx2]
            patch = cv2.resize(cv2.resize(own, (dw, dh), interpolation=cv2.INTER_LINEAR), (rw, rh),
                               interpolation=cv2.INTER_LINEAR)
        im[ry1:ry2, rx1:rx2] = patch
        out.append(im)
    return out, skipped


# ------------------------------------------------------------------ hooks: one manager, configured per pass
class Hooks:
    """cfg = None -> hooks do nothing. cfg['patch'] = {l: (idx LongTensor, vals [n, d])} overwrites h[0, idx] at layer l
    (l = 0 via a pre-hook on block 1). cfg['add'] = {l: (idx, vec [d])} adds vec to h[0, idx]. cfg['cap'] = list of
    callables f(l, h) run after the patch/add. Writes are in place on the fp16 residual stream."""

    def __init__(self, model):
        self.layers = model.model.layers
        assert len(self.layers) == NBLK, len(self.layers)
        self.cfg = None
        self.h = [self.layers[0].register_forward_pre_hook(self._pre)]
        for i, l in enumerate(self.layers):
            self.h.append(l.register_forward_hook(self._mk(i + 1)))

    def _act(self, ell, h):
        c = self.cfg
        p = c.get("patch")
        if p is not None and ell in p:
            idx, vals = p[ell]
            h[0, idx] = vals.to(h.dtype)
        a = c.get("add")
        if a is not None and ell in a:
            idx, v = a[ell]
            h[0, idx] += v.to(h.dtype)
        for f in c.get("cap", ()):
            f(ell, h)

    def _pre(self, m, args):
        if self.cfg is not None:
            self._act(0, args[0])
        return None

    def _mk(self, ell):
        def f(m, a, out):
            if self.cfg is not None:
                self._act(ell, out[0] if isinstance(out, tuple) else out)
            return None
        return f


class Engine:
    def __init__(self, k):
        from transformers import DynamicCache
        self.DynamicCache = DynamicCache
        self.dev = torch.device(f"cuda:{k}")
        set_determinism(True)
        self.model, self.proc = load_model(self.dev)
        self.tk = self.proc.tokenizer
        ids = {w: self.tk.encode(w, add_special_tokens=False) for w in ("Yes", "No")}
        assert len(ids["Yes"]) == 1 and len(ids["No"]) == 1
        self.yes, self.no = ids["Yes"][0], ids["No"][0]
        self.vid_id = self.model.config.video_token_id
        self.ve_id = self.tk.convert_tokens_to_ids("<|vision_end|>")
        self.hk = Hooks(self.model)
        self._sfx_cache = {}

    # ---- inputs
    def suffix_ids(self, text):
        if text not in self._sfx_cache:
            chat = chat_of(self.proc, text)
            i = chat.index("<|vision_end|>") + len("<|vision_end|>")
            self._sfx_cache[text] = (chat[:i], torch.tensor(self.tk.encode(chat[i:], add_special_tokens=False),
                                                              device=self.dev))
        return self._sfx_cache[text]

    def prepare(self, frames_rendered, row, check_text=None):
        """Process the video once (with the R0-C2 YN text). Returns a dict with the prefix inputs and token groups."""
        text = check_text or TEXTS["cross_YN"]
        chat, inp = build_inputs(self.proc, frames_rendered, text, self.dev)
        ids = inp["input_ids"][0]
        ve = (ids == self.ve_id).nonzero().flatten()
        assert len(ve) == 1, ve
        P = int(ve[0]) + 1
        pos = (ids == self.vid_id).nonzero().flatten()
        raw, person, info = box_cells(row, inp["video_grid_thw"][0].tolist(), self.proc.image_processor)
        T, Hm, Wm = info["T"], info["Hm"], info["Wm"]
        hw = Hm * Wm
        assert len(pos) == T * hw and int(pos[-1] - pos[0]) + 1 == len(pos) and int(pos[-1]) == P - 2, (len(pos), info, P)
        pre_str, sfx = self.suffix_ids(text)
        assert chat.startswith(pre_str.split("<|vision_start|>")[0]), "chat prefix mismatch"
        assert torch.equal(ids[P:], sfx), "suffix tokenization differs from the processor's"
        pset = [set(r * Wm + c for r, c in g) for g in person]
        gp, gs, gr = [], [], []
        for t in range(T):
            gp.append(torch.tensor(sorted(t * hw + q for q in pset[t]), device=self.dev))
            gs.append(torch.tensor(sorted(t * hw + q for q in range(hw) if q not in pset[t]), device=self.dev))
            gr.append(torch.tensor(sorted(t * hw + r * Wm + c for r, c in raw[t]), device=self.dev))
        # pooling matrix M [2T, n_video]: row 2t = mean over person cells of group t, 2t+1 = scene cells
        M = torch.zeros(2 * T, len(pos), device=self.dev)
        for t in range(T):
            M[2 * t, gp[t]] = 1.0 / len(gp[t])
            M[2 * t + 1, gs[t]] = 1.0 / len(gs[t])
        pi = dict(inp={k: v for k, v in inp.items()}, P=P, pos=pos, v0=int(pos[0]), T=T, hw=hw, info=info,
                  gp=gp, gs=gs, graw=gr, M=M, person_all=torch.cat(gp), scene_all=torch.cat(gs),
                  counts=[[len(gp[t]), len(gs[t])] for t in range(T)], raw_counts=[len(g) for g in raw])
        return pi

    def video_embeds(self, pi):
        """inputs_embeds for the prefix exactly as the model's forward builds them (embed + visual masked_scatter)."""
        inp = pi["inp"]
        ids = inp["input_ids"][:, :pi["P"]]
        with torch.inference_mode():
            e = self.model.model.embed_tokens(ids)
            pv = inp["pixel_values_videos"].type(self.model.visual.dtype)
            ve = self.model.visual(pv, grid_thw=inp["video_grid_thw"]).to(e.device, e.dtype)
            mask = (ids == self.vid_id).unsqueeze(-1).expand_as(e)
            return e.masked_scatter(mask, ve)

    # ---- passes
    def prefill(self, pi, embeds=None, cfg=None):
        inp = pi["inp"]
        kw = dict(input_ids=inp["input_ids"][:, :pi["P"]], video_grid_thw=inp["video_grid_thw"],
                  past_key_values=self.DynamicCache(), use_cache=True)
        if "second_per_grid_ts" in inp:
            kw["second_per_grid_ts"] = inp["second_per_grid_ts"]
        if embeds is None:
            kw["pixel_values_videos"] = inp["pixel_values_videos"]
        else:
            kw["inputs_embeds"] = embeds
        self.hk.cfg = cfg
        try:
            with torch.inference_mode():
                out = self.model(**kw)
        finally:
            self.hk.cfg = None
        return out.past_key_values

    def suffix(self, cache, P, text=None, ids=None, cfg=None):
        if ids is None:
            ids = self.suffix_ids(text)[1]
        S = len(ids)
        self.hk.cfg = cfg
        try:
            with torch.inference_mode():
                out = self.model(input_ids=ids[None], past_key_values=cache, use_cache=True,
                                 cache_position=torch.arange(P, P + S, device=self.dev))
        finally:
            self.hk.cfg = None
            cache.crop(P)
        lg = out.logits[0, -1]
        lp = lg.float().log_softmax(-1)
        return float(lp[self.yes] - lp[self.no]), bool(torch.isnan(lg).any())

    def full_pass(self, frames_rendered, text):
        """The frozen scorer: one unsplit forward over the processor output, no hooks active."""
        _, inp = build_inputs(self.proc, frames_rendered, text, self.dev)
        with torch.inference_mode():
            lg = self.model(**inp).logits[0, -1]
        lp = lg.float().log_softmax(-1)
        return float(lp[self.yes] - lp[self.no]), bool(torch.isnan(lg).any())

    # ---- capture helpers (closures over a dict)
    @staticmethod
    def cap_pool(pi, store):
        M, v0, n = pi["M"], pi["v0"], len(pi["pos"])

        def f(ell, h):
            store[ell] = (M @ h[0, v0:v0 + n].float()).half()          # [2T, d]
        return f

    @staticmethod
    def cap_video(pi, store):
        v0, n = pi["v0"], len(pi["pos"])

        def f(ell, h):
            store[ell] = h[0, v0:v0 + n].clone()                       # fp16 [n_video, d]
        return f

    @staticmethod
    def cap_last(store):
        def f(ell, h):
            store[ell] = h[0, -1].float().clone()
        return f

    @staticmethod
    def cap_all(store):
        def f(ell, h):
            store[ell] = h[0].clone()
        return f


def with_sentence(text, sent):
    q = "\nWill this pedestrian"
    assert text.count(q) == 1
    return text.replace(q, "\n" + sent + q, 1)


def render_full(frames, row):
    return render(frames, row, "full", WIDTH)


def run_workers(worker, n):
    stop = threading.Event()
    th = threading.Thread(target=gpu_monitor, args=(stop,), daemon=True)
    th.start()
    ctx = mp.get_context("fork")
    procs = [ctx.Process(target=worker, args=(k,)) for k in range(n)]
    for p in procs:
        p.start()
    for p in procs:
        p.join()
    stop.set()
    say("worker exit codes", [p.exitcode for p in procs])
    return [p.exitcode for p in procs]
