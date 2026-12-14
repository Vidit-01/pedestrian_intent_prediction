# ==== walk_s1_kernel.py : walking-evidence pilot, Stage 1 (extraction + hook validation), Kaggle T4 x2 ====
# pidvlm.py (pilot) is inlined before this file (load_frames, render, canvas_hw, _scale_box, SYSTEM, IMG_W).
# Model loading, input building, scoring and determinism settings are copied unchanged from
# seeing_or_reasoning/src/sor_score.py (FAMILY = "qwen" path only), so P0 here = the frozen R0-C2 scorer.
# Hooks: forward hooks on model.model.layers[i] (Qwen2_5_VLDecoderLayer); they read / write output[0], the fp16
# residual stream after block i, shape [1, seq, 2048]. Site A = video-pad positions inside the target-box mask;
# Site B = last prompt position (-1). Final-position state = output[0][0, -1] of the last block (35), before the final norm.
import glob, json, math, os, subprocess, sys, time
import multiprocessing as mp
from collections import Counter

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==4.51.3", "accelerate==1.6.0"], check=True)
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")   # D24
import numpy as np  # noqa: E402
import torch  # noqa: E402

OUT = "/kaggle/working"
MODEL_ID, MODEL_REV = "Qwen/Qwen2.5-VL-3B-Instruct", "66285546d2b821cf421d4f5eb2576359d3770cd3"
WIDTH = 672
LAYERS = [4, 10, 16, 22, 28, 34]      # candidate block outputs (0-based); every one has >= 1 later block
LAST = 35
DET_N = 5


def say(*a):
    print(*a, flush=True)
    with open(os.path.join(OUT, "run_log.txt"), "a") as f:
        print(*a, file=f)


def find(name):
    hits = sorted(glob.glob(f"/kaggle/input/**/{name}", recursive=True), key=len)
    return hits[0] if hits else None


def jl(p):
    return [json.loads(l) for l in open(p)]


DS = os.path.dirname(find("jobs_R0C2_train.jsonl"))
JOBS_TR = jl(os.path.join(DS, "jobs_R0C2_train.jsonl"))
JOBS_VAL = jl(os.path.join(DS, "jobs_R0C2_valreplay.jsonl"))
CACHED = json.load(open(os.path.join(DS, "r0v_cached_c2.json")))
OVERLAY = json.load(open(os.path.join(DS, "overlay_peds.json")))["peds"]
TERC = json.load(open(os.path.join(DS, "tercile_train.json")))
# WP-09: Kaggle auto-extracts uploaded .tar files into a folder named after the archive
# (<dir>/frames/frames/w672/...), so accept either the tar or that folder.
def has_frames(d, stem):
    return os.path.exists(os.path.join(d, stem + ".tar")) or os.path.isdir(os.path.join(d, stem, "frames"))
tr_s1 = [h for h in glob.glob("/kaggle/input/**/samples_train_S1.jsonl", recursive=True)
         if has_frames(os.path.dirname(h), "frames")]
assert len(tr_s1) >= 1, "attach sumeetnadkarni/pid-vlm-pilot-data-train"
ROWS = {r["ped"]: r for r in jl(tr_s1[0])}
VROWS = {r["ped"]: r for r in jl(os.path.join(DS, "samples_val_replay.jsonl"))}


def untar(d, stem, dest):
    ext = os.path.join(d, stem, "frames")                # WP-09: already extracted by Kaggle
    if os.path.isdir(ext):
        return ext
    if not os.path.exists(os.path.join(d, stem + ".tar")):   # WP-09 fallback: any extracted folder whose frames hold w672
        hits = sorted(glob.glob(os.path.join(d, "*", "frames", "w672")))
        hits = [h for h in hits if stem in h] or hits
        assert hits, f"no frames for {stem} under {d}: {os.listdir(d)}"
        return os.path.dirname(hits[0])
    if not os.path.isdir(os.path.join(dest, "frames")):
        os.makedirs(dest, exist_ok=True)
        subprocess.run(["tar", "-xf", os.path.join(d, stem + ".tar"), "-C", dest], check=True)
    return os.path.join(dest, "frames")


FR_TR = untar(os.path.dirname(tr_s1[0]), "frames", "/tmp/fr_train")
FR_VAL = untar(DS, "frames_val_replay", "/tmp/fr_val")
print("frames:", FR_TR, FR_VAL, flush=True)
NGPU = len(subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout.strip().splitlines())
U = torch.randn(2048, generator=torch.Generator().manual_seed(0), dtype=torch.float64)
U = (U / U.norm()).float()                                   # synthetic unit direction (seed 0, Gaussian)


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


def build_inputs(proc, frames_bgr, text, dev):
    vid = np.stack([f[:, :, ::-1] for f in frames_bgr])
    msgs = [{"role": "system", "content": [{"type": "text", "text": SYSTEM}]},
            {"role": "user", "content": [{"type": "video"}, {"type": "text", "text": text}]}]
    chat = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    return chat, proc(text=[chat], videos=[vid], fps=30.0, return_tensors="pt").to(dev)


def set_determinism(on):
    torch.backends.cudnn.benchmark = not on and torch.backends.cudnn.benchmark
    torch.backends.cudnn.deterministic = bool(on)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if on:
        torch.use_deterministic_algorithms(True, warn_only=True)


# ------------------------------------------------------------------ target-box mask on the merged token grid
def box_mask(row, grid, ip):
    """Per temporal group: union over its source frames of merged-grid cells overlapped by the box (resized-frame
    coordinates), dilated by 1 merged cell (8-neighbourhood), clipped. Returns list of sorted (r, c) per group."""
    T, H, W = [int(x) for x in grid]
    ps, ms, tps = ip.patch_size, ip.merge_size, ip.temporal_patch_size
    Hm, Wm = H // ms, W // ms
    ch, cw = canvas_hw(WIDTH)
    sy, sx = (H * ps) / ch, (W * ps) / cw                     # canvas px -> processor-resized px
    cell = ps * ms
    sc = WIDTH / IMG_W
    groups, raw = [], []
    for t in range(T):
        cells = set()
        for f in range(t * tps, min((t + 1) * tps, len(row["boxes"]))):
            b = _scale_box(row["boxes"][f], sc)
            x1, x2, y1, y2 = b[0] * sx, b[2] * sx, b[1] * sy, b[3] * sy
            c1, c2 = max(0, math.floor(x1 / cell)), min(Wm - 1, math.ceil(x2 / cell) - 1)
            r1, r2 = max(0, math.floor(y1 / cell)), min(Hm - 1, math.ceil(y2 / cell) - 1)
            c2, r2 = max(c1, c2), max(r1, r2)
            cells |= {(r, c) for r in range(r1, r2 + 1) for c in range(c1, c2 + 1)}
        raw.append(len(cells))
        dil = {(r + dr, c + dc) for (r, c) in cells for dr in (-1, 0, 1) for dc in (-1, 0, 1)
               if 0 <= r + dr < Hm and 0 <= c + dc < Wm}
        groups.append(sorted(dil))
    return groups, raw, dict(T=T, H=H, W=W, Hm=Hm, Wm=Wm, patch=ps, merge=ms, temporal_patch=tps, cell_px=cell,
                             resized_hw=[H * ps, W * ps], canvas_hw=[ch, cw], sy=sy, sx=sx)


def overlay_png(frames, row, groups, info, path, label):
    import cv2
    H, W = info["resized_hw"]
    T, tps, cell = info["T"], info["temporal_patch"], info["cell_px"]
    sc = WIDTH / IMG_W
    panels = []
    for t in (0, T // 2, T - 1):
        im = cv2.resize(frames[t * tps], (W, H), interpolation=cv2.INTER_CUBIC)
        lay = im.copy()
        for r, c in groups[t]:
            cv2.rectangle(lay, (c * cell, r * cell), ((c + 1) * cell - 1, (r + 1) * cell - 1), (0, 255, 0), -1)
        im = cv2.addWeighted(lay, 0.35, im, 0.65, 0)
        for r, c in groups[t]:
            cv2.rectangle(im, (c * cell, r * cell), ((c + 1) * cell - 1, (r + 1) * cell - 1), (0, 160, 0), 1)
        for f in range(t * tps, (t + 1) * tps):
            b = _scale_box(row["boxes"][f], sc)
            cv2.rectangle(im, (int(b[0] * info["sx"]), int(b[1] * info["sy"])),
                          (int(b[2] * info["sx"]), int(b[3] * info["sy"])), (0, 255, 255), 1)
        cv2.putText(im, f"group {t} (frames {t * tps},{t * tps + 1})", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (255, 255, 255), 2)
        panels.append(im)
    out = np.concatenate(panels, axis=1)
    cv2.putText(out, label, (8, H - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.imwrite(path, out)


# ------------------------------------------------------------------ hooks
class Hooks:
    def __init__(self, model):
        self.layers = model.model.layers
        assert len(self.layers) == LAST + 1, len(self.layers)
        self.handles, self.mode, self.rec = [], "read", {}
        self.write_layer, self.write_fn = None, None

    def attach(self):
        for i in sorted(set(LAYERS + [LAST])):
            self.handles.append(self.layers[i].register_forward_hook(self._mk(i)))

    def detach(self):
        for h in self.handles:
            h.remove()
        self.handles = []

    def set_tokens(self, gpos):
        self.gpos = gpos                                       # list of LongTensor (sequence positions) per group
        self.allpos = torch.cat(gpos)

    def pool(self, h):
        return torch.stack([h[0, g].float().mean(0) for g in self.gpos]).mean(0)

    def _mk(self, i):
        def hook(mod, inp, out):
            h = out[0] if isinstance(out, tuple) else out
            if self.mode == "write" and i == self.write_layer:
                pre = self.pool(h)
                delta = self.write_fn(pre)
                self.rec["pre_pool"] = pre
                self.rec["delta_norm"] = float(delta.norm())
                h[0, self.allpos] += delta.to(h.dtype)          # same delta on every box-region token, every group
                self.rec["post_pool"] = self.pool(h)            # read back from the hooked tensor after the fp16 write
            if i in LAYERS:
                self.rec[f"A{i}"] = self.pool(h)
                self.rec[f"B{i}"] = h[0, -1].float().clone()
            if i == LAST:
                self.rec["final"] = h[0, -1].float().clone()
            return None
        return hook


# ------------------------------------------------------------------ one pass
def run_pass(model, proc, hk, frames, row, text, dev, ids, mode="read", write_layer=None, write_fn=None):
    chat, inp = build_inputs(proc, frames, text, dev)
    vid_id = model.config.video_token_id
    pos = (inp["input_ids"][0] == vid_id).nonzero().flatten()
    groups, raw, info = box_mask(row, inp["video_grid_thw"][0].tolist(), proc.image_processor)
    hm_wm = info["Hm"] * info["Wm"]
    assert len(pos) == info["T"] * hm_wm, (len(pos), info)
    gpos = [pos[torch.tensor([t * hm_wm + r * info["Wm"] + c for r, c in g], device=dev)] for t, g in enumerate(groups)]
    hk.rec = {}
    if hk is not None:
        hk.set_tokens(gpos)
        hk.mode, hk.write_layer, hk.write_fn = mode, write_layer, write_fn
    torch.cuda.synchronize(dev)
    t0 = time.time()
    with torch.inference_mode():
        logits = model(**inp).logits[0, -1]
    torch.cuda.synchronize(dev)
    secs = time.time() - t0
    lp = logits.float().log_softmax(-1)
    res = dict(s=float(lp[ids[0]] - lp[ids[1]]), nan=bool(torch.isnan(logits).any()), secs=secs,
               n_tok=int(inp["input_ids"].shape[1]), n_mask_tok=int(sum(len(g) for g in groups)),
               mask_per_group=[len(g) for g in groups], raw_cells_per_group=raw)
    meta = dict(chat=chat, pos=pos, info=info, groups=groups, ids=inp["input_ids"][0])
    return res, {k: (v.detach().cpu() if torch.is_tensor(v) else v) for k, v in hk.rec.items()}, meta


def frames_tr(ped):
    r = ROWS[ped]
    return render(load_frames(FR_TR, r, WIDTH), r, "full", WIDTH), r


def frames_val(ped):
    r = VROWS[ped]
    return render(load_frames(FR_VAL, r, WIDTH), r, "full", WIDTH), r


def vec(rec, k):
    return rec[k].numpy().astype(np.float32)


def worker(k):
    dev = torch.device(f"cuda:{k}")
    set_determinism(True)
    model, proc = load_model(dev)
    tk = proc.tokenizer
    ids = [tk.encode(w, add_special_tokens=False)[0] for w in ("Yes", "No")]
    hk = Hooks(model)
    U_d = U.to(dev)
    # warm-up (D24): 2 discarded passes
    fr, row = frames_val(JOBS_VAL[0]["ped"])
    for _ in range(2):
        run_pass(model, proc, hk, fr, row, JOBS_VAL[0]["text"], dev, ids)
    say(f"[gpu{k}] warm-up done")

    # ---------------- V1: replay, unhooked equality, zero write, replay noise (val tracks owned by this GPU)
    vpeds = sorted({j["ped"] for j in JOBS_VAL})
    mine_v = [j for j in JOBS_VAL if vpeds.index(j["ped"]) % NGPU == k]
    V1, base = [], {}
    for n, j in enumerate(mine_v):
        fr, row = frames_val(j["ped"])
        hk.detach()
        r_un, _, meta = run_pass(model, proc, hk, fr, row, j["text"], dev, ids)        # no hooks attached
        hk.attach()
        r_rd, rec1, _ = run_pass(model, proc, hk, fr, row, j["text"], dev, ids, "read")
        r_rd2, rec2, _ = run_pass(model, proc, hk, fr, row, j["text"], dev, ids, "read")
        zl = LAYERS[n % len(LAYERS)]
        r_z, recz, _ = run_pass(model, proc, hk, fr, row, j["text"], dev, ids, "write", zl,
                                lambda pre: torch.zeros_like(pre))
        hk.detach()
        if n == 0:
            ids_l = meta["ids"].tolist()
            q_first = None
            for p in range(int(meta["pos"].max()) + 1, len(ids_l)):
                if "Will" in tk.decode(ids_l[p:p + 2]):
                    q_first = p
                    break
            json.dump(dict(chat=meta["chat"], video_pos_min=int(meta["pos"].min()), video_pos_max=int(meta["pos"].max()),
                           n_video_tok=len(meta["pos"]), question_first_tok=q_first, n_tok=len(ids_l), grid=meta["info"],
                           text_before_video=tk.decode(ids_l[:int(meta["pos"].min())]),
                           text_after_video=tk.decode(ids_l[int(meta["pos"].max()) + 1:])),
                      open(os.path.join(OUT, f"template_check_gpu{k}.json"), "w"), indent=1)
        base[j["key"]] = dict(final=vec(rec1, "final"), s=r_rd["s"])
        V1.append(dict(key=j["key"], ped=j["ped"], order=j["order"], s_unhooked=r_un["s"], s_read=r_rd["s"],
                       s_read2=r_rd2["s"], s_zero=r_z["s"], zero_layer=zl, cached=CACHED[j["key"]],
                       replay_noise_final=float(np.linalg.norm(vec(rec1, "final") - vec(rec2, "final"))),
                       zero_final_diff=float(np.linalg.norm(vec(rec1, "final") - vec(recz, "final"))),
                       read_vs_read2_A=max(float(np.abs(vec(rec1, f"A{L}") - vec(rec2, f"A{L}")).max()) for L in LAYERS),
                       u_dot_A={L: float(U @ rec1[f"A{L}"]) for L in LAYERS},
                       nan=r_un["nan"] or r_rd["nan"], secs=r_rd["secs"], n_mask_tok=r_rd["n_mask_tok"]))
        say(f"[gpu{k}] V1 {n + 1}/{len(mine_v)} s_un={r_un['s']:.4f} s_rd={r_rd['s']:.4f} cached={CACHED[j['key']]:.4f}")
    json.dump(V1, open(os.path.join(OUT, f"V1_gpu{k}.json"), "w"), indent=1)

    # barrier: std of <u, A_L> across the 20 replay tracks needs both GPUs' V1
    while not all(os.path.exists(os.path.join(OUT, f"V1_gpu{g}.json")) for g in range(NGPU)):
        time.sleep(10)
    time.sleep(3)
    allv = sum((json.load(open(os.path.join(OUT, f"V1_gpu{g}.json"))) for g in range(NGPU)), [])
    std = {}
    for L in LAYERS:
        per_track = {}
        for r in allv:
            per_track.setdefault(r["ped"], []).append(r["u_dot_A"][str(L)] if str(L) in r["u_dot_A"] else r["u_dot_A"][L])
        std[L] = float(np.std([np.mean(v) for v in per_track.values()], ddof=1))
    if k == 0:
        json.dump({str(L): v for L, v in std.items()}, open(os.path.join(OUT, "synthetic_std.json"), "w"), indent=1)

    # ---------------- V2: synthetic write accuracy + propagation, every Site A layer, both orders, 2 repeats
    V2 = []
    hk.attach()
    for n, j in enumerate(mine_v):
        fr, row = frames_val(j["ped"])
        for L in LAYERS:
            for rep in (0, 1):
                box = {}

                def wfn(pre, L=L, box=box):
                    zbar = float(U_d @ pre)                 # pre-write coordinate from this pass
                    box["zbar"], box["zstar"] = zbar, zbar + 1.0 * std[L]
                    return (box["zstar"] - zbar) * U_d
                r_w, recw, _ = run_pass(model, proc, hk, fr, row, j["text"], dev, ids, "write", L, wfn)
                meas = float(U @ recw["post_pool"])
                V2.append(dict(key=j["key"], ped=j["ped"], order=j["order"], layer=L, rep=rep, zbar=box["zbar"],
                               zstar=box["zstar"], measured=meas, std=std[L], delta_norm=recw["delta_norm"],
                               dfinal=float(np.linalg.norm(vec(recw, "final") - base[j["key"]]["final"])),
                               ds=r_w["s"] - base[j["key"]]["s"], nan=r_w["nan"], secs=r_w["secs"]))
        say(f"[gpu{k}] V2 {n + 1}/{len(mine_v)}")
    json.dump(V2, open(os.path.join(OUT, f"V2_gpu{k}.json"), "w"), indent=1)

    # ---------------- E: extraction on all 843 train tracks x 2 orders (read-only hooks)
    tpeds = sorted({j["ped"] for j in JOBS_TR})
    mine = [j for j in JOBS_TR if tpeds.index(j["ped"]) % NGPU == k]
    mine.sort(key=lambda j: (j["ped"], j["key"]))
    keys, recs, A, B, masks = [], [], {L: [] for L in LAYERS}, {L: [] for L in LAYERS}, {}
    ov = {o["ped"]: o["tercile"] for o in OVERLAY}
    os.makedirs(os.path.join(OUT, "overlays"), exist_ok=True)
    cache_ped, t_start = None, time.time()
    for n, j in enumerate(mine):
        if j["ped"] != cache_ped:
            fr, row = frames_tr(j["ped"])
            cache_ped = j["ped"]
        res, rec, meta = run_pass(model, proc, hk, fr, row, j["text"], dev, ids, "read")
        res["retry_fp32_vision"] = False
        if res["nan"]:
            try:
                model.visual.float()
                res, rec, meta = run_pass(model, proc, hk, fr, row, j["text"], dev, ids, "read")
                res["retry_fp32_vision"] = True
            finally:
                model.visual.half()
            say(f"[gpu{k}] NaN at {j['key']} -> retry s={res['s']} nan={res['nan']}")
        keys.append(j["key"])
        recs.append(dict(key=j["key"], ped=j["ped"], order=j["order"], tercile=TERC[j["ped"]], **res))
        for L in LAYERS:
            A[L].append(vec(rec, f"A{L}"))
            B[L].append(vec(rec, f"B{L}"))
        if j["ped"] not in masks:
            masks[j["ped"]] = dict(groups=meta["groups"], info=meta["info"])
            if j["ped"] in ov:
                overlay_png(fr, row, meta["groups"], meta["info"],
                            os.path.join(OUT, "overlays", f"t{ov[j['ped']]}_{j['ped']}.png"),
                            f"{j['ped']} tercile {ov[j['ped']]} box_h_last {row['boxes'][-1][3] - row['boxes'][-1][1]:.0f}px "
                            f"mask tokens {res['n_mask_tok']}")
        if n % 100 == 0 or n == len(mine) - 1:
            say(f"[gpu{k}] E {n + 1}/{len(mine)} {(time.time() - t_start) / 60:.1f} min s={res['s']:.3f} {res['secs']:.2f}s/pass")
        if n % 300 == 299 or n == len(mine) - 1:
            np.savez(os.path.join(OUT, f"feats_gpu{k}.npz"), keys=np.array(keys),
                     **{f"A{L}": np.stack(A[L]) for L in LAYERS}, **{f"B{L}": np.stack(B[L]) for L in LAYERS})
            with open(os.path.join(OUT, f"scores_gpu{k}.jsonl"), "w") as f:
                for r in recs:
                    f.write(json.dumps(r) + "\n")
    json.dump(masks, open(os.path.join(OUT, f"masks_gpu{k}.json"), "w"))

    # ---------------- determinism: first DET_N train jobs rescored + job 0 repeated DET_N times
    byk = {j["key"]: j for j in JOBS_TR}
    det = []
    for r in recs[:DET_N]:
        j = byk[r["key"]]
        fr, row = frames_tr(j["ped"])
        res, rec, _ = run_pass(model, proc, hk, fr, row, j["text"], dev, ids, "read")
        i0 = keys.index(r["key"])
        det.append(dict(key=r["key"], ds=abs(res["s"] - r["s"]),
                        dA=max(float(np.abs(vec(rec, f"A{L}") - A[L][i0]).max()) for L in LAYERS),
                        dB=max(float(np.abs(vec(rec, f"B{L}") - B[L][i0]).max()) for L in LAYERS)))
    j = byk[recs[0]["key"]]
    fr, row = frames_tr(j["ped"])
    rep = [run_pass(model, proc, hk, fr, row, j["text"], dev, ids, "read")[0]["s"] for _ in range(DET_N)]
    json.dump(dict(rescore=det, repeat_key=j["key"], repeat_s=rep,
                   max_abs_ds=max([d["ds"] for d in det] + [max(rep) - min(rep)]),
                   max_abs_dA=max(d["dA"] for d in det), max_abs_dB=max(d["dB"] for d in det)),
              open(os.path.join(OUT, f"determinism_gpu{k}.json"), "w"), indent=1)
    say(f"[gpu{k}] done")


if __name__ == "__main__":
    say("torch", torch.__version__, subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout)
    assert NGPU >= 1
    from huggingface_hub import snapshot_download
    snapshot_download(MODEL_ID, revision=MODEL_REV)
    import transformers
    say("transformers", transformers.__version__, "| jobs train", len(JOBS_TR), "val", len(JOBS_VAL))
    ctx = mp.get_context("fork")
    procs = [ctx.Process(target=worker, args=(k,)) for k in range(NGPU)]
    for p in procs:
        p.start()
    while any(p.is_alive() for p in procs):
        time.sleep(120)
        say("alive", [p.is_alive() for p in procs], time.strftime("%H:%M:%S"))
    say("exit codes", [p.exitcode for p in procs])
    import zipfile
    with zipfile.ZipFile(os.path.join(OUT, "walk_s1_results.zip"), "w", zipfile.ZIP_DEFLATED) as z:
        for root, _, files in os.walk(OUT):
            for f in files:
                if f.endswith((".json", ".jsonl", ".npz", ".txt", ".png")) and f != "walk_s1_results.zip":
                    z.write(os.path.join(root, f), arcname=os.path.relpath(os.path.join(root, f), OUT))
    say("DONE")
