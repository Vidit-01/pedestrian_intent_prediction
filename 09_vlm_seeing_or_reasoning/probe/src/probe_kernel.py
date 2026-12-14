# ==== probe_kernel.py : Kaggle GPU kernel (T4 x2), layer-wise feature extraction from frozen Qwen2.5-VL-3B ====
# Cells before this one (written by probe/build_probe.py):
#   1. config: RUN_TAG, MODEL_ID, MODEL_REV, FAMILY, WIDTH, IVL_SIZE, SAMPLES_FILE, SAMPLES_SHA256, LAYERS, SMOKE,
#      MAX_SCORING_H, N_DET_TRACKS, JOBS_B64
#   2. pilot src/pidvlm.py (unchanged: load_frames, render, SYSTEM)
#   3. seeing_or_reasoning/src/sor_score.py from load_model() to worker(), verbatim (load_model with the D14 fp32 head,
#      build_inputs, frames_for, forward_logits, score, set_determinism)
# Nothing about the model changes. Hooks only read: a forward pre-hook on the top model (input_ids, video_grid_thw),
# a forward hook on model.visual (ENC = patch-merger output) and forward hooks on decoder layers (VIS(L), Q(L)).
# One job = one forward pass, scored by the unchanged score(); features are pooled on the GPU, stored fp16.
import base64, glob, gzip, hashlib, json, os, subprocess, sys, time
import multiprocessing as mp
from collections import Counter, defaultdict

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==4.51.3", "accelerate==1.6.0"],
               check=True)
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")   # D24
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")   # PR-10: allocator only, no numeric change
import numpy as np  # noqa: E402
import torch  # noqa: E402

OUT = "/kaggle/working"
FEAT = os.path.join(OUT, "features")
os.makedirs(FEAT, exist_ok=True)
T0 = time.time()


def say(*a):
    print(*a, flush=True)
    with open(os.path.join(OUT, "run_log.txt"), "a") as f:
        print(*a, file=f)


def find(name):
    hits = sorted(glob.glob(f"/kaggle/input/**/{name}", recursive=True), key=len)
    return hits[0] if hits else None


JOBS = [json.loads(l) for l in gzip.decompress(base64.b64decode(JOBS_B64)).decode().splitlines()]
say(f"{RUN_TAG}: {len(JOBS)} jobs, {len({j['ped'] for j in JOBS})} tracks; views {dict(Counter(j['view'] for j in JOBS))}")

# ---------------------------------------------------------------- data (same layout as sor_score.py) + data gate
s1 = find(SAMPLES_FILE)
if s1 is None:
    raise SystemExit(f"{SAMPLES_FILE} not found: attach the pid-vlm-pilot-data kernel output")
sha = hashlib.sha256(open(s1, "rb").read()).hexdigest()
if sha != SAMPLES_SHA256:
    raise SystemExit(f"DATA GATE: {s1} sha256 {sha} != expected {SAMPLES_SHA256}")
ROWS = {json.loads(l)["ped"]: json.loads(l) for l in open(s1)}
missing = sorted({j["ped"] for j in JOBS} - set(ROWS))
if missing:
    raise SystemExit(f"DATA GATE: {len(missing)} tracks not in {SAMPLES_FILE}: {missing[:5]}")
FR = CROPS = None
if any(j["view"] == "full" for j in JOBS):
    FR = "/tmp/frames_root"
    if not os.path.isdir(os.path.join(FR, "frames")):
        os.makedirs(FR, exist_ok=True)
        subprocess.run(["tar", "-xf", os.path.join(os.path.dirname(s1), "frames.tar"), "-C", FR], check=True)
    FR = os.path.join(FR, "frames")
if any(j["view"] in ("person", "scene") for j in JOBS):
    ct = find("crops.tar")
    if ct is None:
        raise SystemExit("crops.tar not found: attach the pid-vlm-sor-crops kernel output")
    CROPS = "/tmp/crops_root"
    if not os.path.isdir(os.path.join(CROPS, "crops")):
        os.makedirs(CROPS, exist_ok=True)
        subprocess.run(["tar", "-xf", ct, "-C", CROPS], check=True)
    CROPS = os.path.join(CROPS, "crops")
say(f"data gate passed: samples sha256 {sha[:12]}…, {len(ROWS)} rows")

NGPU = len(subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout.strip().splitlines())
peds = sorted({j["ped"] for j in JOBS})
owner = {p: k % max(NGPU, 1) for k, p in enumerate(peds)}
MODEL_HOLDER = {}


class Grab:
    """Read-only hooks. ENC: model.visual output [N, d] -> mean over each temporal group's spatial tokens [T, d].
    VIS(L): decoder layer L output at the video-token positions, pooled the same way [T, d].
    Q(L): decoder layer L output at the final prompt position [d]. Pooling in fp32, stored fp16."""

    def __init__(self, model):
        self.model, self.video_id, self.h, self.cur = model, model.config.video_token_id, [], None
        self.want_vis = True

    def on(self, want_vis):
        self.want_vis = want_vis
        self.h.append(self.model.register_forward_pre_hook(self._pre, with_kwargs=True))
        self.h.append(self.model.visual.register_forward_hook(self._enc))
        for L in LAYERS:                                   # L = 1-based layer index: output of model.model.layers[L-1]
            self.h.append(self.model.model.layers[L - 1].register_forward_hook(self._mk(L)))

    def off(self):
        for h in self.h:
            h.remove()
        self.h = []

    def _pre(self, m, args, kwargs):
        ids = kwargs["input_ids"][0]
        thw = kwargs.get("video_grid_thw")
        self.cur = dict(Q={}, VIS={}, ENC=None, T=None)
        if thw is not None:
            T, H, W = [int(x) for x in thw[0].tolist()]
            per = H * W // 4                                # 2x2 spatial merge
            pos = (ids == self.video_id).nonzero().flatten()
            assert len(pos) == T * per, (len(pos), T, per)
            assert int(pos[-1] - pos[0]) + 1 == len(pos), "video tokens not contiguous"
            self.cur.update(T=T, per=per, pos=pos, thw=[T, H, W], vis_start=int(pos[0]), n_tok=len(ids))

    def _enc(self, m, a, out):
        x = out.float()
        T = self.cur["T"]
        self.cur["ENC"] = x.view(T, -1, x.shape[-1]).mean(1).half().cpu()

    def _mk(self, L):
        def f(m, a, out):
            h = (out[0] if isinstance(out, tuple) else out)[0]          # [S, d]
            self.cur["Q"][L] = h[-1].float().half().cpu()
            if self.want_vis and self.cur["T"] is not None:
                v = h[self.cur["pos"]].float()
                self.cur["VIS"][L] = v.view(self.cur["T"], -1, v.shape[-1]).mean(1).half().cpu()
        return f


def feats_of(cur, want_vis):
    out = dict(Q=torch.stack([cur["Q"][L] for L in LAYERS]).numpy())             # [nL, d]
    if want_vis:
        out["ENC"] = cur["ENC"].numpy()                                         # [T, d]
        out["VIS"] = torch.stack([cur["VIS"][L] for L in LAYERS]).numpy()       # [nL, T, d]
    return out


def nonfinite(f):
    return int(sum((~np.isfinite(v.astype(np.float32))).sum() for v in f.values()))


def run_pass(model, proc, grab, j, frames, dev, yes_id, no_id):
    """The frozen score() with hooks on; the frozen NaN retry (vision tower fp32) if the logits are NaN."""
    grab.on(j["store_vis"])
    try:
        res, chat = score(model, proc, frames, j["text"], dev, yes_id, no_id)
        res["retry_fp32_vision"] = False
        if res["nan"]:
            try:
                for mm in vision_modules(model):
                    mm.float()
                res, chat = score(model, proc, frames, j["text"], dev, yes_id, no_id)
                res["retry_fp32_vision"] = True
            finally:
                for mm in vision_modules(model):
                    mm.half()
        cur = grab.cur
    finally:
        grab.off()
    return res, chat, cur


def run_pass_safe(model, proc, grab, j, frames, dev, yes_id, no_id):
    """PR-10: empty the CUDA cache before each pass; on CUDA OOM free memory and retry the same pass once.
    Returns None if the retry also runs out of memory (the key is then recorded as missing)."""
    for attempt in (0, 1):
        torch.cuda.empty_cache()
        try:
            return run_pass(model, proc, grab, j, frames, dev, yes_id, no_id)
        except torch.OutOfMemoryError:
            grab.cur = None
            torch.cuda.empty_cache()
            say(f"[{dev}] CUDA OOM on {j['key']} (attempt {attempt + 1})")
    return None


def save_shard(k, n, buf):
    if not buf:
        return
    keys = [b[0] for b in buf]
    vk = [b[0] for b in buf if "VIS" in b[1]]
    arr = dict(keys=np.array(keys), Q=np.stack([b[1]["Q"] for b in buf]))
    if vk:
        Ts = {b[1]["ENC"].shape[0] for b in buf if "VIS" in b[1]}
        assert len(Ts) == 1, Ts
        arr.update(vis_keys=np.array(vk), ENC=np.stack([b[1]["ENC"] for b in buf if "VIS" in b[1]]),
                   VIS=np.stack([b[1]["VIS"] for b in buf if "VIS" in b[1]]))
    p = os.path.join(FEAT, f"feat_g{k}_{n:04d}.npz")
    np.savez(p, **arr)
    return p


def worker(k):
    dev = torch.device(f"cuda:{k}")
    set_determinism(True)
    model, proc = load_model(dev)
    MODEL_HOLDER["model"] = model
    tk = tok_of(proc)
    ids = {w: tk.encode(w, add_special_tokens=False) for w in ("Yes", "No")}
    assert len(ids["Yes"]) == 1 and len(ids["No"]) == 1, ids
    yes_id, no_id = ids["Yes"][0], ids["No"][0]
    grab = Grab(model)
    nL = model.config.num_hidden_layers
    assert max(LAYERS) <= nL, (LAYERS, nL)
    mine = sorted([j for j in JOBS if owner[j["ped"]] == k], key=lambda j: (j["ped"], j["view"], j["key"]))
    my_peds = sorted({j["ped"] for j in mine})
    say(f"[gpu{k}] {len(mine)} passes, {len(my_peds)} tracks; LM layers {nL}; hooked layers {LAYERS}")
    for j in mine[:2]:                                   # D24 warm-up, discarded
        score(model, proc, frames_for(j), j["text"], dev, yes_id, no_id)
    recs, buf, n_shard, done_peds, oom_keys = [], [], 0, [], []
    t_start = time.time()
    stop = False
    fh = open(os.path.join(OUT, f"passes_g{k}.jsonl"), "w")       # PR-10: one line per pass as it completes
    try:
      for pi, ped in enumerate(my_peds):
          if (time.time() - T0) / 3600 > MAX_SCORING_H:
              say(f"[gpu{k}] time guard at track {pi}/{len(my_peds)}")
              stop = True
              break
          cache = {}
          for j in [x for x in mine if x["ped"] == ped]:
              if j["view"] not in cache:
                  cache[j["view"]] = frames_for(j)
              fr = cache[j["view"]]
              out = run_pass_safe(model, proc, grab, j, fr, dev, yes_id, no_id)
              if out is None:
                  oom_keys.append(j["key"])
                  continue
              res, chat, cur = out
              f = feats_of(cur, j["store_vis"])
              rec = {kk: v for kk, v in j.items() if kk != "text"}
              rec.update(res, T=cur["T"], per=cur["per"], thw=cur["thw"], vis_start=cur["vis_start"],
                         feat_nonfinite=nonfinite(f), feat_bytes=int(sum(v.nbytes for v in f.values())))
              if "s_cached" in j:
                  rec["d_cached"] = abs(res["s"] - j["s_cached"])
              if SMOKE or j.get("check"):                  # same pass, no hooks, same process
                  try:
                      res0, _ = score(model, proc, fr, j["text"], dev, yes_id, no_id)
                      rec["s_unhooked"] = res0["s"]
                      rec["d_hook"] = abs(res["s"] - res0["s"])
                  except torch.OutOfMemoryError:            # PR-10: check pass skipped, recorded
                      torch.cuda.empty_cache()
                      rec["d_hook_oom"] = True
              if len(recs) == 0:
                  json.dump(dict(chat=chat, n_tok=res["n_tok"], thw=cur["thw"], vis_start=cur["vis_start"]),
                            open(os.path.join(OUT, f"prompt_example_{k}.json"), "w"), indent=1)
              recs.append(rec)
              fh.write(json.dumps(rec) + "\n"); fh.flush()
              buf.append((j["key"], f))
          done_peds.append(ped)
          if len(buf) >= 250:
              save_shard(k, n_shard, buf); n_shard += 1; buf = []
          if pi % 25 == 0 and recs:
              say(f"[gpu{k}] track {pi + 1}/{len(my_peds)} {(time.time() - t_start) / 60:.1f} min "
                  f"s={recs[-1]['s']:.3f} {recs[-1]['secs']:.2f}s/pass")
    finally:                                             # PR-10: keep what was extracted even if the worker dies
        save_shard(k, n_shard, buf)
        fh.close()
        if oom_keys:
            json.dump(oom_keys, open(os.path.join(OUT, f"oom_keys_g{k}.json"), "w"))
    # ---- determinism: re-run every pass of the first N_DET_TRACKS tracks, compare features and s
    det = []
    if not stop:
        for ped in my_peds[:N_DET_TRACKS]:
            cache = {}
            for j in [x for x in mine if x["ped"] == ped]:
                if j["view"] not in cache:
                    cache[j["view"]] = frames_for(j)
                if j["key"] in oom_keys:
                    continue
                o = run_pass_safe(model, proc, grab, j, cache[j["view"]], dev, yes_id, no_id)
                if o is None:
                    continue
                res, _, cur = o
                f2 = feats_of(cur, j["store_vis"])
                det.append(dict(key=j["key"], s1=next(r["s"] for r in recs if r["key"] == j["key"]), s2=res["s"],
                                feat2=f2))
        # compare against stored first-pass features
        first = {}
        for p in sorted(glob.glob(os.path.join(FEAT, f"feat_g{k}_*.npz"))):
            z = np.load(p)
            for i, kk in enumerate(z["keys"]):
                first[str(kk)] = dict(Q=z["Q"][i])
            if "vis_keys" in z:
                for i, kk in enumerate(z["vis_keys"]):
                    first[str(kk)].update(ENC=z["ENC"][i], VIS=z["VIS"][i])
        out = []
        for d in det:
            f1 = first[d["key"]]
            out.append(dict(key=d["key"], ds=abs(d["s1"] - d["s2"]),
                            **{f"max_abs_{n}": float(np.abs(f1[n].astype(np.float32) - d["feat2"][n].astype(np.float32)).max())
                               for n in d["feat2"]}))
        json.dump(out, open(os.path.join(OUT, f"determinism_g{k}.json"), "w"), indent=1)
    if stop:
        json.dump(sorted(j["key"] for j in mine if j["ped"] not in set(done_peds)),
                  open(os.path.join(OUT, f"missing_keys_g{k}.json"), "w"))


def summarize():
    import pandas as pd
    recs = []
    for k in range(NGPU):
        p = os.path.join(OUT, f"passes_g{k}.jsonl")
        if os.path.exists(p):
            recs += [json.loads(l) for l in open(p)]
    df = pd.DataFrame(recs)
    assert len(df), "no passes"
    df.to_parquet(os.path.join(OUT, f"passes_{RUN_TAG}.parquet"))
    det = sum([json.load(open(p)) for p in glob.glob(os.path.join(OUT, "determinism_g*.json"))], [])
    miss = sorted({j["key"] for j in JOBS} - set(df.key))           # PR-10: every job without a pass, whatever the cause
    oom = sum([json.load(open(p)) for p in glob.glob(os.path.join(OUT, "oom_keys_g*.json"))], [])
    json.dump(miss, open(os.path.join(OUT, "missing_keys.json"), "w"))
    # question-independence of visual states: same (track, view), different question
    qi = []
    feats = {}
    for p in sorted(glob.glob(os.path.join(FEAT, "*.npz"))):
        z = np.load(p)
        if "vis_keys" in z:
            for i, kk in enumerate(z["vis_keys"]):
                feats[str(kk)] = (z["ENC"][i].astype(np.float32), z["VIS"][i].astype(np.float32))
    byv = defaultdict(list)
    for kk in feats:
        ped, _, cue, view, _ = kk.split("|")
        byv[(ped, view)].append(kk)
    for (ped, view), ks in byv.items():
        for a in ks[1:]:
            e0, v0 = feats[ks[0]]
            e1, v1 = feats[a]
            scale = float(np.abs(v0).mean(axis=(1, 2)).max())
            qi.append(dict(ped=ped, view=view, a=ks[0], b=a, max_abs_ENC=float(np.abs(e0 - e1).max()),
                           max_abs_VIS=float(np.abs(v0 - v1).max()),
                           max_abs_VIS_by_layer={str(L): float(np.abs(v0[i] - v1[i]).max()) for i, L in enumerate(LAYERS)},
                           mean_abs_VIS_level=scale))
    json.dump(qi, open(os.path.join(OUT, "question_independence.json"), "w"), indent=1)
    fb = sum(os.path.getsize(p) for p in glob.glob(os.path.join(FEAT, "*.npz")))
    summ = dict(run=RUN_TAG, model=MODEL_ID, revision=MODEL_REV, layers=LAYERS, smoke=SMOKE,
                n_passes=len(df), expected=len(JOBS), n_missing=len(miss), n_oom_skipped=len(oom),
                n_nan_logits=int(df.nan.sum()), n_retry=int(df.retry_fp32_vision.sum()),
                n_feat_nonfinite=int(df.feat_nonfinite.sum()),
                secs_by_view=df.groupby("view").secs.mean().round(3).to_dict(),
                n_tok_by_view=df.groupby("view").n_tok.describe()[["mean", "min", "max"]].round(1).to_dict("index"),
                grid_by_view={v: sorted({tuple(x) for x in g["thw"]})[:5] for v, g in df.groupby("view")},
                T_by_view={v: sorted(int(t) for t in g["T"].unique()) for v, g in df.groupby("view")},
                vis_start=sorted(df.vis_start.unique().tolist()),
                feat_mb_per_pass={("vis" if sv else "q_only"): round(float(g.feat_bytes.mean()) / 1e6, 4)
                                  for sv, g in df.groupby("store_vis")},
                feat_mb_total=round(fb / 1e6, 2),
                max_d_hook=float(df.d_hook.max()) if "d_hook" in df else None,
                max_d_cached=float(df.d_cached.max()) if "d_cached" in df else None,
                d_cached_by_view=df.groupby("view").d_cached.max().to_dict() if "d_cached" in df else None,
                determinism=dict(n=len(det), max_ds=max([d["ds"] for d in det], default=None),
                                 **{n: max([d.get(f"max_abs_{n}", 0) for d in det], default=None) for n in ("Q", "ENC", "VIS")}),
                qindep=dict(n=len(qi), max_abs_ENC=max([q["max_abs_ENC"] for q in qi], default=None),
                            max_abs_VIS=max([q["max_abs_VIS"] for q in qi], default=None)),
                kernel_hours=(time.time() - T0) / 3600)
    json.dump(summ, open(os.path.join(OUT, "summary.json"), "w"), indent=1, default=str)
    say(json.dumps(summ, indent=1, default=str))


if __name__ == "__main__":
    say("torch", torch.__version__, subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout)
    assert NGPU >= 1, "no GPU"
    from huggingface_hub import snapshot_download
    snapshot_download(MODEL_ID, revision=MODEL_REV)
    import transformers
    say("transformers", transformers.__version__)
    ctx = mp.get_context("fork")
    procs = [ctx.Process(target=worker, args=(k,)) for k in range(NGPU)]
    for p in procs:
        p.start()
    for p in procs:
        p.join()
    say("worker exit codes", [p.exitcode for p in procs])
    summarize()
    say("DONE")
