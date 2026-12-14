# ==== cbh7b_kernel.py : layer-wise feature extraction from frozen Qwen2.5-VL-7B (Kaggle T4 x2, one model over both GPUs) ====
# Cells before this one (written by cbh/build_stage0.py):
#   1. config: RUN_TAG, MODEL_ID, MODEL_REV, FAMILY, WIDTH, IVL_SIZE, SAMPLES_FILE, SAMPLES_SHA256, LAYERS, SMOKE,
#      MAX_SCORING_H, N_DET_TRACKS, JOBS_B64
#   2. pilot src/pidvlm.py (unchanged)
#   3. seeing_or_reasoning/src/sor_score.py from tok_of() to worker(), verbatim
#   4. probe/src/probe_kernel.py from "class Grab" to "def run_pass_safe", verbatim (read-only hooks, feats_of,
#      nonfinite, run_pass with the frozen NaN retry)
# Load path = the 7B scorer (scale_7b/val_rushabh/run7b_kernel.py, S7-04/S7-05): fp16, sdpa, device_map="auto",
# final norm + lm_head in fp32 (D14). Run loop = the probe worker in one process (CB-01). Nothing about the model changes.
import base64, glob, gzip, hashlib, json, os, subprocess, sys, time
from collections import Counter, defaultdict

OUT = "/kaggle/working"
FEAT = os.path.join(OUT, "features")
os.makedirs(FEAT, exist_ok=True)
os.environ["HF_HOME"] = "/tmp/hf"
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")   # D24
T0 = time.time()


def say(*a):
    print(*a, flush=True)
    with open(os.path.join(OUT, "run_log.txt"), "a") as f:
        print(*a, file=f)


subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==4.51.3", "accelerate==1.6.0"], check=True)
import numpy as np  # noqa: E402
import torch  # noqa: E402


def find(name):
    hits = sorted(glob.glob(f"/kaggle/input/**/{name}", recursive=True), key=len)
    return hits[0] if hits else None


JOBS = [json.loads(l) for l in gzip.decompress(base64.b64decode(JOBS_B64)).decode().splitlines()]
assert len({j["key"] for j in JOBS}) == len(JOBS)
say(f"{RUN_TAG}: {len(JOBS)} jobs, {len({j['ped'] for j in JOBS})} tracks; views {dict(Counter(j['view'] for j in JOBS))}")
s1 = find(SAMPLES_FILE)
if s1 is None:
    raise SystemExit(f"{SAMPLES_FILE} not found")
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
    CROPS = "/tmp/crops_root"
    if not os.path.isdir(os.path.join(CROPS, "crops")):
        os.makedirs(CROPS, exist_ok=True)
        subprocess.run(["tar", "-xf", find("crops.tar"), "-C", CROPS], check=True)
    CROPS = os.path.join(CROPS, "crops")
say(f"data gate passed: samples sha256 {sha[:12]}..., {len(ROWS)} rows")
MODEL_HOLDER = {}

from huggingface_hub import snapshot_download  # noqa: E402
snapshot_download(MODEL_ID, revision=MODEL_REV)
import transformers  # noqa: E402
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration  # noqa: E402
say("torch", torch.__version__, "transformers", transformers.__version__,
    subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout)
set_determinism(True)
model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    MODEL_ID, revision=MODEL_REV, torch_dtype=torch.float16, attn_implementation="sdpa", device_map="auto").eval()
dm = {k: str(v) for k, v in model.hf_device_map.items()}
if any(v in ("cpu", "disk") for v in dm.values()):
    raise SystemExit(f"device_map put modules on CPU/disk: {dm}")
proc = AutoProcessor.from_pretrained(MODEL_ID, revision=MODEL_REV)
lm, head = model.model, model.lm_head
emb = model.get_input_embeddings()
lm.norm.float()                                                     # D14
lm.norm.register_forward_pre_hook(lambda m, args: (args[0].float(), *args[1:]))
head.weight = torch.nn.Parameter(head.weight.detach().clone().float(), requires_grad=False)
if head.bias is not None:
    head.bias = torch.nn.Parameter(head.bias.detach().clone().float(), requires_grad=False)
assert emb.weight.dtype == torch.float16 and head.weight.data_ptr() != emb.weight.data_ptr()
MODEL_HOLDER["model"] = model
DEV = torch.device(str(emb.weight.device))
nL = model.config.num_hidden_layers
assert max(LAYERS) <= nL, (LAYERS, nL)
say("device map", dict(Counter(dm.values())), "LM layers", nL, "hooked", LAYERS, "d", model.config.hidden_size)
tk = tok_of(proc)
ids = {w: tk.encode(w, add_special_tokens=False) for w in ("Yes", "No")}
assert len(ids["Yes"]) == 1 and len(ids["No"]) == 1, ids
YES, NO = ids["Yes"][0], ids["No"][0]
grab = Grab(model)


def save_shard(n, buf):
    if not buf:
        return
    keys = [b[0] for b in buf]
    vk = [b[0] for b in buf if "VIS" in b[1]]
    arr = dict(keys=np.array(keys), Q=np.stack([b[1]["Q"] for b in buf]))
    if vk:
        arr.update(vis_keys=np.array(vk), ENC=np.stack([b[1]["ENC"] for b in buf if "VIS" in b[1]]),
                   VIS=np.stack([b[1]["VIS"] for b in buf if "VIS" in b[1]]))
    np.savez(os.path.join(FEAT, f"feat_{n:04d}.npz"), **arr)


mine = sorted(JOBS, key=lambda j: (j["ped"], j["view"], j["key"]))
peds = sorted({j["ped"] for j in mine})
for j in mine[:2]:                                                  # D24 warm-up, discarded
    score(model, proc, frames_for(j), j["text"], DEV, YES, NO)
recs, buf, n_shard, done_peds, first = [], [], 0, [], {}
fh = open(os.path.join(OUT, "passes.jsonl"), "w")
stop = False
try:
    for pi, ped in enumerate(peds):
        if (time.time() - T0) / 3600 > MAX_SCORING_H:
            say(f"time guard at track {pi}/{len(peds)}")
            stop = True
            break
        cache = {}
        for j in [x for x in mine if x["ped"] == ped]:
            if j["view"] not in cache:
                cache[j["view"]] = frames_for(j)
            fr = cache[j["view"]]
            res, chat, cur = run_pass(model, proc, grab, j, fr, DEV, YES, NO)
            f = feats_of(cur, j["store_vis"])
            rec = {kk: v for kk, v in j.items() if kk != "text"}
            rec.update(res, T=cur["T"], per=cur["per"], thw=cur["thw"], vis_start=cur["vis_start"],
                       feat_nonfinite=nonfinite(f), feat_bytes=int(sum(v.nbytes for v in f.values())))
            if "s_cached" in j:
                rec["d_cached"] = abs(res["s"] - j["s_cached"])
            if SMOKE or j.get("check"):                             # same pass, no hooks, same process
                res0, _ = score(model, proc, fr, j["text"], DEV, YES, NO)
                rec["s_unhooked"] = res0["s"]
                rec["d_hook"] = abs(res["s"] - res0["s"])
                rec["secs_unhooked"] = res0["secs"]
            if not recs:
                json.dump(dict(chat=chat, n_tok=res["n_tok"], thw=cur["thw"], vis_start=cur["vis_start"]),
                          open(os.path.join(OUT, "prompt_example.json"), "w"), indent=1)
            recs.append(rec)
            fh.write(json.dumps(rec) + "\n"); fh.flush()
            buf.append((j["key"], f))
            if pi < N_DET_TRACKS:
                first[j["key"]] = f
        done_peds.append(ped)
        if len(buf) >= 250:
            save_shard(n_shard, buf); n_shard += 1; buf = []
        if pi % 25 == 0 and recs:
            say(f"track {pi + 1}/{len(peds)} {(time.time() - T0) / 60:.1f} min s={recs[-1]['s']:.3f} "
                f"{recs[-1]['secs']:.2f}s/pass")
finally:
    save_shard(n_shard, buf)
    fh.close()

det = []
if not stop:                                                        # determinism: re-run the first N tracks
    for ped in peds[:N_DET_TRACKS]:
        cache = {}
        for j in [x for x in mine if x["ped"] == ped]:
            if j["view"] not in cache:
                cache[j["view"]] = frames_for(j)
            res, _, cur = run_pass(model, proc, grab, j, cache[j["view"]], DEV, YES, NO)
            f2 = feats_of(cur, j["store_vis"])
            s1_ = next(r["s"] for r in recs if r["key"] == j["key"])
            det.append(dict(key=j["key"], ds=abs(s1_ - res["s"]),
                            **{f"max_abs_{n}": float(np.abs(first[j["key"]][n].astype(np.float32)
                                                            - f2[n].astype(np.float32)).max()) for n in f2}))
    json.dump(det, open(os.path.join(OUT, "determinism.json"), "w"), indent=1)
if stop:
    json.dump(sorted(j["key"] for j in mine if j["ped"] not in set(done_peds)),
              open(os.path.join(OUT, "missing_keys.json"), "w"))

import pandas as pd  # noqa: E402
df = pd.DataFrame(recs)
df.to_parquet(os.path.join(OUT, f"passes_{RUN_TAG}.parquet"))
fb = sum(os.path.getsize(p) for p in glob.glob(os.path.join(FEAT, "*.npz")))
mem = {f"cuda:{d}": round(torch.cuda.max_memory_allocated(d) / 2**30, 2) for d in range(torch.cuda.device_count())}
summ = dict(run=RUN_TAG, model=MODEL_ID, revision=MODEL_REV, layers=LAYERS, n_layers_model=nL,
            d=model.config.hidden_size, smoke=SMOKE, n_passes=len(df), expected=len(JOBS),
            n_nan_logits=int(df.nan.sum()), n_retry=int(df.retry_fp32_vision.sum()),
            n_feat_nonfinite=int(df.feat_nonfinite.sum()),
            secs_by_view=df.groupby("view").secs.mean().round(3).to_dict(),
            secs_unhooked_by_view=df.groupby("view").secs_unhooked.mean().round(3).to_dict() if "secs_unhooked" in df else None,
            n_tok_by_view=df.groupby("view").n_tok.mean().round(1).to_dict(),
            T_by_view={v: sorted(int(t) for t in g["T"].unique()) for v, g in df.groupby("view")},
            feat_mb_per_pass={("vis" if sv else "q_only"): round(float(g.feat_bytes.mean()) / 1e6, 4)
                              for sv, g in df.groupby("store_vis")},
            feat_mb_total=round(fb / 1e6, 2),
            max_d_hook=float(df.d_hook.max()) if "d_hook" in df else None,
            max_d_cached=float(df.d_cached.max()) if "d_cached" in df else None,
            d_cached_by_view=df.groupby("view").d_cached.max().to_dict() if "d_cached" in df else None,
            determinism=dict(n=len(det), max_ds=max([d["ds"] for d in det], default=None),
                             **{n: max([d.get(f"max_abs_{n}", 0) for d in det], default=None) for n in ("Q", "ENC", "VIS")}),
            peak_alloc_gb=mem, device_map_counts=dict(Counter(dm.values())), kernel_hours=(time.time() - T0) / 3600)
json.dump(summ, open(os.path.join(OUT, "summary.json"), "w"), indent=1, default=str)
say(json.dumps(summ, indent=1, default=str))
say("DONE")
