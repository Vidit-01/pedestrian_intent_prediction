# ==== run7b_kernel.py : Qwen2.5-VL-7B scorer (Kaggle T4 x2), one model split over both GPUs ====
# Inlined by build_run7b.py AFTER: config cell (RUN_TAG, MODEL_ID, MODEL_REV, FAMILY, WIDTH, IVL_SIZE, JOBS_B64,
# DETERMINISM_N, MAX_SCORING_H), pilot src/pidvlm.py, and the frozen scoring functions of
# seeing_or_reasoning/src/sor_score.py (tok_of .. diag_settings, verbatim). Load path = the smoke test (S7-04, S7-05).
# Run loop = the 3B worker (sort by ped/view/key, 2 discarded warm-up passes, fp32-vision NaN retry, incremental
# jsonl with resume, determinism check on the first N jobs) in a single process. Outputs match the 3B scorer:
# scores_<RUN_TAG>.parquet, summary.json, determinism.json, config.yaml, run_log.txt.
# MAX_SCORING_H: scoring stops cleanly after this many hours (GPU quota guard); the rest is listed in missing_keys.json.
import base64, gzip, glob, json, math, os, shutil, subprocess, sys, time
from collections import Counter, defaultdict

OUT = "/kaggle/working"
os.environ["HF_HOME"] = "/tmp/hf"                       # never /kaggle/working (20 GB cap)
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")   # D24
T_KERNEL = time.time()


def say(*a):
    print(*a, flush=True)
    with open(os.path.join(OUT, "run_log.txt"), "a") as f:
        print(*a, file=f)


subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==4.51.3", "accelerate==1.6.0"], check=True)
import torch  # noqa: E402


def find(name):
    hits = sorted(glob.glob(f"/kaggle/input/**/{name}", recursive=True), key=len)
    return hits[0] if hits else None


JOBS = [json.loads(l) for l in gzip.decompress(base64.b64decode(JOBS_B64)).decode().splitlines()]
assert len({j["key"] for j in JOBS}) == len(JOBS), "duplicate job keys"
say(f"{RUN_TAG}: {len(JOBS)} jobs; conds {dict(Counter(j['cond'] for j in JOBS))}; "
    f"views {dict(Counter(j.get('view') for j in JOBS))}; GPUs "
    f"{subprocess.run(['nvidia-smi', '-L'], capture_output=True, text=True).stdout.strip()}")
ROWS, FR, CROPS = {}, None, None
if any(j["kind"] == "video" for j in JOBS):
    s1 = find(globals().get("SAMPLES_FILE", "samples_val_S1.jsonl"))
    ROWS = {json.loads(l)["ped"]: json.loads(l) for l in open(s1)}
    if any(j.get("view") == "full" for j in JOBS):
        FR = "/tmp/frames_root"
        if not os.path.isdir(os.path.join(FR, "frames")):
            os.makedirs(FR, exist_ok=True)
            subprocess.run(["tar", "-xf", os.path.join(os.path.dirname(s1), "frames.tar"), "-C", FR], check=True)
        FR = os.path.join(FR, "frames")
    if any(j.get("view") in ("person", "scene") for j in JOBS):
        CROPS = "/tmp/crops_root"
        if not os.path.isdir(os.path.join(CROPS, "crops")):
            os.makedirs(CROPS, exist_ok=True)
            subprocess.run(["tar", "-xf", find("crops.tar"), "-C", CROPS], check=True)
        CROPS = os.path.join(CROPS, "crops")
MODEL_HOLDER = {}

from huggingface_hub import snapshot_download  # noqa: E402
snapshot_download(MODEL_ID, revision=MODEL_REV)
import transformers  # noqa: E402
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration  # noqa: E402
say("torch", torch.__version__, "transformers", transformers.__version__)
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
say("device map", dict(Counter(dm.values())), "head on", head.weight.device, "inputs to", DEV)
tk = tok_of(proc)
ids = {w: tk.encode(w, add_special_tokens=False) for w in ("Yes", "No")}
assert len(ids["Yes"]) == 1 and len(ids["No"]) == 1, ids
YES, NO = ids["Yes"][0], ids["No"][0]

path = os.path.join(OUT, f"scores_{RUN_TAG}.jsonl")
done = {json.loads(l)["key"] for l in open(path)} if os.path.exists(path) else set()
mine = sorted([j for j in JOBS if j["key"] not in done], key=lambda j: (j["ped"], str(j.get("view")), j["key"]))
say(f"{len(mine)} jobs to score, {len(done)} already done")
for j in mine[:2]:                                                  # D24 warm-up, discarded
    score(model, proc, frames_for(j) if j["kind"] == "video" else None, j["text"], DEV, YES, NO)


def score_job(j, fr):
    res, chat = score(model, proc, fr, j["text"], DEV, YES, NO)
    res["retry_fp32_vision"] = False
    if res["nan"] and j["kind"] == "video":
        try:
            for m in vision_modules(model):
                m.float()
            res, chat = score(model, proc, fr, j["text"], DEV, YES, NO)
            res["retry_fp32_vision"] = True
        finally:
            for m in vision_modules(model):
                m.half()
        say(f"NaN at {j['key']} -> retry s={res['s']} nan={res['nan']}")
    return res, chat


fh = open(path, "a")
cache_key, cache, t0, stopped = None, None, time.time(), False
for n, j in enumerate(mine):
    if (time.time() - T_KERNEL) / 3600 > MAX_SCORING_H:
        stopped = True
        say(f"time guard: stopping after {n} jobs ({MAX_SCORING_H} h)")
        break
    fr = None
    if j["kind"] == "video":
        ck = (j["ped"], j["view"])
        if ck != cache_key:
            cache_key, cache = ck, frames_for(j)
        fr = cache
    res, chat = score_job(j, fr)
    if n == 0:
        json.dump(dict(chat=chat, n_tok=res["n_tok"], token_ids=ids), open(os.path.join(OUT, "prompt_example.json"), "w"), indent=1)
    rec = {k: v for k, v in j.items() if k != "text"}
    rec.update(res)
    fh.write(json.dumps(rec) + "\n"); fh.flush()
    if n % 200 == 0:
        say(f"{n}/{len(mine)} {(time.time() - t0) / 60:.1f} min s={res['s']:.3f} mass={res['mass']:.3f} "
            f"top={res['top_tok']!r} {res['secs']:.2f}s/pass")
fh.close()

recs = [json.loads(l) for l in open(path)]
byk = {j["key"]: j for j in JOBS}
if not stopped and recs:                                            # determinism: first N rescored + job 0 repeated N times
    out = []
    for r in recs[:DETERMINISM_N]:
        j = byk[r["key"]]
        s2 = score(model, proc, frames_for(j) if j["kind"] == "video" else None, j["text"], DEV, YES, NO)[0]["s"]
        out.append(dict(key=r["key"], s1=r["s"], s2=s2, abs_diff=abs(r["s"] - s2)))
    j = byk[recs[0]["key"]]
    rep = [score(model, proc, frames_for(j) if j["kind"] == "video" else None, j["text"], DEV, YES, NO)[0]["s"]
           for _ in range(DETERMINISM_N)]
    det = dict(rescore=out, repeat_key=j["key"], repeat_s=rep,
               max_abs_diff=max([o["abs_diff"] for o in out] + [max(rep) - min(rep)]))
    json.dump(det, open(os.path.join(OUT, "determinism.json"), "w"), indent=1)
    say("determinism max |ds| =", det["max_abs_diff"])

import pandas as pd  # noqa: E402
df = pd.DataFrame(recs)
if "cues" in df:
    df["cues"] = df["cues"].map(json.dumps)
df.to_parquet(os.path.join(OUT, f"scores_{RUN_TAG}.parquet"))
missing = sorted(set(byk) - set(df.key))
json.dump(missing, open(os.path.join(OUT, "missing_keys.json"), "w"))
mem = {f"cuda:{d}": round(torch.cuda.max_memory_allocated(d) / 2**30, 2) for d in range(torch.cuda.device_count())}
summ = dict(run=RUN_TAG, model=MODEL_ID, revision=MODEL_REV, family=FAMILY, n_passes=len(df), expected=len(JOBS),
            n_missing=len(missing), stopped_by_time_guard=stopped, secs_mean=float(df.secs.mean()),
            secs_by_view={str(k): float(v) for k, v in df.groupby(df["view"].astype(str)).secs.mean().items()},
            n_tok_mean=float(df.n_tok.mean()), n_nan=int(df.nan.sum()),
            n_retry=int((df.retry_fp32_vision == True).sum()), mass_median=float(df.mass.median()),
            mass_min=float(df.mass.min()), top_tokens=dict(Counter(df.top_tok).most_common(8)),
            logits_dtype=dict(Counter(df.logits_dtype)), sd_s=float(df.s.std()), yes_rate=float((df.s > 0).mean()),
            peak_alloc_gb=mem, device_map_counts=dict(Counter(dm.values())), kernel_hours=(time.time() - T_KERNEL) / 3600)
if os.path.exists(os.path.join(OUT, "determinism.json")):
    summ["determinism_max_abs_ds"] = json.load(open(os.path.join(OUT, "determinism.json")))["max_abs_diff"]
json.dump(summ, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
say(json.dumps(summ, indent=1))
import yaml  # noqa: E402
yaml.safe_dump(dict(run=RUN_TAG, family=FAMILY, model_id=MODEL_ID, model_revision=MODEL_REV,
                    dtype="float16 backbone; final norm + lm_head fp32 (D14)", attn="sdpa",
                    device_map="auto (one copy over 2 GPUs, S7-04)", width=WIDTH, ivl_size=IVL_SIZE, fps=30.0,
                    n_frames=16, system=SYSTEM, transformers="4.51.3", deterministic=True),
               open(os.path.join(OUT, "config.yaml"), "w"), sort_keys=False)
say("DONE")
