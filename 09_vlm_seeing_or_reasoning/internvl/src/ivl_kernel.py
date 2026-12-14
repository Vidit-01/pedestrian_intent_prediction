# ==== ivl_kernel.py : InternVL3 Stage 0 smoke (Kaggle T4 x2) ====
# Assembled by internvl/build_stage0.py into one script, run twice by the notebook driver:
#   IVL_MODE=main  : all smoke jobs + top-5 diagnostic + same-session determinism re-run
#   IVL_MODE=fresh : a new process (new CUDA context, model reloaded) re-scores the determinism subset
# Before this file: config constants, pilot src/pidvlm.py (render, load_frames, SYSTEM), and the frozen scoring
# functions of seeing_or_reasoning/src/sor_score.py, tok_of .. diag_settings VERBATIM (FAMILY = "internvl", the D13
# protocol: each frame 448x448 bicubic, ImageNet norm, one tile per frame, "Frame{i}: <image>" x16 + text, our system
# message; Yes/No logits from the language model on the merged embeddings; D14 fp32 final norm + lm_head).
# Only the loader differs from load_model(): device_map instead of .to(dev), so the 8B can be split over 2 GPUs (IV-02).
import base64, gzip, glob, hashlib, json, os, subprocess, sys, time
from collections import Counter, defaultdict

OUT = "/kaggle/working"
MODE = os.environ.get("IVL_MODE", "main")
T_KERNEL = time.time()


def say(*a):
    print(*a, flush=True)
    with open(os.path.join(OUT, "run_log.txt"), "a") as f:
        print(f"[{MODE}]", *a, file=f)


def find(name):
    hits = sorted(glob.glob(f"/kaggle/input/**/{name}", recursive=True), key=len)
    return hits[0] if hits else None


JOBS = [json.loads(l) for l in gzip.decompress(base64.b64decode(JOBS_B64)).decode().splitlines()]
assert len({j["key"] for j in JOBS}) == len(JOBS), "duplicate job keys"
DET_PEDS = sorted({j["ped"] for j in JOBS})[:N_DET_TRACKS]
if MODE == "fresh":
    JOBS = [j for j in JOBS if j["ped"] in DET_PEDS and j.get("det")]
say(f"{RUN_TAG} {MODE}: {len(JOBS)} jobs, {len({j['ped'] for j in JOBS})} tracks; "
    f"types {dict(Counter(j['jtype'] for j in JOBS))}")

s1 = find(SAMPLES_FILE)
assert s1, f"{SAMPLES_FILE} missing: attach pid-vlm-pilot-data"
assert hashlib.sha256(open(s1, "rb").read()).hexdigest() == SAMPLES_SHA256, "samples file sha256 mismatch"
ROWS = {json.loads(l)["ped"]: json.loads(l) for l in open(s1)}
say(f"data gate passed: samples sha256 {SAMPLES_SHA256[:12]}..., {len(ROWS)} rows")
FR = "/tmp/frames_root"
if not os.path.isdir(os.path.join(FR, "frames")):
    os.makedirs(FR, exist_ok=True)
    subprocess.run(["tar", "-xf", os.path.join(os.path.dirname(s1), "frames.tar"), "-C", FR], check=True)
FR = os.path.join(FR, "frames")
CROPS = "/tmp/crops_root"
if not os.path.isdir(os.path.join(CROPS, "crops")):
    os.makedirs(CROPS, exist_ok=True)
    ct = find("crops.tar")
    assert ct, "crops.tar missing: attach pid-vlm-sor-crops"
    subprocess.run(["tar", "-xf", ct, "-C", CROPS], check=True)
CROPS = os.path.join(CROPS, "crops")
MODEL_HOLDER = {}
q = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid,name", "--format=csv,noheader"], capture_output=True, text=True).stdout
GPU_UUID = {int(l.split(",")[0]): l.split(",")[1].strip() for l in q.strip().splitlines()}

from huggingface_hub import snapshot_download  # noqa: E402
snapshot_download(MODEL_ID, revision=MODEL_REV)
import transformers  # noqa: E402
from transformers import AutoConfig, AutoModel, AutoTokenizer  # noqa: E402
say("torch", torch.__version__, "transformers", transformers.__version__, "GPUs", GPU_UUID)
set_determinism(True)

# ---- loader: = load_model() InternVL branch, with a device map (IV-02)
if N_GPU_MODEL == 1:
    DMAP = {"": 0}
else:
    from accelerate import init_empty_weights
    cfgm = AutoConfig.from_pretrained(MODEL_ID, revision=MODEL_REV, trust_remote_code=True)
    with init_empty_weights():
        meta = AutoModel.from_config(cfgm, trust_remote_code=True, torch_dtype=torch.float16)
    nL = len(meta.language_model.model.layers)
    DMAP = {}
    for n, _ in meta.named_children():                       # vision_model, mlp1, ... -> GPU 0
        if n != "language_model":
            DMAP[n] = 0
    for n, _ in meta.language_model.named_children():        # lm_head -> GPU 0
        if n != "model":
            DMAP[f"language_model.{n}"] = 0
    for n, _ in meta.language_model.model.named_children():  # embed_tokens, norm, rotary_emb -> GPU 0
        if n != "layers":
            DMAP[f"language_model.model.{n}"] = 0
    for i in range(nL):
        DMAP[f"language_model.model.layers.{i}"] = 0 if i < GPU0_LAYERS else 1
    del meta
model = AutoModel.from_pretrained(MODEL_ID, revision=MODEL_REV, torch_dtype=torch.float16, low_cpu_mem_usage=True,
                                  use_flash_attn=False, trust_remote_code=True, device_map=DMAP).eval()
proc = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REV, trust_remote_code=True, use_fast=False)
model.img_context_token_id = proc.convert_tokens_to_ids("<IMG_CONTEXT>")
model.language_model.config._attn_implementation = "sdpa"
lm, head = model.language_model.model, model.language_model.lm_head
lm.norm.float()                                                     # D14 (verbatim from load_model)
lm.norm.register_forward_pre_hook(lambda m, args: (args[0].float(), *args[1:]))
head.weight = torch.nn.Parameter(head.weight.detach().clone().float(), requires_grad=False)
if head.bias is not None:
    head.bias = torch.nn.Parameter(head.bias.detach().clone().float(), requires_grad=False)
emb = model.get_input_embeddings()
assert emb.weight.dtype == torch.float16 and head.weight.data_ptr() != emb.weight.data_ptr()
MODEL_HOLDER["model"] = model
DEV = emb.weight.device
assert next(model.vision_model.parameters()).device == DEV and next(model.mlp1.parameters()).device == DEV
NG = torch.cuda.device_count()
MEM_LOAD = {f"cuda:{d}": round(torch.cuda.memory_allocated(d) / 2**30, 2) for d in range(NG)}
dev_of = Counter(str(p.device) for p in model.parameters())
say("loaded; params by device", dict(dev_of), "| mem after load GB", MEM_LOAD, "| template", model.template,
    "| num_image_token", model.num_image_token, "| llm layers", len(lm.layers),
    "| tie_word_embeddings", getattr(model.language_model.config, "tie_word_embeddings", None))

tk = tok_of(proc)
IDS = {w: tk.encode(w, add_special_tokens=False) for w in ("Yes", "No", " Yes", " No", "yes", "no")}
assert len(IDS["Yes"]) == 1 and len(IDS["No"]) == 1, IDS
YES, NO = IDS["Yes"][0], IDS["No"][0]
say("answer token ids", IDS)

JT = sorted(JOBS, key=lambda j: (j["ped"], str(j.get("view")), j["key"]))
for j in JT[:2]:                                                    # D24 warm-up, discarded
    score(model, proc, frames_for(j) if j["kind"] == "video" else None, j["text"], DEV, YES, NO)


def score_job(j, fr):
    res, chat = score(model, proc, fr, j["text"], DEV, YES, NO)
    res["retry_fp32_vision"] = False
    if res["nan"] and j["kind"] == "video":                         # D12 retry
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


def run(jobs, path):
    fh = open(path, "w")
    cache_key, cache, recs = None, None, []
    for n, j in enumerate(jobs):
        if (time.time() - T_KERNEL) / 3600 > MAX_SCORING_H:
            say(f"time guard: stopping after {n} jobs")
            break
        fr = None
        if j["kind"] == "video":
            ck = (j["ped"], j["view"])
            if ck != cache_key:
                cache_key, cache = ck, frames_for(j)
            fr = cache
        res, chat = score_job(j, fr)
        if n == 0 or (j["kind"] == "text" and not any(r["kind"] == "text" for r in recs)):
            json.dump(dict(chat=chat, n_tok=res["n_tok"], token_ids=IDS, key=j["key"]),
                      open(os.path.join(OUT, f"prompt_example_{MODE}_{j['kind']}.json"), "w"), indent=1)
        rec = {k: v for k, v in j.items() if k != "text"}
        rec.update(res)
        rec["gpus"] = ",".join(GPU_UUID[d] for d in range(N_GPU_MODEL))    # the GPU(s) holding the model
        recs.append(rec)
        fh.write(json.dumps(rec) + "\n"); fh.flush()
        if n % 50 == 0:
            say(f"{n}/{len(jobs)} {j['jtype']} s={res['s']:.3f} mass={res['mass']:.3f} top={res['top_tok']!r} "
                f"{res['secs']:.2f}s n_tok={res['n_tok']}")
    fh.close()
    return recs


recs = run(JT, os.path.join(OUT, f"scores_{MODE}.jsonl"))

if MODE == "main":
    # top-5 next tokens for 3 tracks x (perception walking full, R2 oracle sp1, R0 C2), YN order
    byk = {j["key"]: j for j in JOBS}
    top5 = []
    for p in sorted({j["ped"] for j in JOBS})[:3]:
        for key in (f"{p}|P|walking|full|YN", f"{p}|R2|oracle|sp1|YN", f"{p}|R0|C2|full|YN"):
            j = byk[key]
            fr = frames_for(j) if j["kind"] == "video" else None
            chat, inp = build_inputs(proc, fr, j["text"], DEV)
            with torch.inference_mode():
                lp = forward_logits(model, inp).float().log_softmax(-1)
            v, i = lp.topk(5)
            top5.append(dict(key=key, top5=[[tk.decode([int(a)]), int(a), round(float(b.exp()), 5)] for a, b in zip(i, v)],
                             p_variants={w: round(float(lp[IDS[w][0]].exp()), 6) for w in IDS if len(IDS[w]) == 1}))
            say("top5", key, top5[-1]["top5"])
    json.dump(top5, open(os.path.join(OUT, "top5.json"), "w"), indent=1)
    # same-session determinism: re-score the determinism subset in this process
    first = {r["key"]: r["s"] for r in recs}
    sub = [j for j in JT if j["ped"] in DET_PEDS and j.get("det")]
    rep = run(sub, os.path.join(OUT, "scores_main_rerun.jsonl"))
    d = [abs(first[r["key"]] - r["s"]) for r in rep if r["key"] in first]
    json.dump(dict(n=len(d), max_abs_ds=max(d) if d else None), open(os.path.join(OUT, "det_same_session.json"), "w"), indent=1)
    say("same-session determinism max |ds| =", max(d) if d else None, "over", len(d))

import pandas as pd  # noqa: E402
df = pd.DataFrame(recs)
if "cues" in df:
    df["cues"] = df["cues"].map(json.dumps)
df.to_parquet(os.path.join(OUT, f"scores_{RUN_TAG}_{MODE}.parquet"))
PEAK = {f"cuda:{d}": round(torch.cuda.max_memory_allocated(d) / 2**30, 2) for d in range(NG)}
g = df.groupby("jtype")
by = {t: dict(n=int(len(x)), secs=round(float(x.secs.mean()), 3), n_tok=round(float(x.n_tok.mean()), 1),
              n_nan=int(x.nan.sum()), n_retry=int(x.retry_fp32_vision.sum()), mass_median=round(float(x.mass.median()), 4),
              mass_min=round(float(x.mass.min()), 4), yes_rate=round(float((x.s > 0).mean()), 3),
              sd_s=round(float(x.s.std()), 3)) for t, x in g}
summ = dict(run=RUN_TAG, mode=MODE, model=MODEL_ID, revision=MODEL_REV, family=FAMILY, n_passes=len(df),
            expected=len(JOBS), by_jtype=by, n_nan_after_retry=int((df.nan & True).sum()),
            retry_share=float(df.retry_fp32_vision.mean()), top_tokens=dict(Counter(df.top_tok).most_common(8)),
            logits_dtype=dict(Counter(df.logits_dtype)), answer_ids=IDS, num_image_token=int(model.num_image_token),
            visual_tokens_per_video_pass=int(model.num_image_token) * 16, template=model.template,
            device_map=DMAP if N_GPU_MODEL > 1 else {"": 0}, params_by_device=dict(dev_of), mem_after_load_gb=MEM_LOAD,
            peak_alloc_gb=PEAK, gpu_uuid=GPU_UUID, kernel_hours=(time.time() - T_KERNEL) / 3600)
json.dump(summ, open(os.path.join(OUT, f"summary_{MODE}.json"), "w"), indent=1)
say(json.dumps({k: v for k, v in summ.items() if k != "device_map"}, indent=1))
say("DONE", MODE)
