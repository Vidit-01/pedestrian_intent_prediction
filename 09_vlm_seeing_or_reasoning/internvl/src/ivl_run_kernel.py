# ==== ivl_run_kernel.py : InternVL3 production scorer (Kaggle T4 x2) ====
# Assembled by internvl/build_runs.py into one script after: config constants, pilot src/pidvlm.py, and the frozen
# scoring functions of seeing_or_reasoning/src/sor_score.py (tok_of .. diag_settings, VERBATIM; FAMILY = "internvl",
# D13 input protocol, D14 fp32 final norm + lm_head). Loader = the Stage 0 smoke loader (IV-02).
# One process per model copy: 8B = one copy over both GPUs (WORKER 0 of 1); 2B = one copy per GPU, two processes,
# jobs sharded by pedestrian (WORKER k of 2, CUDA_VISIBLE_DEVICES=k). Run loop = the 7B scorer (sorted by ped/view/key,
# 2 discarded warm-up passes, D12 fp32-vision NaN retry, incremental jsonl with resume, time guard, determinism check).
import base64, gzip, glob, hashlib, json, os, subprocess, sys, time
from collections import Counter

OUT = "/kaggle/working"
WORKER, NWORK = int(os.environ.get("IVL_WORKER", "0")), int(os.environ.get("IVL_NWORK", "1"))
T_KERNEL = float(os.environ.get("IVL_T0", time.time()))


def say(*a):
    print(f"[w{WORKER}]", *a, flush=True)
    with open(os.path.join(OUT, f"run_log_w{WORKER}.txt"), "a") as f:
        print(*a, file=f)


def find(name):
    hits = sorted(glob.glob(f"/kaggle/input/**/{name}", recursive=True), key=len)
    return hits[0] if hits else None


ALL = [json.loads(l) for l in gzip.decompress(base64.b64decode(JOBS_B64)).decode().splitlines()]
assert len({j["key"] for j in ALL}) == len(ALL), "duplicate job keys"
PEDS = sorted({j["ped"] for j in ALL})
MYPEDS = set(PEDS[WORKER::NWORK])
JOBS = [j for j in ALL if j["ped"] in MYPEDS]
q = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid,name", "--format=csv,noheader"], capture_output=True, text=True).stdout
GPU_UUID = [l.split(",")[1].strip() for l in q.strip().splitlines()]     # visible GPUs of this process, in order
say(f"{RUN_TAG}: {len(JOBS)}/{len(ALL)} jobs, {len(MYPEDS)} peds; conds {dict(Counter(j['cond'] for j in JOBS))}; "
    f"views {dict(Counter(j.get('view') for j in JOBS))}; GPUs {GPU_UUID}")

ROWS, FR, CROPS, SAMPLES_SHA = {}, None, None, None
if any(j["kind"] == "video" for j in JOBS):
    s1 = find(SAMPLES_FILE)
    assert s1, f"{SAMPLES_FILE} missing"
    SAMPLES_SHA = hashlib.sha256(open(s1, "rb").read()).hexdigest()
    if EXPECT_SAMPLES_SHA:
        assert SAMPLES_SHA == EXPECT_SAMPLES_SHA, f"samples sha256 mismatch {SAMPLES_SHA}"
    ROWS = {json.loads(l)["ped"]: json.loads(l) for l in open(s1)}
    if any(j.get("view") == "full" for j in JOBS):
        FR = f"/tmp/frames_root_w{WORKER}"
        if not os.path.isdir(os.path.join(FR, "frames")):
            os.makedirs(FR, exist_ok=True)
            subprocess.run(["tar", "-xf", os.path.join(os.path.dirname(s1), "frames.tar"), "-C", FR], check=True)
        FR = os.path.join(FR, "frames")
    if any(j.get("view") in ("person", "scene") for j in JOBS):
        CROPS = f"/tmp/crops_root_w{WORKER}"
        if not os.path.isdir(os.path.join(CROPS, "crops")):
            os.makedirs(CROPS, exist_ok=True)
            ct = find("crops.tar")
            assert ct, "crops.tar missing"
            subprocess.run(["tar", "-xf", ct, "-C", CROPS], check=True)
        CROPS = os.path.join(CROPS, "crops")
    say(f"data: {s1} sha256 {SAMPLES_SHA[:16]} rows {len(ROWS)}")
MODEL_HOLDER = {}

import transformers  # noqa: E402
from transformers import AutoConfig, AutoModel, AutoTokenizer  # noqa: E402
say("torch", torch.__version__, "transformers", transformers.__version__)
set_determinism(True)
if N_GPU_MODEL == 1:
    DMAP = {"": 0}
else:
    from accelerate import init_empty_weights
    cfgm = AutoConfig.from_pretrained(MODEL_ID, revision=MODEL_REV, trust_remote_code=True)
    with init_empty_weights():
        meta = AutoModel.from_config(cfgm, trust_remote_code=True, torch_dtype=torch.float16)
    nL = len(meta.language_model.model.layers)
    DMAP = {}
    for n, _ in meta.named_children():
        if n != "language_model":
            DMAP[n] = 0
    for n, _ in meta.language_model.named_children():
        if n != "model":
            DMAP[f"language_model.{n}"] = 0
    for n, _ in meta.language_model.model.named_children():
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
lm.norm.float()                                                     # D14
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
dev_of = Counter(str(p.device) for p in model.parameters())
say("loaded; params by device", dict(dev_of), "template", model.template, "num_image_token", model.num_image_token)
tk = tok_of(proc)
IDS = {w: tk.encode(w, add_special_tokens=False) for w in ("Yes", "No")}
assert len(IDS["Yes"]) == 1 and len(IDS["No"]) == 1, IDS
YES, NO = IDS["Yes"][0], IDS["No"][0]
assert [YES, NO] == EXPECT_IDS, (YES, NO)

path = os.path.join(OUT, f"scores_{RUN_TAG}_w{WORKER}.jsonl")
done = {json.loads(l)["key"] for l in open(path)} if os.path.exists(path) else set()
mine = sorted([j for j in JOBS if j["key"] not in done], key=lambda j: (j["ped"], str(j.get("view")), j["key"]))
say(f"{len(mine)} jobs to score, {len(done)} already done")
for j in mine[:2]:                                                  # D24 warm-up, discarded
    score(model, proc, frames_for(j) if j["kind"] == "video" else None, j["text"], DEV, YES, NO)


def score_job(j, fr):
    res, chat = score(model, proc, fr, j["text"], DEV, YES, NO)
    res["retry_fp32_vision"] = False
    if res["nan"] and j["kind"] == "video":                         # D12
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


GPUS = ",".join(GPU_UUID[:N_GPU_MODEL])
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
        json.dump(dict(chat=chat, n_tok=res["n_tok"], token_ids=IDS), open(os.path.join(OUT, f"prompt_example_w{WORKER}.json"), "w"), indent=1)
    rec = {k: v for k, v in j.items() if k != "text"}
    rec.update(res)
    rec["gpus"] = GPUS
    fh.write(json.dumps(rec) + "\n"); fh.flush()
    if n % 200 == 0:
        say(f"{n}/{len(mine)} {(time.time() - t0) / 60:.1f} min s={res['s']:.3f} mass={res['mass']:.3f} "
            f"top={res['top_tok']!r} {res['secs']:.2f}s/pass")
fh.close()

recs = [json.loads(l) for l in open(path)]
byk = {j["key"]: j for j in JOBS}
if not stopped and recs:
    out = []
    for r in recs[:DETERMINISM_N]:
        j = byk[r["key"]]
        s2 = score(model, proc, frames_for(j) if j["kind"] == "video" else None, j["text"], DEV, YES, NO)[0]["s"]
        out.append(dict(key=r["key"], s1=r["s"], s2=s2, abs_diff=abs(r["s"] - s2)))
    det = dict(rescore=out, max_abs_diff=max(o["abs_diff"] for o in out))
    json.dump(det, open(os.path.join(OUT, f"determinism_w{WORKER}.json"), "w"), indent=1)
    say("determinism max |ds| =", det["max_abs_diff"])
mem = {f"cuda:{d}": round(torch.cuda.max_memory_allocated(d) / 2**30, 2) for d in range(NG)}
json.dump(dict(worker=WORKER, stopped_by_time_guard=stopped, peak_alloc_gb=mem, params_by_device=dict(dev_of),
               samples_sha256=SAMPLES_SHA, answer_ids=IDS, gpu_uuid=GPU_UUID,
               num_image_token=int(model.num_image_token), template=model.template),
          open(os.path.join(OUT, f"worker_w{WORKER}.json"), "w"), indent=1)
say("DONE")
