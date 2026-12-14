# ==== smoke7b_kernel.py : Qwen2.5-VL-7B feasibility smoke test (Kaggle T4 x2), PIE val, 10 tracks ====
# Inlined by build_smoke.py AFTER: config cell (SESSION, MODEL_ID, MODEL_REV, WIDTH, FAMILY, JOBS_B64, R4_B64,
# TOP5_TRACKS), pilot src/pidvlm.py, and the frozen scoring functions of seeing_or_reasoning/src/sor_score.py
# (tok_of .. diag_settings, copied verbatim). One model copy split over both GPUs with device_map="auto".
# No analysis: per-job s, NaN/inf, wall time, memory, determinism, top-5 tokens.
import base64, gzip, glob, json, math, os, shutil, subprocess, sys, time
from collections import Counter, defaultdict

OUT = "/kaggle/working"
os.environ["HF_HOME"] = "/tmp/hf"                       # never /kaggle/working (20 GB cap)
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")   # D24
RES = {"session": SESSION, "model": MODEL_ID, "revision": MODEL_REV}


def say(*a):
    print(*a, flush=True)
    with open(os.path.join(OUT, "run_log.txt"), "a") as f:
        print(*a, file=f)


def disk():
    r = {}
    for p in ("/tmp", "/kaggle/working"):
        u = shutil.disk_usage(p)
        r[p] = dict(free_gb=round(u.free / 1e9, 2), total_gb=round(u.total / 1e9, 2))
    return r


def dump():
    json.dump(RES, open(os.path.join(OUT, f"smoke_result_{SESSION}.json"), "w"), indent=1, default=str)


subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==4.51.3", "accelerate==1.6.0"], check=True)
import torch  # noqa: E402

RES["gpus"] = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout.strip().splitlines()
RES["torch"] = torch.__version__
say("GPUs", RES["gpus"])
RES["disk_before_download"] = disk()


def find(name):
    hits = sorted(glob.glob(f"/kaggle/input/**/{name}", recursive=True), key=len)
    return hits[0] if hits else None


JOBS = [json.loads(l) for l in gzip.decompress(base64.b64decode(JOBS_B64)).decode().splitlines()]
R4T = json.loads(gzip.decompress(base64.b64decode(R4_B64)).decode())
s1 = find("samples_val_S1.jsonl")
ROWS = {json.loads(l)["ped"]: json.loads(l) for l in open(s1)}
FR = "/tmp/frames_root"
if not os.path.isdir(os.path.join(FR, "frames")):
    os.makedirs(FR, exist_ok=True)
    subprocess.run(["tar", "-xf", os.path.join(os.path.dirname(s1), "frames.tar"), "-C", FR], check=True)
FR = os.path.join(FR, "frames")
CROPS = "/tmp/crops_root"
if not os.path.isdir(os.path.join(CROPS, "crops")):
    os.makedirs(CROPS, exist_ok=True)
    subprocess.run(["tar", "-xf", find("crops.tar"), "-C", CROPS], check=True)
CROPS = os.path.join(CROPS, "crops")
MODEL_HOLDER = {}
say(f"{len(JOBS)} base jobs {dict(Counter(j['cond'] for j in JOBS))}; R4 table {len(R4T)}")

# ---------------------------------------------------------------- download
from huggingface_hub import snapshot_download  # noqa: E402
t0 = time.time()
snapshot_download(MODEL_ID, revision=MODEL_REV)
RES["download_min"] = round((time.time() - t0) / 60, 2)
RES["disk_after_download"] = disk()
say("download", RES["download_min"], "min; disk", RES["disk_after_download"])
dump()

# ---------------------------------------------------------------- load (fp16, device_map auto, sdpa) + D14
import transformers  # noqa: E402
from transformers import AutoConfig, AutoProcessor, Qwen2_5_VLForConditionalGeneration  # noqa: E402
RES["transformers"] = transformers.__version__
cfg = AutoConfig.from_pretrained(MODEL_ID, revision=MODEL_REV)
RES["tie_word_embeddings"] = bool(getattr(cfg, "tie_word_embeddings", None))
RES["config_torch_dtype"] = str(getattr(cfg, "torch_dtype", None))
set_determinism(True)
try:
    t0 = time.time()
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        MODEL_ID, revision=MODEL_REV, torch_dtype=torch.float16, attn_implementation="sdpa",
        device_map="auto").eval()
    RES["load_min"] = round((time.time() - t0) / 60, 2)
except Exception as e:                                          # no quantisation fallback, by design
    RES["load_error"] = repr(e)
    dump()
    raise
dm = dict(model.hf_device_map)
RES["device_map_counts"] = dict(Counter(str(v) for v in dm.values()))
RES["device_map"] = {k: str(v) for k, v in dm.items()}
RES["offloaded"] = sorted(k for k, v in dm.items() if str(v) in ("cpu", "disk"))
lay = defaultdict(list)
for k, v in dm.items():
    if ".layers." in k and "visual" not in k:
        lay[str(v)].append(int(k.split(".layers.")[1].split(".")[0]))
RES["lm_layers_by_device"] = {d: [min(v), max(v), len(v)] for d, v in lay.items()}
if RES["offloaded"]:
    RES["blocker"] = "device_map placed modules on CPU/disk: does not fit on GPU in fp16"
    dump()
    raise SystemExit(RES["blocker"])
proc = AutoProcessor.from_pretrained(MODEL_ID, revision=MODEL_REV)
lm, head = model.model, model.lm_head
emb = model.get_input_embeddings()
RES["head_shares_embedding_storage"] = head.weight.data_ptr() == emb.weight.data_ptr()
# D14, same code path as the 3B scorer: fp32 norm (+ input cast) and a separate fp32 copy of lm_head
lm.norm.float()
lm.norm.register_forward_pre_hook(lambda m, args: (args[0].float(), *args[1:]))
head.weight = torch.nn.Parameter(head.weight.detach().clone().float(), requires_grad=False)
if head.bias is not None:
    head.bias = torch.nn.Parameter(head.bias.detach().clone().float(), requires_grad=False)
assert emb.weight.dtype == torch.float16 and head.weight.data_ptr() != emb.weight.data_ptr()
RES["head_device"], RES["embed_device"], RES["visual_device"] = (str(head.weight.device), str(emb.weight.device),
                                                                  str(next(model.visual.parameters()).device))
MODEL_HOLDER["model"] = model
NDEV = torch.cuda.device_count()


def mem():
    out = {}
    for d in range(NDEV):
        fr, tot = torch.cuda.mem_get_info(d)
        out[f"cuda:{d}"] = dict(alloc_gb=round(torch.cuda.memory_allocated(d) / 2**30, 2),
                                max_alloc_gb=round(torch.cuda.max_memory_allocated(d) / 2**30, 2),
                                reserved_gb=round(torch.cuda.memory_reserved(d) / 2**30, 2),
                                free_gb=round(fr / 2**30, 2), total_gb=round(tot / 2**30, 2))
    return out


RES["mem_after_load"] = mem()
say("loaded", RES["load_min"], "min; layers", RES["lm_layers_by_device"], "; mem", RES["mem_after_load"])
dump()
DEV = torch.device(RES["embed_device"])
tk = tok_of(proc)
ids = {w: tk.encode(w, add_special_tokens=False) for w in ("Yes", "No")}
assert len(ids["Yes"]) == 1 and len(ids["No"]) == 1, ids
YES, NO = ids["Yes"][0], ids["No"][0]
RES["token_ids"] = ids


def jtype(j):
    return f"P_{j['view']}" if j["cond"] == "P" else j["cond"]


FCACHE = {}


def frames(j):
    if j["kind"] != "video":
        return None
    k = (j["ped"], j["view"])
    if k not in FCACHE:
        FCACHE[k] = frames_for(j)
    return FCACHE[k]


PEAK = defaultdict(lambda: defaultdict(float))


def run_one(j):
    fr = frames(j)
    for d in range(NDEV):
        torch.cuda.reset_peak_memory_stats(d)
    torch.cuda.synchronize()
    t0 = time.time()
    res, _ = score(model, proc, fr, j["text"], DEV, YES, NO)
    torch.cuda.synchronize()
    res["wall"] = time.time() - t0
    res["nan_first"] = bool(res["nan"]) or not math.isfinite(res["s"])
    res["retry"] = False
    if res["nan_first"] and j["kind"] == "video":                # same retry as the 3B scorer: vision tower in fp32
        try:
            model.visual.float()
            res2, _ = score(model, proc, fr, j["text"], DEV, YES, NO)
        finally:
            model.visual.half()
        res2["wall"], res2["nan_first"], res2["retry"] = res["wall"], True, True
        res = res2
    res["bad_final"] = bool(res["nan"]) or not math.isfinite(res["s"])
    t = jtype(j)
    for d in range(NDEV):
        PEAK[t][f"cuda:{d}"] = max(PEAK[t][f"cuda:{d}"], torch.cuda.max_memory_allocated(d) / 2**30)
    rec = {k: v for k, v in j.items() if k != "text"}
    rec.update(res, type=t)
    return rec


def r4_jobs(prec):
    """R4(a): perceived = mean s over YN/NY on the frozen view, > 0 (control: signal first, then crosswalk)."""
    S = defaultdict(list)
    for r in prec:
        S[(r["ped"], r["cue"])].append(r["s"])
    out = []
    for pid in sorted({r["ped"] for r in prec}):
        m = {c: sum(S[(pid, c)]) / len(S[(pid, c)]) for c in ("walking", "looking", "intersection", "signal", "crosswalk")}
        cc = dict(walking=int(m["walking"] > 0), looking=int(m["looking"] > 0), intersection=int(m["intersection"] > 0),
                  control=2 if m["signal"] > 0 else (1 if m["crosswalk"] > 0 else 0))
        code = f"{cc['walking']}{cc['looking']}{cc['intersection']}{cc['control']}"
        for sp in (1, 0):
            for o in ("YN", "NY"):
                out.append(dict(key=f"{pid}|R4|perceived|sp{sp}|{o}", ped=pid, cond="R4", variant="perceived",
                                speed=bool(sp), order=o, kind="text", view=None, cues=cc,
                                text=R4T[f"{pid}|{code}|sp{sp}|{o}"]))
    return out


def run_pass(name, r4=None):
    t0 = time.time()
    P = [run_one(j) for j in JOBS if j["cond"] == "P"]
    r4 = r4 or r4_jobs(P)
    rest = [run_one(j) for j in JOBS if j["cond"] != "P"] + [run_one(j) for j in r4]
    recs = P + rest
    with open(os.path.join(OUT, f"scores_{SESSION}_{name}.jsonl"), "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    say(f"pass {name}: {len(recs)} jobs in {(time.time() - t0) / 60:.1f} min; "
        f"bad {sum(r['bad_final'] for r in recs)}; nan-first {sum(r['nan_first'] for r in recs)}")
    return recs, r4


# ---------------------------------------------------------------- warm-up (D24), pass 1, top-5, pass 2
for j in [x for x in JOBS if x["kind"] == "video"][:1] + [x for x in JOBS if x["kind"] == "text"][:1]:
    score(model, proc, frames(j), j["text"], DEV, YES, NO)
t_all = time.time()
p1, R4J = run_pass("pass1")
RES["mem_after_pass1"] = mem()
dump()

top5 = []
for pid in TOP5_TRACKS:
    for key in (f"{pid}|P|walking|person|YN", f"{pid}|R0|C1|full|YN"):
        j = next(x for x in JOBS if x["key"] == key)
        chat, inp = build_inputs(proc, frames(j), j["text"], DEV)
        with torch.inference_mode():
            lp = forward_logits(model, inp).float().log_softmax(-1)
        v, i = lp.topk(5)
        top5.append(dict(key=key, top5=[(tk.decode([int(a)]), round(float(b.exp()), 4)) for a, b in zip(i, v)],
                         yes_no_in_top5=all(t in [int(a) for a in i] for t in (YES, NO))))
RES["top5"] = top5
say("top5", json.dumps(top5, indent=1))

p2, _ = run_pass("pass2", r4=R4J)
RES["total_scoring_min"] = round((time.time() - t_all) / 60, 2)

# ---------------------------------------------------------------- summaries
d1 = {r["key"]: r for r in p1}
d2 = {r["key"]: r for r in p2}
byt = defaultdict(list)
for r in p1 + p2:
    byt[r["type"]].append(r)
RES["by_type"] = {t: dict(n=len(v), secs_mean=round(sum(x["wall"] for x in v) / len(v), 3),
                          secs_max=round(max(x["wall"] for x in v), 3),
                          n_tok_mean=round(sum(x["n_tok"] for x in v) / len(v), 1),
                          nan_first=sum(x["nan_first"] for x in v), bad_after_retry=sum(x["bad_final"] for x in v),
                          peak_alloc_gb={d: round(g, 2) for d, g in PEAK[t].items()})
                  for t, v in sorted(byt.items())}
diffs = {k: abs(d1[k]["s"] - d2[k]["s"]) for k in d1 if k in d2 and math.isfinite(d1[k]["s"]) and math.isfinite(d2[k]["s"])}
RES["within_session_max_abs_ds"] = max(diffs.values())
RES["within_session_by_type"] = {t: max(diffs[r["key"]] for r in v if r["key"] in diffs)
                                 for t, v in defaultdict(list, {t: [r for r in p1 if r["type"] == t]
                                                                for t in {r["type"] for r in p1}}).items()}
RES["mass_median"] = sorted(r["mass"] for r in p1)[len(p1) // 2]
RES["mass_min"] = min(r["mass"] for r in p1)
RES["top_tokens"] = dict(Counter(r["top_tok"] for r in p1))
RES["logits_dtype"] = dict(Counter(r["logits_dtype"] for r in p1))
RES["mem_end"] = mem()
dump()
say(json.dumps(RES, indent=1, default=str)[:6000])
say("DONE")
