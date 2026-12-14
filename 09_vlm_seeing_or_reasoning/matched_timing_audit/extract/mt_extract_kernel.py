# ==== mt_extract_kernel.py : hidden-state extraction for the matched window-timing audit (Qwen2.5-VL-7B, InternVL3-2B/8B) ====
# Cells before this one (written by matched_timing_audit/extract/build_extract.py):
#   config constants: RUN_TAG, MODEL_ID, MODEL_REV, FAMILY, WIDTH, IVL_SIZE, LAYERS, SMOKE, MAX_SCORING_H, N_DET_TRACKS,
#   N_GPU_MODEL, GPU0_LAYERS, MT_SPLITS (split -> samples file/sha256/data+crops kernel slugs), JOBS_B64
#   pilot src/pidvlm.py; seeing_or_reasoning/src/sor_score.py from tok_of() to worker() verbatim.
# Same inputs as the Qwen-3B probe cache used for the audit: walking pass on the 'person' view and signal pass on the 'scene' view,
# prompt perception_prompt(cue, "YN") unchanged. Hooks only read. One forward pass per job, scored by the unchanged score().
# Qwen: probe hooks verbatim (+CB-04 device move). InternVL: per-frame states -> mean over the 256 tokens of each frame -> mean over
# frame pairs (2g, 2g+1) -> 8-step grid (= Qwen's native temporal group). Stored fp16 in features/<split>/feat_NNNN.npz.
import base64, glob, gzip, hashlib, json, os, subprocess, sys, time
from collections import Counter

OUT = "/kaggle/working"
FEAT = os.path.join(OUT, "features")
os.makedirs(FEAT, exist_ok=True)
os.environ["HF_HOME"] = "/tmp/hf"
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")   # D24
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
T0 = time.time()


def say(*a):
    print(*a, flush=True)
    with open(os.path.join(OUT, "run_log.txt"), "a") as f:
        print(*a, file=f)


import numpy as np  # noqa: E402
import torch  # noqa: E402

JOBS = [json.loads(l) for l in gzip.decompress(base64.b64decode(JOBS_B64)).decode().splitlines()]
assert len({(j["split"], j["key"]) for j in JOBS}) == len(JOBS)
say(f"{RUN_TAG}: {len(JOBS)} jobs; splits {dict(Counter(j['split'] for j in JOBS))}; views {dict(Counter(j['view'] for j in JOBS))}")


def find_in(name, slug):
    hits = sorted([h for h in glob.glob(f"/kaggle/input/**/{name}", recursive=True) if f"/{slug}/" in h.replace(chr(92), "/")], key=len)
    return hits[0] if hits else None


# ---- data gate per split: samples sha256, every job track present, crops extracted
ROWS_BY, CROPS_BY = {}, {}
for sp, c in MT_SPLITS.items():
    s1 = find_in(c["samples_file"], c["data"])
    if s1 is None:
        raise SystemExit(f"{c['samples_file']} not found under {c['data']}")
    sha = hashlib.sha256(open(s1, "rb").read()).hexdigest()
    if sha != c["sha256"]:
        raise SystemExit(f"DATA GATE {sp}: sha256 {sha} != {c['sha256']}")
    ROWS_BY[sp] = {json.loads(l)["ped"]: json.loads(l) for l in open(s1)}
    miss = sorted({j["ped"] for j in JOBS if j["split"] == sp} - set(ROWS_BY[sp]))
    if miss:
        raise SystemExit(f"DATA GATE {sp}: {len(miss)} tracks missing: {miss[:5]}")
    ct = find_in("crops.tar", c["crops"])
    if ct is None:
        raise SystemExit(f"crops.tar not found under {c['crops']}")
    root = f"/tmp/crops_{sp}"
    if not os.path.isdir(os.path.join(root, "crops")):
        os.makedirs(root, exist_ok=True)
        subprocess.run(["tar", "-xf", ct, "-C", root], check=True)
    CROPS_BY[sp] = os.path.join(root, "crops")
    say(f"data gate {sp}: samples sha256 {sha[:12]}..., {len(ROWS_BY[sp])} rows, crops {CROPS_BY[sp]}")
ROWS, CROPS, FR = None, None, None
MODEL_HOLDER = {}
LAST = {}

from huggingface_hub import snapshot_download  # noqa: E402
snapshot_download(MODEL_ID, revision=MODEL_REV)
import transformers  # noqa: E402
say("torch", torch.__version__, "transformers", transformers.__version__,
    subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout)
set_determinism(True)

if FAMILY == "qwen":
    # ---- load path = the 7B scorer (S7-04/S7-05) = cbh7b_kernel: fp16, sdpa, device_map auto, fp32 final norm + lm_head (D14)
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration  # noqa: E402
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        MODEL_ID, revision=MODEL_REV, torch_dtype=torch.float16, attn_implementation="sdpa", device_map="auto").eval()
    dm = {k: str(v) for k, v in model.hf_device_map.items()}
    if any(v in ("cpu", "disk") for v in dm.values()):
        raise SystemExit(f"device_map put modules on CPU/disk: {dm}")
    proc = AutoProcessor.from_pretrained(MODEL_ID, revision=MODEL_REV)
    lm, head = model.model, model.lm_head
    layers_mod = lm.layers
else:
    # ---- load path = ivl_kernel (IV-02): one copy over 1 or 2 GPUs with an explicit device map
    from transformers import AutoConfig, AutoModel, AutoTokenizer  # noqa: E402
    if N_GPU_MODEL == 1:
        DMAP = {"": 0}
    else:
        from accelerate import init_empty_weights
        cfgm = AutoConfig.from_pretrained(MODEL_ID, revision=MODEL_REV, trust_remote_code=True)
        with init_empty_weights():
            meta = AutoModel.from_config(cfgm, trust_remote_code=True, torch_dtype=torch.float16)
        nLm = len(meta.language_model.model.layers)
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
        for i in range(nLm):
            DMAP[f"language_model.model.layers.{i}"] = 0 if i < GPU0_LAYERS else 1
        del meta
    model = AutoModel.from_pretrained(MODEL_ID, revision=MODEL_REV, torch_dtype=torch.float16, low_cpu_mem_usage=True,
                                      use_flash_attn=False, trust_remote_code=True, device_map=DMAP).eval()
    dm = DMAP
    proc = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REV, trust_remote_code=True, use_fast=False)
    model.img_context_token_id = proc.convert_tokens_to_ids("<IMG_CONTEXT>")
    model.language_model.config._attn_implementation = "sdpa"
    lm, head = model.language_model.model, model.language_model.lm_head
    layers_mod = lm.layers
lm.norm.float()                                                     # D14
lm.norm.register_forward_pre_hook(lambda m, args: (args[0].float(), *args[1:]))
head.weight = torch.nn.Parameter(head.weight.detach().clone().float(), requires_grad=False)
if head.bias is not None:
    head.bias = torch.nn.Parameter(head.bias.detach().clone().float(), requires_grad=False)
emb = model.get_input_embeddings()
assert emb.weight.dtype == torch.float16 and head.weight.data_ptr() != emb.weight.data_ptr()
MODEL_HOLDER["model"] = model
DEV = torch.device(str(emb.weight.device))
nL = len(layers_mod)
assert max(LAYERS) <= nL, (LAYERS, nL)
d_model = model.config.hidden_size if FAMILY == "qwen" else model.language_model.config.hidden_size
say("loaded; LM layers", nL, "hooked", LAYERS, "d", d_model, "| params by device", dict(Counter(str(p.device) for p in model.parameters())))
tk = tok_of(proc)
ids = {w: tk.encode(w, add_special_tokens=False) for w in ("Yes", "No")}
assert len(ids["Yes"]) == 1 and len(ids["No"]) == 1, ids
YES, NO = ids["Yes"][0], ids["No"][0]

if FAMILY == "internvl":                                   # remember the ids of the pass being scored (for the hook positions)
    _bi = build_inputs

    def build_inputs(proc, frames_bgr, text, dev):         # noqa: F811
        chat, inp = _bi(proc, frames_bgr, text, dev)
        LAST["ids"] = inp["input_ids"][0]
        return chat, inp

# @@HOOKS@@
grab = Grab(model)


def save_shard(sp, n, buf):
    if not buf:
        return
    d = os.path.join(FEAT, sp); os.makedirs(d, exist_ok=True)
    arr = dict(keys=np.array([b[0] for b in buf]), Q=np.stack([b[1]["Q"] for b in buf]),
               vis_keys=np.array([b[0] for b in buf]), ENC=np.stack([b[1]["ENC"] for b in buf]),
               VIS=np.stack([b[1]["VIS"] for b in buf]))
    np.savez(os.path.join(d, f"feat_{n:04d}.npz"), **arr)


order = {"val": 0, "test": 1, "pm": 2, "train": 3}
mine = sorted(JOBS, key=lambda j: (order[j["split"]], j["ped"], j["view"], j["key"]))
for j in mine[:2]:                                                  # D24 warm-up, discarded
    ROWS, CROPS = ROWS_BY[j["split"]], CROPS_BY[j["split"]]
    score(model, proc, frames_for(j), j["text"], DEV, YES, NO)
recs, buf, nsh, first, oom, stop = [], [], Counter(), {}, [], False
fh = open(os.path.join(OUT, "passes.jsonl"), "w")
cur_sp, groups = None, []
for sp in sorted({j["split"] for j in mine}, key=order.get):
    peds = sorted({j["ped"] for j in mine if j["split"] == sp})
    ROWS, CROPS = ROWS_BY[sp], CROPS_BY[sp]
    t_sp = time.time()
    for pi, ped in enumerate(peds):
        if (time.time() - T0) / 3600 > MAX_SCORING_H:
            say(f"time guard at {sp} track {pi}/{len(peds)}")
            stop = True
            break
        cache = {}
        for j in [x for x in mine if x["split"] == sp and x["ped"] == ped]:
            if j["view"] not in cache:
                cache[j["view"]] = frames_for(j)
            fr = cache[j["view"]]
            out = run_pass_safe(model, proc, grab, j, fr, DEV, YES, NO)
            if out is None:
                oom.append((sp, j["key"]))
                continue
            res, chat, cur = out
            f = feats_of(cur, True)
            rec = {k: v for k, v in j.items() if k != "text"}
            rec.update(res, T=cur["T"], per=cur["per"], thw=cur["thw"], vis_start=cur["vis_start"],
                       feat_nonfinite=nonfinite(f), feat_bytes=int(sum(v.nbytes for v in f.values())))
            if SMOKE or j.get("check"):                             # same pass, no hooks, same process
                try:
                    res0, _ = score(model, proc, fr, j["text"], DEV, YES, NO)
                    rec["s_unhooked"] = res0["s"]; rec["d_hook"] = abs(res["s"] - res0["s"])
                except torch.OutOfMemoryError:
                    torch.cuda.empty_cache(); rec["d_hook_oom"] = True
            if not recs:
                json.dump(dict(chat=chat, n_tok=res["n_tok"], thw=cur["thw"], vis_start=cur["vis_start"]),
                          open(os.path.join(OUT, "prompt_example.json"), "w"), indent=1)
            recs.append(rec); fh.write(json.dumps(rec) + "\n"); fh.flush()
            buf.append((j["key"], f, sp))
            if len(first) < 2 * N_DET_TRACKS:
                first[(sp, j["key"])] = (f, j)
        if len([b for b in buf if b[2] == sp]) >= 200:
            save_shard(sp, nsh[sp], [(b[0], b[1]) for b in buf if b[2] == sp]); nsh[sp] += 1
            buf = [b for b in buf if b[2] != sp]
        if pi % 25 == 0 and recs:
            say(f"[{sp}] track {pi + 1}/{len(peds)} {(time.time() - T0) / 60:.1f} min s={recs[-1]['s']:.3f} {recs[-1]['secs']:.2f}s/pass")
    for s2 in {b[2] for b in buf}:
        if s2 == sp:
            save_shard(sp, nsh[sp], [(b[0], b[1]) for b in buf if b[2] == sp]); nsh[sp] += 1
    buf = [b for b in buf if b[2] != sp]
    say(f"[{sp}] done {(time.time() - t_sp) / 60:.1f} min")
    if stop:
        break
fh.close()

det = []                                                            # determinism: re-run the first passes, same process
if not stop:
    for (sp, key), (f1, j) in list(first.items()):
        ROWS, CROPS = ROWS_BY[sp], CROPS_BY[sp]
        o = run_pass_safe(model, proc, grab, j, frames_for(j), DEV, YES, NO)
        if o is None:
            continue
        res, _, cur = o
        f2 = feats_of(cur, True)
        det.append(dict(key=key, split=sp, ds=abs(next(r["s"] for r in recs if r["key"] == key and r["split"] == sp) - res["s"]),
                        **{f"max_abs_{n}": float(np.abs(f1[n].astype(np.float32) - f2[n].astype(np.float32)).max()) for n in f2}))
json.dump(det, open(os.path.join(OUT, "determinism.json"), "w"), indent=1)
done = {(r["split"], r["key"]) for r in recs}
miss = sorted(f"{j['split']}:{j['key']}" for j in JOBS if (j["split"], j["key"]) not in done)
json.dump(miss, open(os.path.join(OUT, "missing_keys.json"), "w"))

import pandas as pd  # noqa: E402
df = pd.DataFrame(recs)
df.to_parquet(os.path.join(OUT, f"passes_{RUN_TAG}.parquet"))
fb = sum(os.path.getsize(p) for p in glob.glob(os.path.join(FEAT, "**", "*.npz"), recursive=True))
mem = {f"cuda:{d}": round(torch.cuda.max_memory_allocated(d) / 2**30, 2) for d in range(torch.cuda.device_count())}
summ = dict(run=RUN_TAG, model=MODEL_ID, revision=MODEL_REV, family=FAMILY, layers=LAYERS, n_layers_model=nL, d=d_model,
            n_passes=len(df), expected=len(JOBS), n_missing=len(miss), n_oom=len(oom),
            n_nan_logits=int(df.nan.sum()), n_retry=int(df.retry_fp32_vision.sum()), n_feat_nonfinite=int(df.feat_nonfinite.sum()),
            by_split={sp: int((df.split == sp).sum()) for sp in MT_SPLITS},
            secs_by_view=df.groupby("view").secs.mean().round(3).to_dict(),
            n_tok_by_view=df.groupby("view").n_tok.mean().round(1).to_dict(),
            T=sorted(int(t) for t in df["T"].unique()), feat_mb_total=round(fb / 1e6, 2),
            n_hook_checked=int(df.d_hook.notna().sum()) if "d_hook" in df else 0,
            max_d_hook=float(df.d_hook.max()) if "d_hook" in df else None,
            determinism=dict(n=len(det), max_ds=max([d["ds"] for d in det], default=None),
                             **{n: max([d.get(f"max_abs_{n}", 0) for d in det], default=None) for n in ("Q", "ENC", "VIS")}),
            peak_alloc_gb=mem, kernel_hours=(time.time() - T0) / 3600)
json.dump(summ, open(os.path.join(OUT, "summary.json"), "w"), indent=1, default=str)
say(json.dumps(summ, indent=1, default=str))
say("DONE")
