# ==== score_main.py : Kaggle GPU kernel (T4 x2). Zero-shot logit scoring, pilot.md §2-§4 ====
# Header constants MODE / WIDTH / FAMILY / MODEL_ID / MODEL_REV / IVL_SIZE / DETERMINISM_N are injected by build_kernels.py.
import glob, json, os, subprocess, sys, time
import multiprocessing as mp
from collections import Counter, defaultdict

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==4.51.3", "accelerate==1.6.0"],
               check=True)
import torch  # noqa: E402  (CUDA is not initialised in the parent: workers are forked)

OUT = "/kaggle/working"


def say(*a):
    print(*a, flush=True)
    with open(os.path.join(OUT, "run_log.txt"), "a") as f:     # workers are forked: their prints may not
        print(*a, file=f)                                       # reach a notebook cell, the file always works


RUN_TAG = f"{MODE}-{FAMILY}-w{WIDTH}"
TIME_BUDGET_MIN = globals().get("TIME_BUDGET_MIN")   # optional: stop starting new tracks after this many minutes
DEADLINE = None


_found = sorted(glob.glob("/kaggle/input/**/samples_val_S1.jsonl", recursive=True), key=len)
if not _found or not os.path.exists(os.path.join(os.path.dirname(_found[0]), "frames.tar")):
    raise SystemExit("Input data not found. In the notebook sidebar: Add Input -> Notebooks/Your Work -> "
                     "'pid-vlm-pilot-data' (it must contain samples_val_S1.jsonl and frames.tar).")
src = _found[0]
DATA = os.path.dirname(src)
FR = "/tmp/frames_root"
if not os.path.isdir(os.path.join(FR, "frames")):
    os.makedirs(FR, exist_ok=True)
    subprocess.run(["tar", "-xf", os.path.join(DATA, "frames.tar"), "-C", FR], check=True)
FR = os.path.join(FR, "frames")
s1 = [json.loads(l) for l in open(os.path.join(DATA, "samples_val_S1.jsonl"))]
s2 = [json.loads(l) for l in open(os.path.join(DATA, "samples_val_S2.jsonl"))]
smoke = set(json.load(open(os.path.join(DATA, "smoke_peds.json"))))
ROWS = {"S1": {r["ped"]: r for r in s1}, "S2": {r["ped"]: r for r in s2}}

if MODE == "smoke":
    jobs, notes = make_jobs(s1, s2, WIDTH, peds=smoke)
else:
    jobs, notes = make_jobs(s1, s2, WIDTH)
say(f"MODE={MODE} WIDTH={WIDTH} jobs={len(jobs)} notes={dict(notes)} by cond={dict(Counter(j['cond'] for j in jobs))}")

# shard by track (all renderings of one track stay in one worker)
NGPU = len(subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout.strip().splitlines())
peds = sorted({(j["sample"], j["ped"]) for j in jobs})
owner = {p: k % max(NGPU, 1) for k, p in enumerate(peds)}


def key(j):
    return f"{j['sample']}|{j['ped']}|{j['cond']}|{j['area_idx']}|{j['order']}"


def load_model(dev):
    if FAMILY == "qwen":
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            MODEL_ID, revision=MODEL_REV, torch_dtype=torch.float16, attn_implementation="sdpa").to(dev).eval()
        proc = AutoProcessor.from_pretrained(MODEL_ID, revision=MODEL_REV)
        return model, proc
    # InternVL3 (remote code, pinned revision). Official video protocol: each frame resized to 448x448,
    # one tile per frame (max_num=1), prompt "Frame{i}: <image>\n" x 16 + question.
    from transformers import AutoModel, AutoTokenizer
    model = AutoModel.from_pretrained(MODEL_ID, revision=MODEL_REV, torch_dtype=torch.float16, low_cpu_mem_usage=True,
                                      use_flash_attn=False, trust_remote_code=True).to(dev).eval()
    tok = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REV, trust_remote_code=True, use_fast=False)
    model.img_context_token_id = tok.convert_tokens_to_ids("<IMG_CONTEXT>")
    # fp16 + eager attention gives NaN from LM layer 0 (Q.K overflow; Qwen2.5 LLM). SDPA scales q,k before the
    # product and is finite (checked locally on 2 smoke tracks); same attention as the Qwen2.5-VL scorer.
    model.language_model.config._attn_implementation = "sdpa"
    return model, tok


def tokenizer_of(proc):
    return proc.tokenizer if FAMILY == "qwen" else proc


def vision_modules(model):
    return [model.visual] if FAMILY == "qwen" else [model.vision_model, model.mlp1]


def token_ids(proc):
    tok = tokenizer_of(proc)
    ids = {w: tok.encode(w, add_special_tokens=False) for w in ("Yes", "No", " Yes", " No")}
    return ids


def build_inputs(proc, frames_bgr, text, dev):
    import numpy as np
    if FAMILY == "qwen":
        vid = np.stack([f[:, :, ::-1] for f in frames_bgr])          # BGR -> RGB, (16,H,W,3) uint8
        msgs = [{"role": "system", "content": [{"type": "text", "text": SYSTEM}]},
                {"role": "user", "content": [{"type": "video"}, {"type": "text", "text": text}]}]
        chat = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = proc(text=[chat], videos=[vid], fps=30.0, return_tensors="pt")
        return chat, inp.to(dev)
    import copy
    import torchvision.transforms as T
    from PIL import Image
    from torchvision.transforms.functional import InterpolationMode
    tf = T.Compose([T.Resize((IVL_SIZE, IVL_SIZE), interpolation=InterpolationMode.BICUBIC), T.ToTensor(),
                    T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))])
    pv = torch.stack([tf(Image.fromarray(np.ascontiguousarray(f[:, :, ::-1]))) for f in frames_bgr])
    question = "".join(f"Frame{i + 1}: <image>\n" for i in range(len(frames_bgr))) + text
    tpl = copy.deepcopy(MODEL_HOLDER["model"].conv_template)
    tpl.system_message = SYSTEM
    tpl.append_message(tpl.roles[0], question)
    tpl.append_message(tpl.roles[1], None)
    chat = tpl.get_prompt()
    query = chat
    for _ in range(len(frames_bgr)):
        query = query.replace("<image>", "<img>" + "<IMG_CONTEXT>" * MODEL_HOLDER["model"].num_image_token + "</img>", 1)
    enc = proc(query, return_tensors="pt")
    return chat, {"input_ids": enc["input_ids"].to(dev), "attention_mask": enc["attention_mask"].to(dev),
                  "pixel_values": pv.to(dev)}


def forward_logits(model, inp):
    if FAMILY == "qwen":
        return model(**inp).logits[0, -1]
    vdt = next(model.vision_model.parameters()).dtype
    vit = model.extract_feature(inp["pixel_values"].to(vdt))
    ids = inp["input_ids"]
    emb = model.language_model.get_input_embeddings()(ids)
    B, N, C = emb.shape
    emb = emb.reshape(B * N, C)
    sel = ids.reshape(-1) == model.img_context_token_id
    assert int(sel.sum()) == vit.shape[0] * vit.shape[1], (int(sel.sum()), tuple(vit.shape))
    emb[sel] = vit.reshape(-1, C).to(emb.dtype)
    return model.language_model(inputs_embeds=emb.reshape(B, N, C), attention_mask=inp["attention_mask"]).logits[0, -1]


def score(model, proc, frames_bgr, text, dev, yes_id, no_id):
    chat, inp = build_inputs(proc, frames_bgr, text, dev)
    torch.cuda.synchronize(dev)
    t0 = time.time()
    with torch.inference_mode():
        logits = forward_logits(model, inp).float()
    torch.cuda.synchronize(dev)
    dt = time.time() - t0
    lp = logits.log_softmax(-1)
    top = int(lp.argmax())
    return dict(s=float(lp[yes_id] - lp[no_id]), lp_yes=float(lp[yes_id]), lp_no=float(lp[no_id]),
                mass=float(lp[yes_id].exp() + lp[no_id].exp()), top_id=top,
                top_tok=tokenizer_of(proc).decode([top]), nan=bool(torch.isnan(logits).any()),
                secs=dt, n_tok=int(inp["input_ids"].shape[1])), chat, inp


MODEL_HOLDER = {}


def worker(k):
    dev = torch.device(f"cuda:{k}")
    model, proc = load_model(dev)
    MODEL_HOLDER["model"] = model
    ids = token_ids(proc)
    assert len(ids["Yes"]) == 1 and len(ids["No"]) == 1, ids   # else the sequence scorer is needed
    yes_id, no_id = ids["Yes"][0], ids["No"][0]
    path = os.path.join(OUT, f"scores_shard{k}.jsonl")
    done = set()
    if os.path.exists(path):
        done = {json.loads(l)["key"] for l in open(path)}
    mine = [j for j in jobs if owner[(j["sample"], j["ped"])] == k and key(j) not in done]
    say(f"[gpu{k}] {len(mine)} jobs to run, {len(done)} already done")
    cache = {}
    fh = open(path, "a")
    t_start = time.time()
    last_ped = None
    for n, j in enumerate(mine):
        if DEADLINE and time.time() > DEADLINE and j["ped"] != last_ped:
            say(f"[gpu{k}] time budget reached: stopping before track {j['ped']} ({n}/{len(mine)} passes done)")
            break
        last_ped = j["ped"]
        row = ROWS[j["sample"]][j["ped"]]
        rk = (j["sample"], j["ped"], j["kind"], j["area_idx"])
        if rk not in cache:
            cache.clear()
            base = load_frames(FR, row, WIDTH)
            cache[rk] = render(base, row, j["kind"], WIDTH, offset=j["offset"])
        text = user_text(j["speed"], j["order"], row["v0"], row["v1"])
        res, chat, inp = score(model, proc, cache[rk], text, dev, yes_id, no_id)
        res["retry_fp32_vision"] = False
        if res["nan"]:
            # fp16 overflow (smoke run: 2/800 passes). Rescore once with the vision tower in fp32;
            # fp16 -> fp32 -> fp16 is lossless, so later passes are unaffected.
            try:
                for m in vision_modules(model):
                    m.float()
                res, chat, inp = score(model, proc, cache[rk], text, dev, yes_id, no_id)
                res["retry_fp32_vision"] = True
            except Exception as e:
                say(f"[gpu{k}] fp32-vision retry failed for {key(j)}: {e!r}")
                res["retry_fp32_vision"] = "error"
            finally:
                for m in vision_modules(model):
                    m.half()
            say(f"[gpu{k}] NaN at {key(j)} -> retry s={res['s']} nan={res['nan']}")
        if n == 0 and k == 0:
            say("=== example prompt ===\n" + chat)
            shapes = {kk: list(v.shape) for kk, v in inp.items() if hasattr(v, "shape")}
            grid = inp["video_grid_thw"].tolist() if "video_grid_thw" in inp else None
            say("input shapes", shapes, "video_grid_thw", grid, "second_per_grid_ts", inp.get("second_per_grid_ts"))
            json.dump(dict(chat=chat, video_grid_thw=grid, input_shapes=shapes, token_ids=ids,
                           n_tok=res["n_tok"]), open(os.path.join(OUT, "prompt_example.json"), "w"), indent=1)
        rec = dict(key=key(j), sample=j["sample"], ped=j["ped"], cond=j["cond"], kind=j["kind"],
                   speed=j["speed"], area_idx=j["area_idx"], order=j["order"], label=row["label"], **res)
        fh.write(json.dumps(rec) + "\n")
        fh.flush()
        if n % 100 == 0:
            el = time.time() - t_start
            say(f"[gpu{k}] {n}/{len(mine)} {el/60:.1f} min, last s={res['s']:.3f} mass={res['mass']:.3f} "
                f"top={res['top_tok']!r} {res['secs']:.2f}s/pass")
    fh.close()
    # determinism check (pilot.md §4): rescore the first DETERMINISM_N C1 jobs of this shard
    if k == 0:
        recs = [json.loads(l) for l in open(path)]
        c1 = [r for r in recs if r["cond"] == "C1"][:DETERMINISM_N]
        out = []
        for r in c1:
            row = ROWS[r["sample"]][r["ped"]]
            fr = render(load_frames(FR, row, WIDTH), row, "full", WIDTH)
            res, _, _ = score(model, proc, fr, user_text(True, r["order"], row["v0"], row["v1"]), dev, yes_id, no_id)
            out.append(dict(key=r["key"], s1=r["s"], s2=res["s"], abs_diff=abs(r["s"] - res["s"])))
        json.dump(out, open(os.path.join(OUT, "determinism.json"), "w"), indent=1)
        say("determinism max |ds| =", max(o["abs_diff"] for o in out))


if __name__ == "__main__":
    say("torch", torch.__version__, "GPUs:", subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout)
    assert NGPU >= 1, "no GPU"
    from huggingface_hub import snapshot_download
    snapshot_download(MODEL_ID, revision=MODEL_REV)            # once, before the workers fork
    import transformers
    say("transformers", transformers.__version__)
    if TIME_BUDGET_MIN:
        DEADLINE = time.time() + 60 * TIME_BUDGET_MIN                 # inherited by the forked workers
        say(f"time budget: {TIME_BUDGET_MIN} min of scoring")
    ctx = mp.get_context("fork")
    procs = [ctx.Process(target=worker, args=(k,)) for k in range(NGPU)]
    for p in procs:
        p.start()
    while any(p.is_alive() for p in procs):                    # progress, visible in a notebook cell
        time.sleep(60)
        nd = sum(sum(1 for _ in open(os.path.join(OUT, f"scores_shard{k}.jsonl")))
                 for k in range(NGPU) if os.path.exists(os.path.join(OUT, f"scores_shard{k}.jsonl")))
        say(f"progress {nd}/{len(jobs)} passes  ({time.strftime('%H:%M:%S')})")
    for p in procs:
        p.join()
    codes = [p.exitcode for p in procs]
    say("worker exit codes", codes)
    recs = []
    for k in range(NGPU):
        pth = os.path.join(OUT, f"scores_shard{k}.jsonl")
        if os.path.exists(pth):
            recs += [json.loads(l) for l in open(pth)]
    import pandas as pd
    df = pd.DataFrame(recs)
    df.to_parquet(os.path.join(OUT, f"scores_{MODE}.parquet"))
    # ---------------- G0 summary (pipeline checks; the AUC analysis is done offline)
    import numpy as np
    s = df.groupby(["sample", "ped", "cond", "area_idx", "order"])["s"].first().unstack("order")
    summ = dict(mode=MODE, width=WIDTH, model=MODEL_ID, revision=MODEL_REV, n_passes=len(df),
                expected_passes=len(jobs), worker_exit_codes=codes,
                secs_per_pass_mean=float(df["secs"].mean()), secs_per_pass_p95=float(df["secs"].quantile(.95)),
                n_tok_mean=float(df["n_tok"].mean()), any_nan=bool(df["nan"].any()), n_nan=int(df["nan"].sum()), n_fp32_vision_retry=int((df["retry_fp32_vision"] == True).sum()) if "retry_fp32_vision" in df else 0,
                yes_no_mass_median=float(df["mass"].median()), yes_no_mass_min=float(df["mass"].min()),
                top_tokens=dict(Counter(df["top_tok"]).most_common(8)))
    c1 = df[df.cond == "C1"].groupby("ped")["s"].mean()
    summ["C1_sd_s_final"] = float(c1.std())
    summ["C1_yes_rate"] = float((c1 > 0).mean())
    summ["order_effect_mean_abs"] = float((s["YN"] - s["NY"]).abs().mean())
    if os.path.exists(os.path.join(OUT, "determinism.json")):
        summ["determinism_max_abs_ds"] = max(o["abs_diff"] for o in json.load(open(os.path.join(OUT, "determinism.json"))))
    json.dump(summ, open(os.path.join(OUT, f"g0_summary_{MODE}.json"), "w"), indent=1)
    say(json.dumps(summ, indent=1))
    cfg = dict(family=FAMILY, model_id=MODEL_ID, model_revision=MODEL_REV, dtype="float16",
               attn="sdpa" if FAMILY == "qwen" else "LM sdpa, ViT eager (use_flash_attn=False)",
               model_input=("qwen video, fps=30" if FAMILY == "qwen" else f"{IVL_SIZE}x{IVL_SIZE} per frame, 1 tile"),
               canvas=[WIDTH, canvas_hw(WIDTH)[0]], fps=30.0, n_frames=OBS, seeds=dict(samples=SEED, areamask=SEED),
               areamask_k=3, mask_expand=1.10, ring_px=round(10 * WIDTH / 672), system=SYSTEM,
               speed_sentence=SPEED_TMPL, question=QUESTION, transformers="4.51.3")
    import yaml
    yaml.safe_dump(cfg, open(os.path.join(OUT, "config.yaml"), "w"), sort_keys=False)
    import zipfile
    zp = os.path.join(OUT, f"pid_vlm_results_{RUN_TAG}.zip")
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(os.listdir(OUT)):
            if f.endswith((".json", ".jsonl", ".parquet", ".yaml", ".txt")):
                z.write(os.path.join(OUT, f), arcname=f"{RUN_TAG}/{f}")
    say("DONE. Results zip:", zp, f"({os.path.getsize(zp) / 1e6:.1f} MB)")
