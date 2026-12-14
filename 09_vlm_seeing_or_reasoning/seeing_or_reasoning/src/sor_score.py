# ==== sor_score.py : Kaggle GPU kernel (T4 x2) for the "Seeing or Reasoning?" study ====
# Header constants injected by build_sor_notebook.py: RUN_TAG, JOBS_FILE, FAMILY, MODEL_ID, MODEL_REV, IVL_SIZE,
# WIDTH, DETERMINISM_N. pidvlm.py (pilot) is inlined before this file (load_frames, render, SYSTEM, canvas_hw).
# Jobs are pre-built locally (src/prompts.py): one JSON line = one forward pass. kind = "text" (no image tokens) or
# "video" (16 frames, view = full | person | scene). Score s = log P(Yes) − log P(No) from the next-token logits.
# D14: the LM's final norm and lm_head run in fp32 on top of the fp16 backbone.
import glob, json, os, subprocess, sys, time
import multiprocessing as mp
from collections import Counter

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==4.51.3", "accelerate==1.6.0"],
               check=True)
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")   # D24: deterministic cuBLAS
import torch  # noqa: E402

OUT = "/kaggle/working"


def say(*a):
    print(*a, flush=True)
    with open(os.path.join(OUT, "run_log.txt"), "a") as f:
        print(*a, file=f)


def find(name):
    hits = sorted(glob.glob(f"/kaggle/input/**/{name}", recursive=True), key=len)
    return hits[0] if hits else None


jobs_path = find(JOBS_FILE)
if jobs_path is None:
    raise SystemExit(f"{JOBS_FILE} not found under /kaggle/input: attach the dataset 'pid-vlm-sor-jobs'.")
JOBS = [json.loads(l) for l in open(jobs_path)]
say(f"{RUN_TAG}: {len(JOBS)} jobs from {jobs_path}; kinds {dict(Counter(j['kind'] for j in JOBS))}; "
    f"views {dict(Counter(j.get('view') for j in JOBS))}")

ROWS, FR, CROPS = {}, None, None
if any(j["kind"] == "video" for j in JOBS):
    s1 = find(globals().get("SAMPLES_FILE", "samples_val_S1.jsonl"))
    ROWS = {json.loads(l)["ped"]: json.loads(l) for l in open(s1)}
    if any(j.get("view") == "full" for j in JOBS):
        tarp = os.path.join(os.path.dirname(s1), "frames.tar")
        FR = "/tmp/frames_root"
        if not os.path.isdir(os.path.join(FR, "frames")):
            os.makedirs(FR, exist_ok=True)
            subprocess.run(["tar", "-xf", tarp, "-C", FR], check=True)
        FR = os.path.join(FR, "frames")
    if any(j.get("view") in ("person", "scene") for j in JOBS):
        ct = find("crops.tar")
        if ct is None:
            raise SystemExit("crops.tar not found: attach the 'pid-vlm-sor-crops' kernel output.")
        CROPS = "/tmp/crops_root"
        if not os.path.isdir(os.path.join(CROPS, "crops")):
            os.makedirs(CROPS, exist_ok=True)
            subprocess.run(["tar", "-xf", ct, "-C", CROPS], check=True)
        CROPS = os.path.join(CROPS, "crops")

NGPU = len(subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout.strip().splitlines())
peds = sorted({j["ped"] for j in JOBS})
owner = {p: k % max(NGPU, 1) for k, p in enumerate(peds)}
MODEL_HOLDER = {}


def load_model(dev):
    if FAMILY == "qwen":
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            MODEL_ID, revision=MODEL_REV, torch_dtype=torch.float16, attn_implementation="sdpa").to(dev).eval()
        proc = AutoProcessor.from_pretrained(MODEL_ID, revision=MODEL_REV)
        lm, head = model.model, model.lm_head                       # transformers 4.51: .model = text decoder
    elif FAMILY == "qwen_text":                                    # Qwen2.5-7B-Instruct, text-only control
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        kw = {}
        if globals().get("LOAD_4BIT"):
            kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16,
                                                           bnb_4bit_quant_type="nf4")
        model = AutoModelForCausalLM.from_pretrained(MODEL_ID, revision=MODEL_REV, torch_dtype=torch.float16,
                                                     attn_implementation="sdpa", device_map={"": dev}, **kw).eval()
        proc = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REV)
        lm, head = model.model, model.lm_head
    else:                                                          # InternVL3 (D13 protocol)
        from transformers import AutoModel, AutoTokenizer
        model = AutoModel.from_pretrained(MODEL_ID, revision=MODEL_REV, torch_dtype=torch.float16,
                                          low_cpu_mem_usage=True, use_flash_attn=False,
                                          trust_remote_code=True).to(dev).eval()
        proc = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REV, trust_remote_code=True, use_fast=False)
        model.img_context_token_id = proc.convert_tokens_to_ids("<IMG_CONTEXT>")
        model.language_model.config._attn_implementation = "sdpa"
        lm, head = model.language_model.model, model.language_model.lm_head
    # ---- D14: final norm + lm_head in fp32
    lm.norm.float()
    lm.norm.register_forward_pre_hook(lambda m, args: (args[0].float(), *args[1:]))
    if not globals().get("LOAD_4BIT"):
        # Qwen2.5-VL-3B ties lm_head to the input embedding: give the head its own fp32 copy so the embedding stays
        # fp16 (casting the shared tensor in place made the embeddings fp32 -> dtype error in layer 0).
        head.weight = torch.nn.Parameter(head.weight.detach().clone().float(), requires_grad=False)
        if head.bias is not None:
            head.bias = torch.nn.Parameter(head.bias.detach().clone().float(), requires_grad=False)
        emb = model.get_input_embeddings()
        assert emb.weight.dtype == torch.float16 and head.weight.data_ptr() != emb.weight.data_ptr()
    return model, proc


def tok_of(proc):
    return proc.tokenizer if FAMILY == "qwen" else proc


def vision_modules(model):
    return {"qwen": lambda: [model.visual], "internvl": lambda: [model.vision_model, model.mlp1],
            "qwen_text": lambda: []}[FAMILY]()


def frames_for(j):
    import cv2
    row = ROWS[j["ped"]]
    if j["view"] == "full":
        return render(load_frames(FR, row, WIDTH), row, "full", WIDTH)
    d = os.path.join(CROPS, j["view"], j["ped"])
    imgs = [cv2.imread(os.path.join(d, f"{k:02d}.jpg")) for k in range(16)]
    assert all(im is not None for im in imgs), f"missing crop frames {d}"
    return imgs


def build_inputs(proc, frames_bgr, text, dev):
    import numpy as np
    if FAMILY in ("qwen", "qwen_text"):
        if frames_bgr is None:
            msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}] \
                if FAMILY == "qwen_text" else \
                [{"role": "system", "content": [{"type": "text", "text": SYSTEM}]},
                 {"role": "user", "content": [{"type": "text", "text": text}]}]
            chat = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            tk = proc if FAMILY == "qwen_text" else proc.tokenizer
            enc = tk(chat, return_tensors="pt")
            return chat, {"input_ids": enc["input_ids"].to(dev), "attention_mask": enc["attention_mask"].to(dev)}
        vid = np.stack([f[:, :, ::-1] for f in frames_bgr])
        msgs = [{"role": "system", "content": [{"type": "text", "text": SYSTEM}]},
                {"role": "user", "content": [{"type": "video"}, {"type": "text", "text": text}]}]
        chat = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        return chat, proc(text=[chat], videos=[vid], fps=30.0, return_tensors="pt").to(dev)
    import copy
    tpl = copy.deepcopy(MODEL_HOLDER["model"].conv_template)
    tpl.system_message = SYSTEM
    if frames_bgr is None:
        tpl.append_message(tpl.roles[0], text); tpl.append_message(tpl.roles[1], None)
        chat = tpl.get_prompt()
        enc = proc(chat, return_tensors="pt")
        return chat, {"input_ids": enc["input_ids"].to(dev), "attention_mask": enc["attention_mask"].to(dev)}
    import torchvision.transforms as T
    from PIL import Image
    from torchvision.transforms.functional import InterpolationMode
    tf = T.Compose([T.Resize((IVL_SIZE, IVL_SIZE), interpolation=InterpolationMode.BICUBIC), T.ToTensor(),
                    T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))])
    pv = torch.stack([tf(Image.fromarray(np.ascontiguousarray(f[:, :, ::-1]))) for f in frames_bgr])
    q = "".join(f"Frame{i + 1}: <image>\n" for i in range(len(frames_bgr))) + text
    tpl.append_message(tpl.roles[0], q); tpl.append_message(tpl.roles[1], None)
    chat = tpl.get_prompt()
    query = chat
    for _ in range(len(frames_bgr)):
        query = query.replace("<image>", "<img>" + "<IMG_CONTEXT>" * MODEL_HOLDER["model"].num_image_token + "</img>", 1)
    enc = proc(query, return_tensors="pt")
    return chat, {"input_ids": enc["input_ids"].to(dev), "attention_mask": enc["attention_mask"].to(dev),
                  "pixel_values": pv.to(dev)}


def forward_logits(model, inp):
    if FAMILY in ("qwen", "qwen_text") or "pixel_values" not in inp:
        if FAMILY == "internvl":
            return model.language_model(input_ids=inp["input_ids"], attention_mask=inp["attention_mask"]).logits[0, -1]
        return model(**inp).logits[0, -1]
    vdt = next(model.vision_model.parameters()).dtype
    vit = model.extract_feature(inp["pixel_values"].to(vdt))
    ids = inp["input_ids"]
    emb = model.language_model.get_input_embeddings()(ids)
    B, N, C = emb.shape
    emb = emb.reshape(B * N, C)
    sel = ids.reshape(-1) == model.img_context_token_id
    assert int(sel.sum()) == vit.shape[0] * vit.shape[1]
    emb[sel] = vit.reshape(-1, C).to(emb.dtype)
    return model.language_model(inputs_embeds=emb.reshape(B, N, C), attention_mask=inp["attention_mask"]).logits[0, -1]


def score(model, proc, frames, text, dev, yes_id, no_id):
    chat, inp = build_inputs(proc, frames, text, dev)
    torch.cuda.synchronize(dev)
    t0 = time.time()
    with torch.inference_mode():
        logits = forward_logits(model, inp)
    torch.cuda.synchronize(dev)
    head_dtype = str(logits.dtype)
    logits = logits.float()
    lp = logits.log_softmax(-1)
    top = int(lp.argmax())
    return dict(s=float(lp[yes_id] - lp[no_id]), lp_yes=float(lp[yes_id]), lp_no=float(lp[no_id]),
                mass=float(lp[yes_id].exp() + lp[no_id].exp()), top_tok=tok_of(proc).decode([top]),
                nan=bool(torch.isnan(logits).any()), secs=time.time() - t0, n_tok=int(inp["input_ids"].shape[1]),
                logits_dtype=head_dtype), chat


def set_determinism(on):
    """D24 fix: fixed cuDNN algorithm choice (no autotuning), deterministic kernels where torch has them."""
    torch.backends.cudnn.benchmark = not on and torch.backends.cudnn.benchmark
    torch.backends.cudnn.deterministic = bool(on)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if on:
        torch.use_deterministic_algorithms(True, warn_only=True)


def diag_settings(k):
    """DIAG_DET run: gpu0 = old settings (no flags, no warm-up), gpu1 = new (flags + warm-up)."""
    return (k == 1) if globals().get("DIAG_DET") else bool(globals().get("DETERMINISTIC", True))


def worker(k):
    dev = torch.device(f"cuda:{k}")
    det_on = diag_settings(k)
    set_determinism(det_on)
    model, proc = load_model(dev)
    MODEL_HOLDER["model"] = model
    tk = tok_of(proc)
    ids = {w: tk.encode(w, add_special_tokens=False) for w in ("Yes", "No")}
    assert len(ids["Yes"]) == 1 and len(ids["No"]) == 1, ids
    yes_id, no_id = ids["Yes"][0], ids["No"][0]
    path = os.path.join(OUT, f"scores_shard{k}.jsonl")
    done = {json.loads(l)["key"] for l in open(path)} if os.path.exists(path) else set()
    mine = [j for j in JOBS if (globals().get("DIAG_DET") or owner[j["ped"]] == k) and j["key"] not in done]
    mine.sort(key=lambda j: (j["ped"], str(j.get("view")), j["key"]))
    say(f"[gpu{k}] {len(mine)} jobs, {len(done)} already done; deterministic settings {det_on}")
    if det_on and mine:                                # D24: warm-up passes, discarded (first video and text shapes)
        for j in mine[:2]:
            score(model, proc, frames_for(j) if j["kind"] == "video" else None, j["text"], dev, yes_id, no_id)
        say(f"[gpu{k}] warm-up done")
    fh = open(path, "a")
    cache_key, cache = None, None
    t_start = time.time()
    for n, j in enumerate(mine):
        frames = None
        if j["kind"] == "video":
            ck = (j["ped"], j["view"])
            if ck != cache_key:
                cache_key, cache = ck, frames_for(j)
            frames = cache
        res, chat = score(model, proc, frames, j["text"], dev, yes_id, no_id)
        res["retry_fp32_vision"] = False
        if res["nan"] and vision_modules(model):
            try:
                for m in vision_modules(model):
                    m.float()
                res, chat = score(model, proc, frames, j["text"], dev, yes_id, no_id)
                res["retry_fp32_vision"] = True
            finally:
                for m in vision_modules(model):
                    m.half()
            say(f"[gpu{k}] NaN at {j['key']} -> retry s={res['s']} nan={res['nan']}")
        if n == 0:
            say(f"=== [gpu{k}] example prompt ===\n{chat}\n=== n_tok {res['n_tok']} logits dtype {res['logits_dtype']}")
            json.dump(dict(chat=chat, n_tok=res["n_tok"], token_ids=ids), open(os.path.join(OUT, f"prompt_example_{k}.json"), "w"), indent=1)
        rec = {kk: v for kk, v in j.items() if kk != "text"}
        rec.update(res)
        fh.write(json.dumps(rec) + "\n"); fh.flush()
        if n % 200 == 0:
            say(f"[gpu{k}] {n}/{len(mine)} {(time.time() - t_start) / 60:.1f} min s={res['s']:.3f} "
                f"mass={res['mass']:.3f} top={res['top_tok']!r} {res['secs']:.2f}s/pass")
    fh.close()
    if globals().get("DIAG_DET"):                    # rescore the whole subset twice more: reversed order, then forward
        first = {json.loads(l)["key"]: json.loads(l)["s"] for l in open(path)}
        reps = {}
        for name, seq in (("rev", mine[::-1]), ("fwd2", mine)):
            reps[name] = {}
            for j in seq:
                fr = frames_for(j) if j["kind"] == "video" else None
                reps[name][j["key"]] = score(model, proc, fr, j["text"], dev, yes_id, no_id)[0]["s"]
        json.dump(dict(gpu=k, deterministic=det_on, first=first, **reps),
                  open(os.path.join(OUT, f"diag_det_gpu{k}.json"), "w"), indent=1)
        say(f"[gpu{k}] diag max|first-rev| {max(abs(first[x] - reps['rev'][x]) for x in first):.2e} "
            f"max|first-fwd2| {max(abs(first[x] - reps['fwd2'][x]) for x in first):.2e} "
            f"max|rev-fwd2| {max(abs(reps['rev'][x] - reps['fwd2'][x]) for x in first):.2e}")
    if k == 0:                                     # determinism: first N jobs rescored, + job 0 repeated N times
        recs = [json.loads(l) for l in open(path)][:DETERMINISM_N]
        byk = {j["key"]: j for j in JOBS}
        out = []
        for r in recs:
            j = byk[r["key"]]
            fr = frames_for(j) if j["kind"] == "video" else None
            res, _ = score(model, proc, fr, j["text"], dev, yes_id, no_id)
            out.append(dict(key=r["key"], s1=r["s"], s2=res["s"], abs_diff=abs(r["s"] - res["s"])))
        j = byk[recs[0]["key"]]
        fr = frames_for(j) if j["kind"] == "video" else None
        rep = [score(model, proc, fr, j["text"], dev, yes_id, no_id)[0]["s"] for _ in range(DETERMINISM_N)]
        det = dict(rescore=out, repeat_key=j["key"], repeat_s=rep,
                   max_abs_diff=max([o["abs_diff"] for o in out] + [max(rep) - min(rep)]))
        json.dump(det, open(os.path.join(OUT, "determinism.json"), "w"), indent=1)
        say("determinism max |ds| =", det["max_abs_diff"])


if __name__ == "__main__":
    say("torch", torch.__version__, subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout)
    assert NGPU >= 1, "no GPU"
    if FAMILY == "qwen_text" and globals().get("LOAD_4BIT"):
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "bitsandbytes==0.45.5"], check=True)
    from huggingface_hub import snapshot_download
    snapshot_download(MODEL_ID, revision=MODEL_REV)
    import transformers
    say("transformers", transformers.__version__)
    ctx = mp.get_context("fork")
    procs = [ctx.Process(target=worker, args=(k,)) for k in range(NGPU)]
    for p in procs:
        p.start()
    while any(p.is_alive() for p in procs):
        time.sleep(60)
        nd = sum(sum(1 for _ in open(os.path.join(OUT, f"scores_shard{k}.jsonl")))
                 for k in range(NGPU) if os.path.exists(os.path.join(OUT, f"scores_shard{k}.jsonl")))
        say(f"progress {nd}/{len(JOBS)} passes ({time.strftime('%H:%M:%S')})")
    codes = [p.exitcode for p in procs]
    say("worker exit codes", codes)
    recs = []
    for k in range(NGPU):
        pth = os.path.join(OUT, f"scores_shard{k}.jsonl")
        if os.path.exists(pth):
            recs += [json.loads(l) for l in open(pth)]
    import pandas as pd
    df = pd.DataFrame(recs)
    assert len(df), f"no passes scored (worker exit codes {codes}); see the worker traceback above"
    if "cues" in df:
        df["cues"] = df["cues"].map(json.dumps)
    df.to_parquet(os.path.join(OUT, f"scores_{RUN_TAG}.parquet"))
    summ = dict(run=RUN_TAG, model=MODEL_ID, revision=MODEL_REV, family=FAMILY, n_passes=len(df),
                expected=len(JOBS), exit_codes=codes, secs_mean=float(df.secs.mean()), n_tok_mean=float(df.n_tok.mean()),
                n_nan=int(df.nan.sum()), n_retry=int((df.retry_fp32_vision == True).sum()),
                mass_median=float(df.mass.median()), mass_min=float(df.mass.min()),
                top_tokens=dict(Counter(df.top_tok).most_common(8)), logits_dtype=dict(Counter(df.logits_dtype)),
                sd_s=float(df.s.std()), yes_rate=float((df.s > 0).mean()))
    if os.path.exists(os.path.join(OUT, "determinism.json")):
        summ["determinism_max_abs_ds"] = json.load(open(os.path.join(OUT, "determinism.json")))["max_abs_diff"]
    json.dump(summ, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
    say(json.dumps(summ, indent=1))
    import yaml
    yaml.safe_dump(dict(run=RUN_TAG, family=FAMILY, model_id=MODEL_ID, model_revision=MODEL_REV,
                        dtype="float16 backbone; final norm + lm_head fp32 (D14)" + (" ; 4-bit nf4" if globals().get("LOAD_4BIT") else ""),
                        attn="sdpa", width=WIDTH, ivl_size=IVL_SIZE, fps=30.0, n_frames=16, system=SYSTEM,
                        jobs_file=JOBS_FILE, transformers="4.51.3", deterministic=bool(globals().get("DETERMINISTIC", True)), seeds=dict(samples=0, bootstrap=0)),
                   open(os.path.join(OUT, "config.yaml"), "w"), sort_keys=False)
    import zipfile
    zp = os.path.join(OUT, f"sor_results_{RUN_TAG}.zip")
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(os.listdir(OUT)):
            if f.endswith((".json", ".jsonl", ".parquet", ".yaml", ".txt")):
                z.write(os.path.join(OUT, f), arcname=f"{RUN_TAG}/{f}")
    say("DONE", zp)
