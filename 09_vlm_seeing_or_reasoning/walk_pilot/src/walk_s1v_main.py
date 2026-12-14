# ==== walk_s1v_main.py : Stage 1 extension (user decision 10 Dec, item 3): read-only extraction on all 239 PIE val
# tracks x 2 orders. The scorer, mask and hook code above is sliced unchanged from walk_s1_kernel.py at build time.
# Logs the GPU index and UUID of every pass (user decision 10 Dec, item 1).
FR_V = None


def setup_val():
    global JOBS, ROWS_V, CACHED_ALL, TERC_V, FR_V, GPU_UUID
    ds = os.path.dirname(find("jobs_R0C2_val.jsonl"))
    JOBS = jl(os.path.join(ds, "jobs_R0C2_val.jsonl"))
    ROWS_V = {r["ped"]: r for r in jl(os.path.join(ds, "samples_val_S1.jsonl"))}
    CACHED_ALL = json.load(open(os.path.join(ds, "r0v_cached_c2_all.json")))
    TERC_V = json.load(open(os.path.join(ds, "tercile_val.json")))
    ext = os.path.join(ds, "frames", "frames")                          # WP-09: Kaggle auto-extracts the tar
    if os.path.isdir(ext):
        FR_V = ext
    elif os.path.exists(os.path.join(ds, "frames.tar")):
        subprocess.run(["mkdir", "-p", "/tmp/fr_v"], check=True)
        subprocess.run(["tar", "-xf", os.path.join(ds, "frames.tar"), "-C", "/tmp/fr_v"], check=True)
        FR_V = "/tmp/fr_v/frames"
    else:
        hits = sorted(glob.glob(os.path.join(ds, "*", "frames", "w672")))
        assert hits, os.listdir(ds)
        FR_V = os.path.dirname(hits[0])
    q = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"], capture_output=True, text=True).stdout
    GPU_UUID = {int(a): b.strip() for a, b in (l.split(",") for l in q.strip().splitlines())}
    assert len(JOBS) == 478 and len({j["ped"] for j in JOBS}) == 239, len(JOBS)
    print("val frames:", FR_V, "| gpus", GPU_UUID, flush=True)


def worker_v(k):
    dev = torch.device(f"cuda:{k}")
    set_determinism(True)
    model, proc = load_model(dev)
    tk = proc.tokenizer
    ids = [tk.encode(w, add_special_tokens=False)[0] for w in ("Yes", "No")]
    hk = Hooks(model)
    hk.attach()
    peds = sorted({j["ped"] for j in JOBS})
    mine = sorted([j for j in JOBS if peds.index(j["ped"]) % NGPU == k], key=lambda j: (j["ped"], j["key"]))
    fr0 = render(load_frames(FR_V, ROWS_V[mine[0]["ped"]], WIDTH), ROWS_V[mine[0]["ped"]], "full", WIDTH)
    for _ in range(2):                                                   # D24 warm-up, discarded
        run_pass(model, proc, hk, fr0, ROWS_V[mine[0]["ped"]], mine[0]["text"], dev, ids, "read")
    keys, recs, A, B, masks, cache_ped, t0 = [], [], {L: [] for L in LAYERS}, {L: [] for L in LAYERS}, {}, None, time.time()
    for n, j in enumerate(mine):
        if j["ped"] != cache_ped:
            row = ROWS_V[j["ped"]]
            fr = render(load_frames(FR_V, row, WIDTH), row, "full", WIDTH)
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
        recs.append(dict(key=j["key"], ped=j["ped"], order=j["order"], tercile=TERC_V[j["ped"]], gpu=k,
                         gpu_uuid=GPU_UUID.get(k), cached=CACHED_ALL.get(j["key"]), **res))
        for L in LAYERS:
            A[L].append(vec(rec, f"A{L}"))
            B[L].append(vec(rec, f"B{L}"))
        if j["ped"] not in masks:
            masks[j["ped"]] = dict(groups=meta["groups"], info=meta["info"])
        if n % 50 == 0 or n == len(mine) - 1:
            say(f"[gpu{k}] V {n + 1}/{len(mine)} {(time.time() - t0) / 60:.1f} min s={res['s']:.3f} {res['secs']:.2f}s/pass")
    np.savez(os.path.join(OUT, f"feats_val_gpu{k}.npz"), keys=np.array(keys),
             **{f"A{L}": np.stack(A[L]) for L in LAYERS}, **{f"B{L}": np.stack(B[L]) for L in LAYERS})
    with open(os.path.join(OUT, f"scores_val_gpu{k}.jsonl"), "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    json.dump(masks, open(os.path.join(OUT, f"masks_val_gpu{k}.json"), "w"))
    say(f"[gpu{k}] done")


if __name__ == "__main__":
    say("torch", torch.__version__, subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout)
    setup_val()
    from huggingface_hub import snapshot_download
    snapshot_download(MODEL_ID, revision=MODEL_REV)
    import transformers
    say("transformers", transformers.__version__, "| jobs val", len(JOBS))
    ctx = mp.get_context("fork")
    procs = [ctx.Process(target=worker_v, args=(k,)) for k in range(NGPU)]
    for p in procs:
        p.start()
    while any(p.is_alive() for p in procs):
        time.sleep(120)
        say("alive", [p.is_alive() for p in procs], time.strftime("%H:%M:%S"))
    say("exit codes", [p.exitcode for p in procs])
    import zipfile
    with zipfile.ZipFile(os.path.join(OUT, "walk_s1v_results.zip"), "w", zipfile.ZIP_DEFLATED) as z:
        for f in os.listdir(OUT):
            if f.endswith((".json", ".jsonl", ".npz", ".txt")):
                z.write(os.path.join(OUT, f), arcname=f)
    say("DONE")
