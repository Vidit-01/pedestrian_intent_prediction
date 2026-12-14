# ==== walk_s3_main.py : Stage 3 text-only (stage3_prereg.md; derived from walk_s3a_main.py). The scorer, mask and hook
# code above is sliced unchanged from walk_s1_kernel.py at build time. All 1,082 PIE train+val tracks, both answer orders,
# 3 read-only passes each: P0 (R0-C2 unchanged, recomputed here), PT-walk, PT-stand. All passes of a track run back to
# back on one GPU in one session; the GPU index and UUID of every pass are logged.
SENT = {"walk": "The pedestrian is walking.", "stand": "The pedestrian is standing still."}
Q = "\nWill this pedestrian"
ONLY = globals().get("ONLY")                                              # None = all 1,082 tracks
TAG = globals().get("TAG", "")


def frames_dir(ds, tag):
    ext = os.path.join(ds, "frames", "frames")                          # WP-09: Kaggle auto-extracts the tar
    if os.path.isdir(ext):
        return ext
    if os.path.exists(os.path.join(ds, "frames.tar")):
        subprocess.run(["mkdir", "-p", f"/tmp/fr_{tag}"], check=True)
        subprocess.run(["tar", "-xf", os.path.join(ds, "frames.tar"), "-C", f"/tmp/fr_{tag}"], check=True)
        return f"/tmp/fr_{tag}/frames"
    hits = sorted(glob.glob(os.path.join(ds, "*", "frames", "w672")))
    assert hits, os.listdir(ds)
    return os.path.dirname(hits[0])


def setup_3a():
    global JOBS, ROWS, FRD, TRK, GPU_UUID
    d3 = os.path.dirname(find("s3_tracks.json"))
    TRK = json.load(open(os.path.join(d3, "s3_tracks.json")))
    want = {t["ped"] for t in TRK["tracks"]}
    ROWS, JOBS, FRD = {}, [], {}
    for split, sname, jname in (("train", "samples_train_S1.jsonl", "jobs_R0C2_train.jsonl"),
                                ("val", "samples_val_S1.jsonl", "jobs_R0C2_val.jsonl")):
        hits = glob.glob(f"/kaggle/input/**/{jname}", recursive=True)
        assert hits, f"missing {jname}: attach walk-pilot-s1 and walk-pilot-s1v"
        ds = os.path.dirname(hits[0])
        rows = {r["ped"]: r for r in jl(os.path.join(ds, sname)) if r["ped"] in want}
        if not rows:
            continue
        fr = frames_dir(ds, split)
        for p in rows:
            FRD[p] = fr
        ROWS.update(rows)
        JOBS += [j for j in jl(os.path.join(ds, jname)) if j["ped"] in want]
    assert len(ROWS) == len(want) == 1082 and len(JOBS) == 2164, (len(ROWS), len(JOBS))
    q = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"], capture_output=True, text=True).stdout
    GPU_UUID = {int(a): b.strip() for a, b in (l.split(",") for l in q.strip().splitlines())}
    for j in JOBS:
        assert j["text"].count(Q) == 1
    print("frames:", sorted(set(FRD.values())), "| gpus", GPU_UUID, flush=True)


def with_sentence(text, which):
    return text.replace(Q, "\n" + SENT[which] + Q, 1)


def worker_3a(k):
    dev = torch.device(f"cuda:{k}")
    set_determinism(True)
    model, proc = load_model(dev)
    tk = proc.tokenizer
    ids = [tk.encode(w, add_special_tokens=False)[0] for w in ("Yes", "No")]
    hk = Hooks(model)
    hk.attach()
    tinfo = {t["ped"]: t for t in TRK["tracks"]}
    peds = sorted(tinfo) if ONLY is None else sorted(ONLY)                # WP-18: ONLY set by the NaN-fix rerun kernel
    mine = [p for p in peds if peds.index(p) % NGPU == k]
    byped = {}
    for j in JOBS:
        byped.setdefault(j["ped"], []).append(j)
    r0 = ROWS[mine[0]]
    fr0 = render(load_frames(FRD[mine[0]], r0, WIDTH), r0, "full", WIDTH)
    for _ in range(2):                                                    # D24 warm-up, discarded
        run_pass(model, proc, hk, fr0, r0, byped[mine[0]][0]["text"], dev, ids, "read")
    out, t0 = [], time.time()
    for n, p in enumerate(mine):
        row, ti = ROWS[p], tinfo[p]
        fr = render(load_frames(FRD[p], row, WIDTH), row, "full", WIDTH)
        for j in sorted(byped[p], key=lambda j: j["order"]):
            base = dict(ped=p, key=j["key"], order=j["order"], fold=ti["fold"], walking=ti["walking"], split=ti["split"], gpu=k,
                        gpu_uuid=GPU_UUID.get(k))
            for cond, txt in (("P0", j["text"]), ("PT-walk", with_sentence(j["text"], "walk")), ("PT-stand", with_sentence(j["text"], "stand"))):
                res, _, _ = run_pass(model, proc, hk, fr, row, txt, dev, ids, "read")
                res["retry_fp32_vision"] = False
                if res["nan"]:                                            # D12 (WP-18): rescore once, vision tower fp32
                    try:
                        model.visual.float()
                        res, _, _ = run_pass(model, proc, hk, fr, row, txt, dev, ids, "read")
                        res["retry_fp32_vision"] = True
                    finally:
                        model.visual.half()
                    say(f"[gpu{k}] NaN at {j['key']} {cond} -> retry s={res['s']} nan={res['nan']}")
                out.append(dict(base, cond=cond, s=res["s"], nan=res["nan"], secs=res["secs"], n_tok=res["n_tok"],
                                retry_fp32_vision=res.get("retry_fp32_vision")))
        say(f"[gpu{k}] {n + 1}/{len(mine)} {(time.time() - t0) / 60:.1f} min")
        with open(os.path.join(OUT, f"s3{TAG}_gpu{k}.jsonl"), "w") as f:
            for r in out:
                f.write(json.dumps(r) + "\n")
    say(f"[gpu{k}] done")


if __name__ == "__main__":
    say("torch", torch.__version__, subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout)
    setup_3a()
    from huggingface_hub import snapshot_download
    snapshot_download(MODEL_ID, revision=MODEL_REV)
    ctx = mp.get_context("fork")
    procs = [ctx.Process(target=worker_3a, args=(k,)) for k in range(NGPU)]
    for p in procs:
        p.start()
    while any(p.is_alive() for p in procs):
        time.sleep(120)
        say("alive", [p.is_alive() for p in procs], time.strftime("%H:%M:%S"))
    say("exit codes", [p.exitcode for p in procs])
    say("DONE")
