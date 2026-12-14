# ==== walk_s3a_main.py : Stage 3a response check (user decision 10 Dec, item 2b). The scorer, mask and hook code above
# is sliced unchanged from walk_s1_kernel.py at build time. 100 train+val tracks (s3a_tracks.json; brief of 10 Dec evening, B3), both answer orders,
# 4 passes each: PT-walk, PT-stand (text sentence before the question, read-only hooks) and PA-walk, PA-stand (Site A
# write of the track's out-of-fold frozen direction to mu+ / mu-). All passes of a track run back to back on one GPU in
# one session; the GPU index and UUID of every pass are logged.
SENT = {"walk": "The pedestrian is walking.", "stand": "The pedestrian is standing still."}
Q = "\nWill this pedestrian"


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
    d3 = os.path.dirname(find("s3a_tracks.json"))
    TRK = json.load(open(os.path.join(d3, "s3a_tracks.json")))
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
    assert len(ROWS) == len(want) == 100 and len(JOBS) == 200, (len(ROWS), len(JOBS))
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
    peds = sorted(tinfo)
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
        L = ti["layer"]
        w = torch.tensor(ti["w"], dtype=torch.float64, device=dev)
        ww = float(w @ w)
        for j in sorted(byped[p], key=lambda j: j["order"]):
            base = dict(ped=p, key=j["key"], order=j["order"], fold=ti["fold"], layer=L, walking=ti["walking"], gpu=k,
                        gpu_uuid=GPU_UUID.get(k))
            for which in ("walk", "stand"):
                res, _, _ = run_pass(model, proc, hk, fr, row, with_sentence(j["text"], which), dev, ids, "read")
                out.append(dict(base, cond=f"PT-{which}", s=res["s"], nan=res["nan"], secs=res["secs"], n_tok=res["n_tok"]))
            for which, zt in (("walk", ti["mu_plus"]), ("stand", ti["mu_minus"])):
                box = {}

                def wfn(pre, zt=zt, box=box):
                    zbar = float(w @ pre.double())                        # pre-write coordinate from this pass
                    box["zbar"] = zbar
                    return ((zt - zbar) / ww * w).float()
                res, rec, _ = run_pass(model, proc, hk, fr, row, j["text"], dev, ids, "write", L, wfn)
                meas = float(w.cpu() @ rec["post_pool"].double())
                out.append(dict(base, cond=f"PA-{which}", s=res["s"], nan=res["nan"], secs=res["secs"], n_tok=res["n_tok"],
                                zstar=zt, zbar=box["zbar"], z_measured=meas, delta_norm=rec["delta_norm"],
                                n_mask_tok=res["n_mask_tok"]))
        say(f"[gpu{k}] {n + 1}/{len(mine)} {(time.time() - t0) / 60:.1f} min")
        with open(os.path.join(OUT, f"s3a_gpu{k}.jsonl"), "w") as f:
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
