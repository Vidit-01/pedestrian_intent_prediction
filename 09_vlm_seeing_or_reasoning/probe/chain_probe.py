"""Resumable chain for the probe extraction (PR-08). State in probe/chain_state.json; log probe/chain_probe.log.
Env: TOK_RUSHABH, TOK_SUMEET (tokens only through the environment).
- Watches VAL (rushabh26) and JAAD (sumeetnadkarni) extraction runs; downloads their outputs to probe/outputs/<run>.
- PIE test/train data rebuilt on sumeetnadkarni: frames kernel done -> setup_report check -> push crops kernel ->
  crop_report check -> data verified (check_data.py; any mismatch stops that branch, nothing else).
- TRAIN / TEST extraction pushed on sumeetnadkarni once their data is verified, with the slot rule: at most one probe GPU
  kernel on sumeetnadkarni until the 7B chain has pushed J7R4 (scale_7b/resume_state.json); after that, at most
  2 minus the 7B kernels still running."""
import json, os, re, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
PILOT = os.path.dirname(HERE)
SO = os.path.join(PILOT, "seeing_or_reasoning", "outputs")
TOK = {"rushabh26": os.environ["TOK_RUSHABH"], "sumeetnadkarni": os.environ["TOK_SUMEET"]}
SP = os.path.join(HERE, "chain_state.json")
S7 = os.path.join(PILOT, "scale_7b", "resume_state.json")
U = "sumeetnadkarni"
REF = {"test": (os.path.join(SO, "test_data", "pie_test", "setup_report.json"), os.path.join(SO, "crops_test", "crop_report.json")),
       "train": (os.path.join(SO, "k_data_rushabh26", "pie_train", "setup_report.json"),
                 os.path.join(SO, "k_crops_rushabh26", "crop_report.json"))}
ST = json.load(open(SP)) if os.path.exists(SP) else {
    "watch": {"VAL": ["rushabh26", "pid-vlm-probe-val", "gpu"], "JAAD": [U, "pid-vlm-probe-jaad", "gpu"],
              "DATA_test": [U, "pid-vlm-pilot-data-test", "cpu"], "DATA_train": [U, "pid-vlm-pilot-data-train", "cpu"]},
    "done": [], "verified": [], "failed": [], "pushed": ["VAL", "JAAD", "DATA_test", "DATA_train"]}


def save():
    json.dump(ST, open(SP, "w"), indent=1)


def log(*a):
    with open(os.path.join(HERE, "chain_probe.log"), "a", encoding="utf-8") as f:
        print(time.strftime("%Y-%m-%d %H:%M:%S"), *a, file=f, flush=True)


def kg(user, *a):
    r = subprocess.run([sys.executable, "-m", "kaggle", *a], capture_output=True, text=True,
                       env=dict(os.environ, KAGGLE_API_TOKEN=TOK[user]))
    return r.stdout + r.stderr


def push(tag, kdir, user, kind):
    a = ["kernels", "push", "-p", kdir] + (["--accelerator", "NvidiaTeslaT4"] if kind == "gpu" else [])
    out = kg(user, *a)
    ok = "successfully pushed" in out
    log("push", tag, "OK" if ok else "REFUSED", out.strip()[-160:])
    if ok:
        slug = json.load(open(os.path.join(kdir, "kernel-metadata.json")))["id"].split("/")[1]
        ST["watch"][tag] = [user, slug, kind]; ST["pushed"].append(tag); save()
    return ok


def probe_gpu_running():
    return [t for t, (u, _, k) in ST["watch"].items() if u == U and k == "gpu"]


def slots_free():
    """Protect 7B (user, 10 Dec: "dont mess up the 7B stuff"): no new probe GPU kernel on sumeetnadkarni until the
    7B J7R4 run has FINISHED (or its push failed), so 7B keeps both its GPU slot and its quota. Only TRAIN runs before."""
    s7 = json.load(open(S7))
    r4_over = "J7R4" in s7.get("done", []) or "J7R4_FAILED" in s7["pushed"]
    if not r4_over:
        return 0
    seven_running = sum(1 for t in s7["watch"] if t.startswith("J7"))
    return 2 - seven_running - len(probe_gpu_running())


save()
log("chain start", ST)
while True:
    for tag, (user, slug, kind) in list(ST["watch"].items()):
        s = kg(user, "kernels", "status", f"{user}/{slug}").lower()
        if not any(w in s for w in ("complete", "error", "cancel")):
            continue
        del ST["watch"][tag]
        if "complete" not in s:
            ST["failed"].append(tag); save(); log(tag, "ENDED WITHOUT COMPLETE:", s.strip()[-60:])
            continue
        ST["done"].append(tag); save()
        if kind == "gpu":
            d = os.path.join(HERE, "outputs", tag.lower())
            os.makedirs(d, exist_ok=True)
            kg(user, "kernels", "output", f"{user}/{slug}", "-p", d)
            sm = json.load(open(os.path.join(d, "summary.json"))) if os.path.exists(os.path.join(d, "summary.json")) else {}
            log(tag, "complete; summary", {k: sm.get(k) for k in ("n_passes", "expected", "n_missing", "n_nan_logits", "n_retry",
                                                              "n_feat_nonfinite", "max_d_hook", "max_d_cached", "determinism",
                                                              "feat_mb_total", "kernel_hours")})
        else:
            split = tag.split("_")[1]
            d = os.path.join(HERE, "data_check", slug)
            os.makedirs(d, exist_ok=True)
            kg(user, "kernels", "output", f"{user}/{slug}", "-p", d, "--file-pattern", r".*report\.json$")
            rep = [os.path.join(r, f) for r, _, fs in os.walk(d) for f in fs if f.endswith("report.json")]
            log(tag, "complete; reports", rep)
            if tag.startswith("DATA_"):
                setup = [p for p in rep if p.endswith("setup_report.json")]
                ok = bool(setup) and subprocess.run([sys.executable, os.path.join(HERE, "check_data.py"), REF[split][0], setup[0]]).returncode == 0
                log(tag, "setup check", "MATCH" if ok else "MISMATCH -> branch stopped")
                if ok:
                    ST[f"setup_{split}"] = setup[0]; save()
                    push(f"CROPS_{split}", os.path.join(HERE, "data_kernels", f"pid-vlm-sor-crops-{split}"), U, "cpu")
                else:
                    ST["failed"].append(f"GATE_{split}"); save()
            else:                                                       # CROPS_<split>
                crop = [p for p in rep if p.endswith("crop_report.json")]
                ok = bool(crop) and subprocess.run([sys.executable, os.path.join(HERE, "check_data.py"), REF[split][0],
                                                    ST[f"setup_{split}"], REF[split][1], crop[0]]).returncode == 0
                log(tag, "setup+crop check", "MATCH, data verified" if ok else "MISMATCH -> branch stopped")
                (ST["verified"] if ok else ST["failed"]).append(split); save()
    for split, run in (("test", "TEST"), ("train", "TRAIN")):
        if split in ST["verified"] and run not in ST["pushed"] and slots_free() > 0:
            kdir = os.path.join(HERE, "kernels", f"pid-vlm-probe-{run.lower()}-{U}")
            if os.path.isdir(kdir):
                push(run, kdir, U, "gpu")
    # PR-10: JAADR (JAAD tracks lost to the GPU-0 OOM) runs on sumeetnadkarni after TEST has its slot
    if "JAADR" not in ST["pushed"] and ("TEST" in ST["pushed"] or "test" in ST["failed"]) and slots_free() > 0:
        push("JAADR", os.path.join(HERE, "kernels", f"pid-vlm-probe-jaadr-{U}"), U, "gpu")
    pending = [r for r, sp in (("TEST", "test"), ("TRAIN", "train")) if r not in ST["pushed"] and sp not in ST["failed"]
               and f"GATE_{sp}" not in ST["failed"]] + ([] if "JAADR" in ST["pushed"] else ["JAADR"])
    if not ST["watch"] and not pending:
        break
    time.sleep(120)
log("chain end", {k: ST[k] for k in ("done", "failed", "verified")})
