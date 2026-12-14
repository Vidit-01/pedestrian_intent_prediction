"""JAAD 7B chain on sumeetnadkarni (S7-27). Token only from KAGGLE_API_TOKEN in the environment. Polls every 10 min.
1. wait for pid-vlm-jaad-data; download its small files; DATA GATE vs jaad/data/kag_check/rd:
   samples byte-identical, same frame-mean keys and every |diff| <= 0.5, frames_report validity identical. Fail -> stop.
2. push J7a, J7b; when the first ends push J7c.
3. when J7a/b/c have all ended: analysis7b.py tune (J7c) -> jobs7b.py r4 test + val (with tuned) -> push J7R4.
Each finished kernel's output goes to outputs/<run lower>/."""
import hashlib, json, os, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
PILOT = os.path.dirname(os.path.dirname(HERE))
U = "sumeetnadkarni"
REF = os.path.join(PILOT, "jaad", "data", "kag_check", "rd")
OUT = os.path.join(HERE, "outputs")


def log(*a):
    with open(os.path.join(HERE, "chain_sumeet.log"), "a") as f:
        print(time.strftime("%Y-%m-%d %H:%M:%S"), *a, file=f, flush=True)


def kg(*a):
    return subprocess.run([sys.executable, "-m", "kaggle", *a], capture_output=True, text=True).stdout


def status(slug):
    s = kg("kernels", "status", f"{U}/{slug}").lower()
    for w in ("complete", "error", "cancel", "running", "queued"):
        if w in s:
            return w
    return s.strip()[-60:]


def run(cmd):
    r = subprocess.run([sys.executable, *cmd], capture_output=True, text=True, cwd=PILOT)
    log("run", cmd[0], r.returncode, (r.stdout + r.stderr).strip()[-400:])
    return r.returncode == 0


def push(run_):
    return run([os.path.join(HERE, "build_jaad7b.py"), "--run", run_, "--user", U, "--push"])


def fetch(run_):
    d = os.path.join(OUT, run_.lower())
    os.makedirs(d, exist_ok=True)
    kg("kernels", "output", f"{U}/pid-vlm-7b-jaad-{run_.lower()}", "-p", d)
    log("downloaded", run_, sorted(os.listdir(d)))
    return d


# ---- 1. data gate
while status("pid-vlm-jaad-data") not in ("complete", "error", "cancel"):
    time.sleep(300)
d = os.path.join(HERE, "data_check")
os.makedirs(d, exist_ok=True)
kg("kernels", "output", f"{U}/pid-vlm-jaad-data", "-p", d, "--file-pattern", r"(samples_jaad_all_S1\.jsonl|frame_means\.json|frames_report\.json|.*\.log)$")
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
try:
    ok_s = sha(os.path.join(d, "samples_jaad_all_S1.jsonl")) == sha(os.path.join(REF, "samples_jaad_all_S1.jsonl"))
    fm, fr = json.load(open(os.path.join(d, "frame_means.json"))), json.load(open(os.path.join(REF, "frame_means.json")))
    ok_k = set(fm) == set(fr)
    mx = max(abs(fm[k] - fr[k]) for k in fr) if ok_k else float("inf")
    r1, r2 = json.load(open(os.path.join(d, "frames_report.json"))), json.load(open(os.path.join(REF, "frames_report.json")))
    strip = lambda v: {k: x for k, x in v.items() if k != "minutes"}          # run time is not data
    ok_v = strip(r1["validity"]) == strip(r2["validity"]) and r1["tracks"] == r2["tracks"] and r1["clips"] == r2["clips"]
except Exception as e:  # noqa: BLE001
    ok_s = ok_k = ok_v = False; mx = repr(e)
gate = dict(samples_identical=ok_s, frame_keys_identical=ok_k, frame_mean_max_abs_diff=mx, validity_identical=ok_v,
            n_frames=len(fm) if ok_k else None)
json.dump(gate, open(os.path.join(d, "gate.json"), "w"), indent=1, default=str)
log("DATA GATE", gate)
if not (ok_s and ok_k and ok_v and mx <= 0.5):
    log("DATA GATE FAILED: stopping, nothing pushed")
    sys.exit(1)

# ---- 2/3. GPU runs
pushed, done = [], set()
for r in ("J7a", "J7b"):
    if push(r):
        pushed.append(r)
while True:
    for r in list(pushed):
        if r in done:
            continue
        s = status(f"pid-vlm-7b-jaad-{r.lower()}")
        if s in ("complete", "error", "cancel"):
            done.add(r); log(r, s); fetch(r)
            if "J7c" not in pushed and push("J7c"):
                pushed.append("J7c")
    if {"J7a", "J7b", "J7c"} <= done and "J7R4" not in pushed:
        P = {r: os.path.join(OUT, r.lower(), f"scores_{r}.parquet") for r in ("J7a", "J7b", "J7c")}
        if not all(os.path.exists(p) for p in P.values()):
            log("missing perception parquet, stopping before R4", P); break
        tuned = os.path.join(HERE, "frozen_jaad_tuned.json")
        ok = run([os.path.join(HERE, "analysis7b.py"), "tune", "--scores", P["J7c"]])
        ok = ok and run([os.path.join(HERE, "jobs7b.py"), "r4", "--split", "test", "--perc", *P.values(), "--tuned", tuned])
        ok = ok and run([os.path.join(HERE, "jobs7b.py"), "r4", "--split", "val", "--perc", *P.values(), "--tuned", tuned])
        if ok and push("J7R4"):
            pushed.append("J7R4")
        else:
            log("R4 step failed, stopping"); break
    if "J7R4" in done:
        break
    time.sleep(600)
log("chain finished", sorted(done))
