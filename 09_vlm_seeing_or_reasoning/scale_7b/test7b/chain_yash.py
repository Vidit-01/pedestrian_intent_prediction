"""Background chain for the 7B test on yashdave12 (S7-25). Token comes only from KAGGLE_API_TOKEN in the environment.
Polls every 10 min (status only, never re-pushes a queued kernel). When the first of T7_D3a/T7_D3b ends -> push T7_D3c;
when the second ends -> push T7_R0 with cap = quota left - 7.6 h (D3c still running) - 0.3 h margin.
Downloads each finished kernel's output to outputs/<tag lower>/."""
import os, re, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
U = "yashdave12"


def kg(*a):
    return subprocess.run([sys.executable, "-m", "kaggle", *a], capture_output=True, text=True).stdout


def status(slug):
    s = kg("kernels", "status", f"{U}/{slug}").lower()
    for w in ("complete", "error", "cancel", "running", "queued"):
        if w in s:
            return w
    return s.strip()[-60:]


def log(*a):
    with open(os.path.join(HERE, "chain_yash.log"), "a") as f:
        print(time.strftime("%Y-%m-%d %H:%M:%S"), *a, file=f, flush=True)


def fetch(tag):
    d = os.path.join(HERE, "outputs", tag.lower())
    os.makedirs(d, exist_ok=True)
    kg("kernels", "output", f"{U}/pid-vlm-7b-{tag.lower().replace('_', '-')}", "-p", d)
    log("downloaded", tag, sorted(os.listdir(d)))


def push(run, cap=None):
    cmd = [sys.executable, os.path.join(HERE, "build_test7b.py"), "--run", run, "--user", U, "--push"]
    if cap is not None:
        cmd += ["--cap", f"{cap:.2f}"]
    r = subprocess.run(cmd, capture_output=True, text=True)
    log("push", run, cap, r.returncode, (r.stdout + r.stderr).strip()[-300:])


done, pushed = set(), []
watch = ["T7_D3a", "T7_D3b"]
while len(pushed) < 2 or any(t not in done for t in watch):
    for t in list(watch):
        if t in done:
            continue
        s = status(f"pid-vlm-7b-{t.lower().replace('_', '-')}")
        if s in ("complete", "error", "cancel"):
            done.add(t)
            log(t, s)
            fetch(t)
            if not pushed:
                push("T7_D3c"); pushed.append("T7_D3c"); watch.append("T7_D3c")
            elif len(pushed) == 1:
                q = kg("quota")
                m = re.search(r"GPU\s+[\d.]+h\s+([\d.]+)h", q)
                left = float(m.group(1)) if m else 0.0
                cap = max(0.5, left - 7.6 - 0.3)
                log("quota left", left, "-> T7_R0 cap", cap)
                push("T7_R0", cap); pushed.append("T7_R0"); watch.append("T7_R0")
    time.sleep(600)
log("chain finished", sorted(done))
