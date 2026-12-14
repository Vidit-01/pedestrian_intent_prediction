"""Push queued Kaggle kernels per account, keeping at most MAX_RUNNING GPU sessions per account.
Tokens come only from env vars TOK_<user> (value "own" = default kaggle config). Usage:
  python internvl/push_queue.py user1=dir1,dir2 user2=dir3 ...
Each pass (every 10 min): for each account, count its kernels from this queue that are RUNNING/QUEUED; while below the
cap, push the next one. A refused push (quota / concurrency) is retried on the next pass. Prints one line per event and
QUEUE_DONE when every kernel has been pushed."""
import json, os, subprocess, sys, time
from datetime import datetime

MAX_RUNNING = 2
Q = {}
for a in sys.argv[1:]:
    u, ds = a.split("=", 1)
    Q[u] = [d for d in ds.split(",") if d]
pushed = {u: [] for u in Q}


def kg(user, *args):
    env = dict(os.environ)
    tok = os.environ[f"TOK_{user}"]
    env.pop("KAGGLE_API_TOKEN", None)
    if tok != "own":
        env["KAGGLE_API_TOKEN"] = tok
    r = subprocess.run([sys.executable, "-m", "kaggle", *args], env=env, capture_output=True, text=True)
    return (r.stdout + r.stderr).strip().splitlines()[-1:] or [""]


def say(*a):
    print(datetime.now().strftime("%d %H:%M"), *a, flush=True)


while any(Q.values()):
    for u in Q:
        active = 0
        for d in pushed[u]:
            kid = json.load(open(os.path.join(d, "kernel-metadata.json")))["id"]
            s = kg(u, "kernels", "status", kid)[0]
            if "RUNNING" in s or "QUEUED" in s:
                active += 1
        while Q[u] and active < MAX_RUNNING:
            d = Q[u][0]
            out = kg(u, "kernels", "push", "-p", d, "--accelerator", "NvidiaTeslaT4")[0]
            say(u, os.path.basename(d), out[:140])
            if "successfully pushed" in out:
                pushed[u].append(Q[u].pop(0))
                active += 1
            else:
                break
    if any(Q.values()):
        time.sleep(600)
say("QUEUE_DONE")
