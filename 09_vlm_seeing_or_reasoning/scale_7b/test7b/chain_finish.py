"""Second background chain for the 7B PIE test (S7-26). Tokens only from env: TOK_OWN (empty = ~/.kaggle), TOK_RUSHABH.
Waits on chain_yash.log (no extra Kaggle calls while waiting):
  'downloaded T7_R0'  -> if missing_keys.json is non-empty, push the remainder as T7_R0r on siddheshnadkarni (cap 1.85 h)
  'downloaded T7_D3c' -> unchanged analysis.py perception --split test on study7b with T7_D3a/b/c -> push T7_D5 on rushabh26
Then polls those two kernels every 10 min and downloads their outputs."""
import json, os, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
PILOT = os.path.dirname(os.path.dirname(HERE))
OUT = os.path.join(HERE, "outputs")
STUDY = os.path.join(PILOT, "scale_7b", "val_rushabh", "study7b")
ACC = {"siddheshnadkarni": os.environ.get("TOK_OWN", ""), "rushabh26": os.environ["TOK_RUSHABH"]}


def log(*a):
    with open(os.path.join(HERE, "chain_finish.log"), "a") as f:
        print(time.strftime("%Y-%m-%d %H:%M:%S"), *a, file=f, flush=True)


def kg(user, *a):
    env = dict(os.environ, KAGGLE_API_TOKEN=ACC[user])
    return subprocess.run([sys.executable, "-m", "kaggle", *a], capture_output=True, text=True, env=env).stdout


def push(user, run, cap, extra=()):
    env = dict(os.environ, KAGGLE_API_TOKEN=ACC[user])
    r = subprocess.run([sys.executable, os.path.join(HERE, "build_test7b.py"), "--run", run, "--user", user,
                        "--cap", str(cap), *extra, "--push"], capture_output=True, text=True, env=env)
    log("push", run, extra, user, cap, r.returncode, (r.stdout + r.stderr).strip()[-300:])
    return r.returncode == 0


def ylog():
    p = os.path.join(HERE, "chain_yash.log")
    return open(p).read() if os.path.exists(p) else ""


todo = {"r0": True, "d3c": True}
watch = {}          # tag -> user
while todo["r0"] or todo["d3c"]:
    L = ylog()
    if todo["r0"] and "downloaded T7_R0" in L:
        todo["r0"] = False
        mk = os.path.join(OUT, "t7_r0", "missing_keys.json")
        n = len(json.load(open(mk)))
        log("T7_R0 missing keys", n)
        if n and push("siddheshnadkarni", "T7_R0", 1.85, ("--keys", mk, "--tag", "T7_R0r")):
            watch["T7_R0r"] = "siddheshnadkarni"
    if todo["d3c"] and "downloaded T7_D3c" in L:
        todo["d3c"] = False
        d3 = [os.path.join(OUT, f"t7_d3{p}", f"scores_T7_D3{p}.parquet") for p in "abc"]
        r = subprocess.run([sys.executable, os.path.join(PILOT, "seeing_or_reasoning", "src", "analysis.py"), "perception",
                            "--study", STUDY, "--split", "test", "--samples",
                            os.path.join(PILOT, "seeing_or_reasoning", "outputs", "test_data", "pie_test"), "--d3", *d3],
                           capture_output=True, text=True)
        log("perception", r.returncode, (r.stdout + r.stderr).strip()[-300:])
        if r.returncode == 0 and push("rushabh26", "T7_D5", 1.2):
            watch["T7_D5"] = "rushabh26"
    time.sleep(300)

while watch:
    time.sleep(600)
    for tag, user in list(watch.items()):
        slug = f"pid-vlm-7b-{tag.lower().replace('_', '-')}"
        s = kg(user, "kernels", "status", f"{user}/{slug}").lower()
        if any(w in s for w in ("complete", "error", "cancel")):
            d = os.path.join(OUT, tag.lower())
            os.makedirs(d, exist_ok=True)
            kg(user, "kernels", "output", f"{user}/{slug}", "-p", d)
            log(tag, s.strip()[-40:], "downloaded", sorted(os.listdir(d)))
            del watch[tag]
log("chain finished")
