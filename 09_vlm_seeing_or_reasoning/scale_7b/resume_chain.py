"""Resume the 7B chains after the local session ended (S7-29). Picks up from the state on 9 Dec 21:45 IST:
  PIE:  T7_D3c running (yashdave12) -> fetch -> analysis.py perception --split test (study7b) -> push T7_D5 (rushabh26)
        T7_R0r running (siddheshnadkarni) -> fetch
  JAAD: J7a, J7b running (sumeetnadkarni) -> first end: push J7c -> all three: tune + R4 jobs -> push J7R4 -> fetch
Tokens only from env: TOK_YASH, TOK_RUSHABH, TOK_SUMEET, TOK_OWN (empty = ~/.kaggle). Polls every 10 min.
State is kept in resume_state.json, so a restart never re-pushes a run."""
import json, os, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
PILOT = os.path.dirname(HERE)
T7, J7 = os.path.join(HERE, "test7b"), os.path.join(HERE, "jaad7b")
TOK = {"yashdave12": os.environ["TOK_YASH"], "rushabh26": os.environ["TOK_RUSHABH"],
       "sumeetnadkarni": os.environ["TOK_SUMEET"], "siddheshnadkarni": os.environ.get("TOK_OWN", "")}
SP = os.path.join(HERE, "resume_state.json")
ST = json.load(open(SP)) if os.path.exists(SP) else {
    "watch": {"T7_D3c": ["yashdave12", "pid-vlm-7b-t7-d3c", "test7b/outputs/t7_d3c"],
              "T7_R0r": ["siddheshnadkarni", "pid-vlm-7b-t7-r0r", "test7b/outputs/t7_r0r"],
              "J7a": ["sumeetnadkarni", "pid-vlm-7b-jaad-j7a", "jaad7b/outputs/j7a"],
              "J7b": ["sumeetnadkarni", "pid-vlm-7b-jaad-j7b", "jaad7b/outputs/j7b"]},
    "done": [], "pushed": ["T7_D3c", "T7_R0r", "J7a", "J7b"]}


def save():
    json.dump(ST, open(SP, "w"), indent=1)


def log(*a):
    with open(os.path.join(HERE, "resume_chain.log"), "a") as f:
        print(time.strftime("%Y-%m-%d %H:%M:%S"), *a, file=f, flush=True)


def env(user):
    return dict(os.environ, KAGGLE_API_TOKEN=TOK[user])


def kg(user, *a):
    return subprocess.run([sys.executable, "-m", "kaggle", *a], capture_output=True, text=True, env=env(user)).stdout


def run(cmd, user=None):
    r = subprocess.run([sys.executable, *cmd], capture_output=True, text=True, cwd=PILOT,
                       env=env(user) if user else None)
    log("run", os.path.basename(cmd[0]), cmd[1:3], r.returncode, (r.stdout + r.stderr).strip()[-300:])
    return r.returncode == 0


def push_jaad(r):
    if r in ST["pushed"]:
        return
    if run([os.path.join(J7, "build_jaad7b.py"), "--run", r, "--user", "sumeetnadkarni", "--push"], "sumeetnadkarni"):
        ST["pushed"].append(r)
        ST["watch"][r] = ["sumeetnadkarni", f"pid-vlm-7b-jaad-{r.lower()}", f"jaad7b/outputs/{r.lower()}"]
        save()


save()
while ST["watch"]:
    for tag, (user, slug, out) in list(ST["watch"].items()):
        s = kg(user, "kernels", "status", f"{user}/{slug}").lower()
        if not any(w in s for w in ("complete", "error", "cancel")):
            continue
        d = os.path.join(HERE, out)
        os.makedirs(d, exist_ok=True)
        kg(user, "kernels", "output", f"{user}/{slug}", "-p", d)
        log(tag, s.strip()[-30:], "downloaded", sorted(os.listdir(d)))
        del ST["watch"][tag]; ST["done"].append(tag); save()
        if tag == "T7_D3c" and "T7_D5" not in ST["pushed"]:
            d3 = [os.path.join(T7, "outputs", f"t7_d3{p}", f"scores_T7_D3{p}.parquet") for p in "abc"]
            ok = run([os.path.join(PILOT, "seeing_or_reasoning", "src", "analysis.py"), "perception", "--study",
                      os.path.join(HERE, "val_rushabh", "study7b"), "--split", "test", "--samples",
                      os.path.join(PILOT, "seeing_or_reasoning", "outputs", "test_data", "pie_test"), "--d3", *d3])
            if ok and run([os.path.join(T7, "build_test7b.py"), "--run", "T7_D5", "--user", "rushabh26", "--cap", "1.2",
                           "--push"], "rushabh26"):
                ST["pushed"].append("T7_D5")
                ST["watch"]["T7_D5"] = ["rushabh26", "pid-vlm-7b-t7-d5", "test7b/outputs/t7_d5"]; save()
        if tag in ("J7a", "J7b"):
            push_jaad("J7c")
    if {"J7a", "J7b", "J7c"} <= set(ST["done"]) and "J7R4" not in ST["pushed"]:
        P = [os.path.join(J7, "outputs", r.lower(), f"scores_{r}.parquet") for r in ("J7a", "J7b", "J7c")]
        tuned = os.path.join(J7, "frozen_jaad_tuned.json")
        ok = all(os.path.exists(p) for p in P)
        ok = ok and run([os.path.join(J7, "analysis7b.py"), "tune", "--scores", P[2]])
        ok = ok and run([os.path.join(J7, "jobs7b.py"), "r4", "--split", "test", "--perc", *P, "--tuned", tuned])
        ok = ok and run([os.path.join(J7, "jobs7b.py"), "r4", "--split", "val", "--perc", *P, "--tuned", tuned])
        if ok:
            push_jaad("J7R4")
        else:
            ST["pushed"].append("J7R4_FAILED"); save(); log("R4 step failed; not pushed")
    time.sleep(600)
log("all done", ST["done"])
