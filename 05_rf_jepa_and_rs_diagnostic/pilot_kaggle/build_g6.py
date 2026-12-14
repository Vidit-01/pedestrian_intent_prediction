"""Builds the Kaggle notebook for G6 (PushT, LeWM protocol).
python build_g6.py --lewm_repo DIR --out PATH [--smoke] [--steps N]"""
import argparse
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "src")


def md(t):
    return {"cell_type": "markdown", "metadata": {}, "source": t.strip("\n").splitlines(keepends=True)}


def code(t):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": t.strip("\n").splitlines(keepends=True)}


def build(smoke, steps, repo):
    c = [md("""
# RF-JEPA pilot, part 2: G6 (PushT, LeWM protocol)
Official LeWM dataset, planner settings and success criterion. Step 1 evaluates LeWM's released checkpoint in this harness (reproduction check, pilot.md).
Step 2 trains LeWM and RF-JEPA (two entity tokens + global, from simulator state) for 3 seeds each and compares planning success.
""")]
    c.append(code(f"""
SMOKE = {bool(smoke)}
STEPS = {steps if steps else ('200' if smoke else '20000')}
import os, sys, time, json, subprocess
WORK = "/kaggle/working"; SRC = f"{{WORK}}/src"; OUT = f"{{WORK}}/pilot_g6"; TMP = "/tmp/g6"
os.makedirs(SRC, exist_ok=True); os.makedirs(OUT, exist_ok=True); os.makedirs(TMP, exist_ok=True)
T0 = time.time()
def sh(cmd, t=7200):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=t)
    print(r.stdout[-3000:]); print(r.stderr[-1500:], flush=True)
    return r.returncode
print(subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.total", "--format=csv"], capture_output=True, text=True).stdout)
sh("pip install -q 'stable-worldmodel' pymunk shapely hdf5plugin huggingface_hub einops 'transformers>=4.50,<5' 2>&1 | tail -2")  # the official weights use the v4 ViT parameter names
sh("apt-get install -y -q zstd 2>&1 | tail -1")
"""))
    files = {"models.py": os.path.join(SRC, "models.py"), "pusht_g6.py": os.path.join(SRC, "pusht_g6.py"),
             "lewm_module.py": os.path.join(repo, "module.py"), "lewm_jepa.py": os.path.join(repo, "jepa.py")}
    for name, p in files.items():
        with open(p, encoding="utf-8") as f:
            c.append(code(f"%%writefile /kaggle/working/src/{name}\n" + f.read()))
    c.append(code(f"""
sys.path.insert(0, SRC)
import numpy as np, pandas as pd
CFG = dict(smoke=SMOKE, n_episodes={30 if smoke else 3500}, n_eval={4 if smoke else 50}, goal_offset=25, eval_budget=50, horizon=5, receding=5, cem_samples=300, cem_iters=30, cem_topk=30, seed=42,
           steps=STEPS, lr=1e-4, seeds=[0] if SMOKE else [0, 1, 2], published_lewm_success=96.0, thresholds={{"non_inferiority_points": 5, "repro_tolerance_points": 5}})
json.dump(CFG, open(f"{{OUT}}/g6_config.json", "w"), indent=1); print(CFG)
from huggingface_hub import hf_hub_download
zp = hf_hub_download("quentinll/lewm-pusht", "pusht_expert_train.h5.zst", repo_type="dataset", local_dir=f"{{TMP}}/d")
if not os.path.exists(f"{{TMP}}/d/pusht_expert_train.h5"):
    assert sh(f"zstd -d -f {{zp}} -o {{TMP}}/d/pusht_expert_train.h5", 3000) == 0
OFFICIAL = hf_hub_download("quentinll/lewm-pusht", "weights.pt", local_dir=f"{{TMP}}/m")
print((time.time() - T0) / 60, "min")
"""))
    c.append(md("## Prepare data and the official 50-episode evaluation set"))
    c.append(code("""
BASE = [sys.executable, "-u", f"{SRC}/pusht_g6.py"]
COMMON = ["--work", TMP, "--out", OUT, "--cfg", f"{OUT}/g6_config.json"]
def run(mode, extra):
    r = subprocess.run(BASE + [mode] + COMMON + extra, capture_output=True, text=True, cwd=SRC)
    print(r.stdout[-5000:]); print(r.stderr[-3000:], flush=True)
    assert r.returncode == 0
run("prep", ["--h5", f"{TMP}/d/pusht_expert_train.h5"])
print((time.time() - T0) / 60, "min")
"""))
    c.append(md("## Reproduction check: official LeWM weights in this harness"))
    c.append(code("""
run("eval", ["--jobs", f"official={OFFICIAL}", "--gpu", "0"])
r = np.load(f"{OUT}/eval_official_weights.npz")
official = float(r["success"].mean() * 100)
print("official LeWM success", official, "% (published", CFG["published_lewm_success"], ")", "planning", float(r["plan_sec_per_step"]), "s/plan")
"""))
    c.append(md("## Train LeWM and RF-JEPA (same data and step budget), 3 seeds each, one model per GPU"))
    c.append(code("""
procs = []
for g, k in enumerate(("lewm", "rf")):
    js = ",".join(f"{k}:{s}" for s in CFG["seeds"])
    lf = open(f"{OUT}/train_{k}.log", "w")
    procs.append((subprocess.Popen(BASE + ["train"] + COMMON + ["--jobs", js, "--gpu", str(g)], stdout=lf, stderr=subprocess.STDOUT, cwd=SRC), lf, k))
t = time.time()
while any(p.poll() is None for p, _, _ in procs):
    time.sleep(120)
    for _, _, k in procs:
        tail = open(f"{OUT}/train_{k}.log").read().strip().splitlines()[-1:]
        if tail: print(f"[{k} {(time.time()-t)/60:.0f}m] {tail[0][:150]}", flush=True)
for p, lf, k in procs:
    lf.close()
    assert p.returncode == 0, open(f"{OUT}/train_{k}.log").read()[-3000:]
print("trained", (time.time() - T0) / 3600, "h")
"""))
    c.append(md("## Planning evaluation and G6"))
    c.append(code("""
procs = []
for g, k in enumerate(("lewm", "rf")):
    js = ",".join(f"{k}={OUT}/g6_{k}_seed{s}.pt" for s in CFG["seeds"])
    lf = open(f"{OUT}/eval_{k}.log", "w")
    procs.append((subprocess.Popen(BASE + ["eval"] + COMMON + ["--jobs", js, "--gpu", str(g)], stdout=lf, stderr=subprocess.STDOUT, cwd=SRC), lf, k))
for p, lf, k in procs:
    p.wait(); lf.close()
    print(open(f"{OUT}/eval_{k}.log").read()[-1500:]); assert p.returncode == 0
import torch
def load(k): return [np.load(f"{OUT}/eval_{k}_g6_{k}_seed{s}.npz") for s in CFG["seeds"]]
lewm, rf = load("lewm"), load("rf")
L, Rf = np.mean([x["success"] for x in lewm], 0), np.mean([x["success"] for x in rf], 0)
rng = np.random.default_rng(0)
idx = rng.integers(0, len(L), (2000, len(L)))
diff = (Rf[idx].mean(1) - L[idx].mean(1)) * 100
extras = [torch.load(f"{OUT}/g6_rf_seed{s}.pt", map_location="cpu", weights_only=False)["extra"] for s in CFG["seeds"]]
rows = [dict(model="LeWM (official weights, 224 px)", success=official, seeds=1, plan_sec=float(r["plan_sec_per_step"]), params=int(r["params"]))]
for name, x in (("LeWM (trained here, 112 px)", lewm), ("RF-JEPA (trained here, 112 px)", rf)):
    rows.append(dict(model=name, success=float(np.mean([v["success"].mean() for v in x]) * 100), seeds=len(x), per_seed=str([round(float(v["success"].mean()) * 100, 1) for v in x]), plan_sec=float(np.mean([v["plan_sec_per_step"] for v in x])), params=int(x[0]["params"])))
df = pd.DataFrame(rows); df.to_csv(f"{OUT}/g6_pusht.csv", index=False); display(df)
delta = float((Rf.mean() - L.mean()) * 100); ci = (float(np.quantile(diff, .025)), float(np.quantile(diff, .975)))
repro_gap = official - CFG["published_lewm_success"]
th = CFG["thresholds"]
trained_lewm_gap = float(L.mean() * 100) - official
G6 = dict(pass_=bool(delta >= -th["non_inferiority_points"] and abs(repro_gap) <= th["repro_tolerance_points"]), noninferior_vs_trained_lewm=bool(delta >= -th["non_inferiority_points"]),
          diff_rf_minus_lewm_points=delta, ci=ci, repro_ok=bool(abs(repro_gap) <= th["repro_tolerance_points"]), official_success=official, published=CFG["published_lewm_success"], repro_gap_points=repro_gap,
          trained_lewm_success=float(L.mean() * 100), trained_rf_success=float(Rf.mean() * 100), trained_lewm_minus_official_points=trained_lewm_gap,
          tblock_reactivity=extras, hours=(time.time() - T0) / 3600, smoke=SMOKE)
json.dump(G6, open(f"{OUT}/gate_g6.json", "w"), indent=1, default=float); print(json.dumps(G6, indent=1, default=float))
"""))
    for i, x in enumerate(c):
        x["id"] = f"cell-{i:02d}"
    return {"cells": c, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--steps", type=int, default=0)
    ap.add_argument("--lewm_repo", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    json.dump(build(a.smoke, a.steps, a.lewm_repo), open(a.out, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print("wrote", a.out)
