"""Builds the Kaggle notebook for the responsiveness-vs-stochasticity diagnostic.   python build_notebook.py --out PATH"""
import argparse
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
PILOT = os.path.join(os.path.dirname(HERE), "pilot_kaggle", "src")
SRC = os.path.join(HERE, "src")
FILES = [(PILOT, m) for m in ("reactgrid.py", "models.py", "train.py")] + [(SRC, m) for m in ("rs_env.py", "diag_run.py", "diag_pipeline.py", "diag_analyze.py")]


def md(t):
    return {"cell_type": "markdown", "metadata": {}, "source": t.strip("\n").splitlines(keepends=True)}


def code(t):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": t.strip("\n").splitlines(keepends=True)}


def build():
    with open(os.path.join(HERE, "config", "frozen_config.json"), encoding="utf-8") as f:
        cfg_text = f.read()
    c = [md("""
# Responsiveness vs stochasticity in world models (diagnostic)
Frozen protocol: see `EXPERIMENT_PLAN.md`, `METRICS.md`. ReactGrid-RS (2x3 design), RF-JEPA, CF-JEPA+a, CF-JEPA, LeWM (token), RF-shared; 3 seeds; plus an exploration sweep with matched episode counts.
""")]
    c.append(code("""
import os, sys, json, time, hashlib, subprocess
WORK = "/kaggle/working"; SRC = f"{WORK}/src"; OUT = f"{WORK}/diag"; DATA = "/tmp/rs_data"
os.makedirs(SRC, exist_ok=True); os.makedirs(OUT, exist_ok=True)
T0 = time.time(); BUDGET_H = 10.0
print(subprocess.run(["nvidia-smi", "--query-gpu=index,name", "--format=csv"], capture_output=True, text=True).stdout, os.cpu_count())
"""))
    for d, m in FILES:
        with open(os.path.join(d, m), encoding="utf-8") as f:
            c.append(code(f"%%writefile /kaggle/working/src/{m}\n" + f.read()))
    c.append(code(f"""
sys.path.insert(0, SRC)
import numpy as np, pandas as pd, torch
import diag_pipeline as P
CFG_TEXT = {cfg_text!r}
open(f"{{OUT}}/frozen_config.json", "w").write(CFG_TEXT)
CFG = json.loads(CFG_TEXT)
print("frozen_config sha256", hashlib.sha256(CFG_TEXT.encode()).hexdigest())
P.generate_all(DATA, CFG, workers=4)
V = P.validate(DATA, CFG)
json.dump(V, open(f"{{OUT}}/validation.json", "w"), indent=1); print(json.dumps(V, indent=1))
assert V["passed"], "precondition V failed; no confirmatory conclusion can be drawn"
for s in CFG["seeds"]: P.gt_mlp(DATA, CFG, OUT, s, "cuda:0")
print("data + V + GT-MLP", (time.time() - T0) / 60, "min")
"""))
    c.append(md("## Train every model and evaluate on the common held-out states"))
    c.append(code("""
jobs = P.job_list(CFG); print(len(jobs), "runs")
fails = P.run_jobs(DATA, OUT, f"{OUT}/frozen_config.json", jobs, torch.cuda.device_count(), T0 + BUDGET_H * 3600)
print("failed workers:", fails, "| runs finished:", len(os.listdir(f"{OUT}/runs")) - 3, "/", len(jobs), "|", (time.time() - T0) / 3600, "h")
"""))
    c.append(md("## Confirmatory and exploratory analysis"))
    c.append(code("""
r = subprocess.run([sys.executable, f"{SRC}/diag_analyze.py", "--data", DATA, "--out", OUT, "--cfg", f"{OUT}/frozen_config.json"], capture_output=True, text=True, cwd=SRC)
print(r.stdout[-1500:]); print(r.stderr[-2500:]); assert r.returncode == 0
for f in ("tables_by_category.csv", "confirmatory_tests.csv", "t5_exploration.csv", "stayput_reference.csv", "exploratory_factual_vs_counterfactual.csv", "exploratory_run_level.csv", "exploratory_U_regression.csv", "exploratory_plan_selection.csv", "exploratory_scores_by_category.csv"):
    print("--", f); print(pd.read_csv(f"{OUT}/{f}").round(3).to_string())
print(json.dumps(dict(hours=(time.time() - T0) / 3600)))
"""))
    for i, x in enumerate(c):
        x["id"] = f"cell-{i:02d}"
    return {"cells": c, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    json.dump(build(), open(a.out, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print("wrote", a.out)
