"""Builds the follow-up notebook that re-tests G1 on the published-form (global-latent) LeWM and CF-JEPA.
python build_g1_global.py --out PATH"""
import argparse
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "src")
MODULES = ["reactgrid.py", "models.py", "train.py", "gates_rg.py", "pipeline_rg.py"]


def md(t):
    return {"cell_type": "markdown", "metadata": {}, "source": t.strip("\n").splitlines(keepends=True)}


def code(t):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": t.strip("\n").splitlines(keepends=True)}


def build():
    c = [md("""
# RF-JEPA pilot: G1 follow-up on the published-form baselines
The main pilot's G1 used token-level adaptations of LeWM and CF-JEPA; its global-latent references never learned entity positions.
This notebook retrains the global-latent LeWM and CF-JEPA for 5x longer on the same data and applies the **same G1 thresholds** (ratio >= 1.5 and CI above 1 for both).
**Validity rule, fixed before running:** a linear probe on true test latents must reach <= 6 px mean error. If seed 0 of either model fails it, seeds 1-2 are skipped and G1 stays unanswered for the published form.
""")]
    c.append(code("""
VALID_PX = 6.0
STEPS_GLOBAL = 30000
import os, sys, time, json
WORK = "/kaggle/working"; SRC = f"{WORK}/src"; OUT = f"{WORK}/pilot_g1"; DATA = "/tmp/sk_data"
os.makedirs(SRC, exist_ok=True); os.makedirs(OUT, exist_ok=True); os.makedirs(DATA, exist_ok=True)
T0 = time.time()
"""))
    for m in MODULES:
        with open(os.path.join(SRC, m), encoding="utf-8") as f:
            c.append(code(f"%%writefile /kaggle/working/src/{m}\n" + f.read()))
    c.append(code("""
sys.path.insert(0, SRC)
import numpy as np, pandas as pd, torch
import pipeline_rg as P, gates_rg as G
CFG, HASH = P.make_config(OUT, False, 2400, dict(train=dict(steps_global=STEPS_GLOBAL)))
print("config sha256", HASH, CFG["thresholds"]["G1"], CFG["train"])
# the same mixed dataset as the main run (same seed and sizes)
P._gen(("mixed", "mixed", 0.3, CFG["n_episodes"], CFG["episode_len"], 100, CFG["H"], CFG["cf_states"], DATA, None))
print("data ready", (time.time() - T0) / 60, "min", torch.cuda.device_count(), "GPUs")
"""))
    c.append(md("## Seed 0 of both models, then the validity check"))
    c.append(code("""
deadline = T0 + 9.5 * 3600
fails = P.run_jobs(DATA, OUT, f"{OUT}/pilot_config.json", ["lewmg:mixed:0", "cfg:mixed:0"], torch.cuda.device_count(), deadline)
assert not fails
def probe_px(kind, seed):
    return np.load(f"{OUT}/runs/{kind}_mixed_seed{seed}.npz")["probe_test_error"]
VALID = {k: float(probe_px(k, 0).mean()) for k in ("lewmg", "cfg")}
print("linear-probe px error on true latents (seed 0):", VALID, "| valid if <=", VALID_PX)
PROCEED = all(v <= VALID_PX for v in VALID.values())
print("proceed to seeds 1-2:", PROCEED, (time.time() - T0) / 3600, "h")
"""))
    c.append(code("""
if PROCEED:
    fails = P.run_jobs(DATA, OUT, f"{OUT}/pilot_config.json", [f"{k}:mixed:{s}" for s in (1, 2) for k in ("lewmg", "cfg")], torch.cuda.device_count(), deadline)
    print("failed workers:", fails)
"""))
    c.append(md("## G1 on the published-form models"))
    c.append(code("""
CFG["seeds"] = [0, 1, 2]
R_ = G.Results(OUT, DATA, CFG)
rows = [r for r in (G.ratio_row(R_, k, "mixed") for k in ("lewmg", "cfg")) if r]
df = pd.DataFrame(rows); df.to_csv(f"{OUT}/g1_global.csv", index=False); display(df.round(3))
th = CFG["thresholds"]["G1"]["min_ratio"]
all_ok = bool(PROCEED) and len(rows) == 2 and all(r["seeds"] == 3 and r["ratio"] >= th and r["ci_lo"] > 1.0 for r in rows)
RES = dict(valid=bool(PROCEED), probe_px_seed0=VALID, valid_px=VALID_PX,
           g1_pass_published_form=(all_ok if PROCEED else None), status=("pass" if all_ok else "fail") if PROCEED else "unanswered: global latents did not learn positions",
           rows=rows, hours=(time.time() - T0) / 3600, cfg_hash=HASH)
json.dump(RES, open(f"{OUT}/gate_g1_global.json", "w"), indent=1, default=float)
print(json.dumps({k: v for k, v in RES.items() if k != "rows"}, indent=1, default=float))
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
