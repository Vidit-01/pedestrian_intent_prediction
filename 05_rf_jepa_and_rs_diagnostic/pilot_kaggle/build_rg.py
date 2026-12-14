"""Builds the Kaggle notebook for the ReactGrid part of the RF-JEPA pilot (gates G1-G5).
python build_rg.py [--smoke] [--steps N] [--out PATH]"""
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


def build(smoke, steps, mid=False):
    c = [md("""
# RF-JEPA pilot, part 1: ReactGrid (gates G1-G5)
Implements `Sukuna/pilot.md` Steps 0-5 on Kaggle 2x T4: ReactGrid + unit tests, data, P0 sanity check, training
of all models (rf, cfa, lewm, cf, rf_shared, rf_exo, oracle; 3 seeds; plus sigma sweep, look-alike, all-exo/all-reactive) and gates G1-G5.
G6 (PushT) runs in part 2. Thresholds are written to `pilot_config.json` and hashed before any model is trained.
""")]
    c.append(code(f"""
SMOKE = {bool(smoke)}
STEPS = {steps if steps else 'None'}   # training steps per model (fixed for every model)
MID = {bool(mid)}   # learning-check run: 200 episodes, rf/cfa/lewm only (NOT pilot results)
BUDGET_H = {1.0 if smoke else 10.5}     # no new training run starts after this many hours
import os, sys, time, json, subprocess
WORK = "/kaggle/working"; SRC = f"{{WORK}}/src"; OUT = f"{{WORK}}/pilot"; DATA = "/tmp/sk_data"
os.makedirs(SRC, exist_ok=True); os.makedirs(OUT, exist_ok=True)
T0 = time.time()
print(subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.total", "--format=csv"], capture_output=True, text=True).stdout, "CPUs", os.cpu_count())
"""))
    for m in MODULES:
        with open(os.path.join(SRC, m), encoding="utf-8") as f:
            c.append(code(f"%%writefile /kaggle/working/src/{m}\n" + f.read()))
    c.append(code("""
sys.path.insert(0, SRC)
import numpy as np, pandas as pd, torch
import reactgrid as R, pipeline_rg as P, gates_rg as G, models as MD
OV = dict(n_episodes=200, n_extra=30, n_graded=20, cf_states=100, train=dict(batch=64, probe_batches=20), n_boot=300, p0_steps=2000) if MID else (None if SMOKE else dict(train=dict(steps_global=6000)))
CFG, CFG_HASH = P.make_config(OUT, SMOKE, STEPS, OV)
print("pilot_config.json sha256", CFG_HASH); print(json.dumps(CFG["thresholds"]), CFG["train"])
"""))
    c.append(md("## Step 1: ReactGrid unit tests (reactivity MI, yielder logistic, counterfactual reset) and data generation"))
    c.append(code("""
UT = P.unit_tests(OUT)
print(json.dumps({k: v for k, v in UT.items() if k != "yielder_logistic"}), UT["yielder_logistic"]["max_abs_gap"], UT["yielder_logistic"]["corr"])
assert UT["pass"], "ReactGrid unit tests failed"
P.generate_all(DATA, CFG, workers=os.cpu_count())
print({f: round(os.path.getsize(f"{DATA}/{f}") / 1e9, 2) for f in sorted(os.listdir(DATA))}, (time.time() - T0) / 60, "min")
"""))
    c.append(md("## Speed check: seconds per training step at full batch on a T4"))
    c.append(code("""
B = 64; dev = "cuda:0"
b = dict(frames=torch.randint(0, 255, (B, 16, 64, 64, 3), dtype=torch.uint8, device=dev), pos=torch.rand(B, 16, 7, 2, device=dev) * 50 + 5,
         act=torch.rand(B, 16, 2, device=dev) * 2 - 1, types=torch.randint(0, 4, (B, 6), device=dev))
SPEED = {}
for k in ("rf", "lewm", "cfa"):
    m = MD.build(k).to(dev); opt = torch.optim.AdamW(m.parameters(), 3e-4); sc = torch.amp.GradScaler("cuda")
    for i in range(25):
        if i == 5: t = time.time()
        with torch.autocast("cuda", dtype=torch.float16): l, _ = m.loss(b)
        opt.zero_grad(set_to_none=True); sc.scale(l).backward(); sc.step(opt); sc.update()
    torch.cuda.synchronize(); SPEED[k] = (time.time() - t) / 20
    print(k, f"{SPEED[k]:.3f} s/step", f"mem {torch.cuda.max_memory_allocated()/1e9:.1f} GB", MD.param_count(m) / 1e6, "M params")
    del m, opt; torch.cuda.empty_cache()
"""))
    c.append(md("## Step 3: P0 sanity check (ground-truth-state MLP with entity types)"))
    c.append(code("""
R_ = G.Results(OUT, DATA, CFG)
display(G.p0_sanity(DATA, R_.load_cf("mixed"), CFG, OUT).round(3))
"""))
    c.append(md("## Days 2-3: train every model (fixed step count per model, gate-critical runs first)"))
    c.append(code("""
jobs = ["rf:mixed:0", "cfa:mixed:0", "lewm:mixed:0", "oracle:mixed:0"] if MID else P.job_list(CFG)
print(len(jobs), "training runs")
fails = P.run_jobs(DATA, OUT, f"{OUT}/pilot_config.json", jobs, torch.cuda.device_count(), T0 + BUDGET_H * 3600)
if MID:
    for g in range(2): print(open(f"{OUT}/train_gpu{g}.log").read()[-2500:])
print("failed workers:", fails, "| runs finished:", len(os.listdir(f"{OUT}/runs")), "/", len(jobs), "|", (time.time() - T0) / 3600, "h")
"""))
    c.append(md("## Days 4-5: gates G1-G5"))
    c.append(code("""
R_ = G.Results(OUT, DATA, CFG)
GATES = {}
g1, df = G.gate_g1(R_, OUT); GATES["G1"] = g1; print("G1", g1); display(df.round(3))
g2, df = G.gate_g2(R_, OUT); GATES["G2"] = g2; print("G2", g2); display(df.round(3))
g3, df = G.gate_g3(R_, OUT); GATES["G3"] = g3; print("G3", g3); display(df.round(3))
g4, df, sp = G.gate_g4(R_, OUT); GATES["G4"] = g4; print("G4", g4); display(df.round(3)); display(sp.round(3))
g5, df, lk = G.gate_g5(R_, OUT); GATES["G5"] = g5; print("G5", g5); display(df.round(3)); display(lk.round(3))
GATES["meta"] = dict(cfg_hash=CFG_HASH, hours=(time.time() - T0) / 3600, n_runs=len(os.listdir(f"{OUT}/runs")), n_jobs=len(P.job_list(CFG)), speed=SPEED, smoke=SMOKE)
json.dump(GATES, open(f"{OUT}/gates_g1_g5.json", "w"), indent=1, default=lambda o: float(o) if hasattr(o, "__float__") else str(o))
print(json.dumps(GATES["meta"]))
"""))
    for i, x in enumerate(c):
        x["id"] = f"cell-{i:02d}"
    return {"cells": c, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--steps", type=int, default=0)
    ap.add_argument("--mid", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    json.dump(build(a.smoke, a.steps, a.mid), open(a.out, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print("wrote", a.out)
