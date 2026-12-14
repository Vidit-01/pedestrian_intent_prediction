"""Builds the G1 debugging notebook (horizon check, pilot.md §3): retrains M-full and M-K1 with H = 6
(idea.md's default horizon) on the cached features of the finished pilot run, then runs debug_g1.py."""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "src")
MODULES = ["common.py", "pie_data.py", "extract.py", "lia.py", "gates.py", "pipeline.py", "debug_g1.py"]


def code(t):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": t.strip("\n").splitlines(keepends=True)}


def md(t):
    return {"cell_type": "markdown", "metadata": {}, "source": t.strip("\n").splitlines(keepends=True)}


cells = [md("""
# LIA-JEPA pilot: G1 debugging pass (horizon)
pilot.md §3 allows one debugging pass of 2–3 hours (target EMA, collapse, horizon) after a G1 failure. This notebook retrains
M-full and M-K1 with **H = 6** (idea.md's default; the pilot used H = 4) on the cached V-JEPA features of the finished pilot run,
then runs the G1 diagnostics. Gate thresholds are unchanged.
""")]
cells.append(code("""
import os, sys, glob, json, shutil, subprocess, time
WORK = "/kaggle/working"; SRC = f"{WORK}/src"; os.makedirs(SRC, exist_ok=True)
RUN = os.path.dirname(sorted(glob.glob("/kaggle/input/**/pilot/feats_vjepa21L.npy", recursive=True), key=len)[0])
print("pilot run outputs:", RUN)
"""))
for m in MODULES:
    with open(os.path.join(SRC, m), encoding="utf-8") as f:
        cells.append(code(f"%%writefile /kaggle/working/src/{m}\n" + f.read()))
cells.append(code("""
sys.path.insert(0, SRC)
import numpy as np, pandas as pd, pickle, torch
import pipeline as PL
H6 = f"{WORK}/h6"; os.makedirs(H6, exist_ok=True)
for f in ("feats_vjepa21L.npy", "seg_boxes_stab.npy", "seg_done.npy", "segments.parquet", "seg_boxes_raw.npy"):
    if not os.path.exists(f"{H6}/{f}"):
        os.symlink(f"{RUN}/{f}", f"{H6}/{f}")
cfg = json.load(open(f"{RUN}/pilot_config.json"))
cfg["H"] = 6; cfg["variants"] = ["full", "K1"]
json.dump(cfg, open(f"{H6}/pilot_config.json", "w"), indent=1)
segs = pd.read_parquet(f"{RUN}/segments.parquet")
D = pickle.load(open(f"{RUN}/data.pkl", "rb"))
gps_res = {"shift_applied": 0}  # the pilot run measured no consistent GPS lag (shift 0)
ARR, SEQ = PL.build_side(H6, segs, D["gps"], cfg, gps_res["shift_applied"])
t = time.time(); PL.run_stage1(H6, cfg, torch.cuda.device_count()); print(f"Stage 1 (H=6) {(time.time()-t)/60:.1f} min")
display(PL.stage1_summary(H6, cfg).round(4))
"""))
cells.append(code("""
r = subprocess.run([sys.executable, "-u", f"{SRC}/debug_g1.py", "--out", H6], capture_output=True, text=True, cwd=SRC)
print(r.stdout[-20000:]); print(r.stderr[-3000:])
"""))
cells.append(code("""
for f in ("feats_vjepa21L.npy", "seg_boxes_stab.npy", "seg_done.npy", "segments.parquet", "seg_boxes_raw.npy", "side.npz"):
    p = f"{H6}/{f}"
    if os.path.islink(p) or f == "side.npz": os.remove(p)
print(sorted(os.listdir(H6)))
"""))
for i, c in enumerate(cells):
    c["id"] = f"cell-{i:02d}"
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 5}
out = os.path.join(os.path.dirname(HERE), "lia_jepa_pilot_debug_g1.ipynb")
json.dump(nb, open(out, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print("wrote", out)
