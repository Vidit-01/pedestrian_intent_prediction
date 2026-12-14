"""Hyper-parameter and source selection, TRAIN and VAL only (prereg section 4). Box-only arm selected once (reused for every checkpoint).
  python matched_timing_audit/src/select_sources.py"""
import json, os, sys, time
import numpy as np, pandas as pd, torch
from joblib import Parallel, delayed
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tmcommon import *
from readout import *
FILE = os.path.join(CACHE, "feat_trainval.npz")
with np.load(FILE) as z: assert not any(k.startswith(("test__", "pm__")) for k in z.files)
ELIG = json.load(open(os.path.join(RES, "feature_build.json")))["eligible"]
def D(src):
    keys = ["train__seq", "train__y", "val__seq", "val__y"] + ([] if src == "box" else [f"{sp}__{v}__{src}" for sp in ("train", "val") for v in ("person", "scene")])
    with np.load(FILE) as z: return {k: z[k] for k in keys}
def job(src, ci, seed):
    d = D(src); t = time.time(); mu = d["train__seq"].reshape(-1, 6).mean(0); sd = d["train__seq"].reshape(-1, 6).std(0) + 1e-8
    f = (lambda sp: make_input(d[f"{sp}__seq"], mu, sd)) if src == "box" else (lambda sp: make_input(d[f"{sp}__seq"], mu, sd, d[f"{sp}__person__{src}"], d[f"{sp}__scene__{src}"]))
    m, a, ep = train(f("train"), d["train__y"], f("val"), d["val__y"], GRID[ci], seed)
    return dict(source=src, cfg=ci, seed=seed, val_auc=a, epoch=ep, sec=time.time() - t)
BOXRUN = TAG == "q3b"      # box-only arm is selected once (on Qwen-3B) and reused for every checkpoint
jobs = [(s, c, sd) for s in (["box"] if BOXRUN else []) + ELIG for c in range(len(GRID)) for sd in SEEDS]
print(len(jobs), "runs, params", n_params(), flush=True)
df = pd.DataFrame(Parallel(n_jobs=2, verbose=5)(delayed(job)(*j) for j in jobs)); df.to_csv(os.path.join(RES, "selection_grid.csv"), index=False)
g = df.groupby(["source", "cfg"]).val_auc.mean().reset_index(); best = g.loc[g.groupby("source").val_auc.idxmax()].set_index("source")
vis = best.drop(index="box").val_auc if BOXRUN else best.val_auc; win = max(ELIG, key=lambda s: (round(vis[s], 12), -ELIG.index(s)))
Q3 = json.load(open(os.path.join(Q3B_RES, "selection.json")))
out = dict(n_params=n_params(), grid=GRID, seeds=SEEDS, box_cfg=int(best.loc["box", "cfg"]) if BOXRUN else Q3["box_cfg"], box_val=float(best.loc["box", "val_auc"]) if BOXRUN else Q3["box_val"],
           vision_by_source={s: dict(cfg=int(best.loc[s, "cfg"]), val=float(best.loc[s, "val_auc"])) for s in ELIG}, qwen3b_source=win, qwen3b_cfg=int(best.loc[win, "cfg"]), qwen3b_val=float(best.loc[win, "val_auc"]), tag=TAG)
json.dump(out, open(os.path.join(RES, "selection.json"), "w"), indent=1); print(json.dumps(out, indent=1))
