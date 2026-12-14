"""Retrain selected configs (seeds 0-4) on train, early-stop on val, score standard test and PM test with the SAME weights.
Run only after results/selection.json is committed.   python matched_timing_audit/src/run_final.py"""
import json, os, sys
import numpy as np, pandas as pd, torch
from joblib import Parallel, delayed
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tmcommon import *
from readout import *
from sklearn.metrics import roc_auc_score
SEL = json.load(open(os.path.join(RES, "selection.json"))); SRCSEL = SEL["qwen3b_source"]
def job(arm, seed):
    with np.load(os.path.join(CACHE, "feat_trainval.npz")) as z: tv = {k: z[k] for k in z.files if k.endswith(("seq", "__y")) or arm == "box" or k.endswith(f"__{SRCSEL}")}
    with np.load(os.path.join(CACHE, "feat_test.npz")) as z: te = {k: z[k] for k in z.files if k.endswith(("seq", "__y", "changed")) or arm == "box" or k.endswith(f"__{SRCSEL}")}
    mu = tv["train__seq"].reshape(-1, 6).mean(0); sd = tv["train__seq"].reshape(-1, 6).std(0) + 1e-8
    cfg = GRID[SEL["box_cfg"] if arm == "box" else SEL["qwen3b_cfg"]]
    def X(d, sp): return make_input(d[f"{sp}__seq"], mu, sd) if arm == "box" else make_input(d[f"{sp}__seq"], mu, sd, d[f"{sp}__person__{SRCSEL}"], d[f"{sp}__scene__{SRCSEL}"])
    m, va, ep = train(X(tv, "train"), tv["train__y"], X(tv, "val"), tv["val__y"], cfg, seed)
    return dict(arm=arm, seed=seed, val=va, epoch=ep, std=predict(m, X(te, "test")), pm=predict(m, X(te, "pm")))
res = Parallel(n_jobs=2, verbose=5)(delayed(job)(a, s) for a in (("box", "vis") if TAG == "q3b" else ("vis",)) for s in SEEDS)
with np.load(os.path.join(CACHE, "feat_test.npz")) as z: y = z["test__y"]; pe = z["test__peds"] if "test__peds" in z.files else None
if TAG != "q3b":      # box-only predictions: the one shared Qwen-3B fit (same box sequence, zeroed visual slots, same seeds), reused
    Q3S = np.load(os.path.join(Q3B_RES, "scores.npz")); assert (Q3S["y"] == y).all()
    res = [dict(arm="box", seed=s, val=float("nan"), epoch=-1, std=Q3S[f"box__{s}__std"], pm=Q3S[f"box__{s}__pm"]) for s in SEEDS] + res
np.savez_compressed(os.path.join(RES, "scores.npz"), y=y, **{f"{r['arm']}__{r['seed']}__{p}": r[p] for r in res for p in ("std", "pm")})
rows = [dict(arm=r["arm"], seed=r["seed"], val_auc=r["val"], epoch=r["epoch"], std_auc=roc_auc_score(y, r["std"]), pm_auc=roc_auc_score(y, r["pm"])) for r in res]
pd.DataFrame(rows).to_csv(os.path.join(RES, "seed_aucs.csv"), index=False); print(pd.DataFrame(rows).to_string())
