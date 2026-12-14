"""Seed-level results, paired clip-bootstrap contrasts, decision (prereg section 5).
  python temporal_order/src/analysis.py [--box]"""
import json, os, sys
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *

BOX = "--box" in sys.argv
tag = "_box" if BOX else ""
S = np.load(os.path.join(RES, f"scores{tag}.npz"), allow_pickle=True)
y, clip, walk = S["y"], S["clip"], S["walking"].astype(bool)
uc = np.unique(clip); idx_by = {c: np.where(clip == c)[0] for c in uc}
NB = 2000


def auc(yy, p):
    return roc_auc_score(yy, p) if 0 < yy.sum() < len(yy) else np.nan


def contrast(a, b, ds, mask=None):
    """mean over seeds of AUC(a)-AUC(b), clips resampled jointly across methods and seeds."""
    P = {m: [S[f"{m}|{s}|{ds}"] for s in SEEDS] for m in (a, b)}
    base = np.ones(len(y), bool) if mask is None else mask
    def stat(ix):
        ix = ix[base[ix]]
        d = [auc(y[ix], P[a][k][ix]) - auc(y[ix], P[b][k][ix]) for k in range(len(SEEDS))]
        return np.mean(d), d
    est, per = stat(np.arange(len(y)))
    rng = np.random.default_rng(0); bs = []
    for _ in range(NB):
        ix = np.concatenate([idx_by[c] for c in rng.choice(uc, len(uc))])
        v = stat(ix)[0]
        if not np.isnan(v): bs.append(v)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return dict(a=a, b=b, set=ds, mean_diff=float(est), ci_lo=float(lo), ci_hi=float(hi), n_boot=len(bs),
                per_seed=[float(x) for x in per], n_tracks=int(base.sum()))


res = {"contrasts": []}
pairs = [("ordered", "pooled")] if BOX else [("ordered", "pooled"), ("ordered", "shuffled"), ("shuffled", "pooled")]
for ds in ("pm", "std"):
    for a, b in pairs:
        res["contrasts"].append(contrast(a, b, ds))
arms = ("pooled", "ordered") if BOX else ("pooled", "ordered", "shuffled")
res["arm_auc"] = {ds: {a: [float(roc_auc_score(y, S[f"{a}|{s}|{ds}"])) for s in SEEDS] for a in arms} for ds in ("pm", "std")}
# descriptive: annotated walkers (only if both classes have >= 15 tracks)
if not BOX:
    w = {"n_tracks": int(walk.sum()), "n_clips": int(len(np.unique(clip[walk]))),
         "pos": int(y[walk].sum()), "neg": int((1 - y[walk]).sum())}
    if min(w["pos"], w["neg"]) >= 15:
        w["contrasts"] = [contrast(a, b, ds, walk) for ds in ("pm", "std") for a, b in pairs[:2]]
        w["arm_auc"] = {ds: {a: [float(auc(y[walk], S[f"{a}|{s}|{ds}"][walk])) for s in SEEDS] for a in arms} for ds in ("pm", "std")}
    res["walkers"] = w
for c in res["contrasts"]:
    print(f"{c['set']:3s} {c['a']:8s}-{c['b']:8s} {c['mean_diff']:+.4f} [{c['ci_lo']:+.4f},{c['ci_hi']:+.4f}] seeds {np.round(c['per_seed'],3)}")
if BOX: pass
else:
    pm = {(c["a"], c["b"]): c for c in res["contrasts"] if c["set"] == "pm"}
    c1, c2 = pm[("ordered", "pooled")], pm[("ordered", "shuffled")]
    res["gate"] = dict(c1_pass=bool(c1["mean_diff"] >= 0.03 and c1["ci_lo"] > 0), c2_pass=bool(c2["mean_diff"] >= 0.01 and c2["ci_lo"] > 0))
    print("gate", res["gate"])
json.dump(res, open(os.path.join(RES, f"analysis{tag}.json"), "w"), indent=1)
