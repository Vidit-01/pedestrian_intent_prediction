"""Delta_walking with paired clip-cluster bootstrap, walking-score quality, walker subgroup, diagnostics (prereg section 5-6)."""
import json, os, sys
import numpy as np
from sklearn.metrics import roc_auc_score, brier_score_loss
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tgcommon import *

S = dict(np.load(os.path.join(RES, "scores.npz"), allow_pickle=True)); y, clip = S["y"], S["clip"]
uc = np.unique(clip); idx = {c: np.where(clip == c)[0] for c in uc}; NB = 2000
def auc(yy, p): return roc_auc_score(yy, p) if 0 < yy.sum() < len(yy) else np.nan

def contrast(a, b, ds, mask=None):
    A = [S[f"{a}|{s}|{ds}"] for s in SEEDS]; B = [S[f"{b}|{s}|{ds}"] for s in SEEDS]
    base = np.ones(len(y), bool) if mask is None else mask
    def st(ix):
        ix = ix[base[ix]]; d = [auc(y[ix], A[k][ix]) - auc(y[ix], B[k][ix]) for k in range(len(SEEDS))]; return float(np.mean(d)), d
    est, per = st(np.arange(len(y))); rng = np.random.default_rng(0); bs = []
    for _ in range(NB):
        v = st(np.concatenate([idx[c] for c in rng.choice(uc, len(uc))]))[0]
        if not np.isnan(v): bs.append(v)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return dict(a=a, b=b, set=ds, mean_diff=est, ci_lo=float(lo), ci_hi=float(hi), per_seed=[float(x) for x in per], n_tracks=int(base.sum()), n_clips=int(len(np.unique(clip[base]))), n_boot=len(bs))

R = dict(contrasts=[contrast(a, b, ds) for ds in ("pm", "std") for a, b in (("augmented", "baseline"), ("oracle", "baseline"))])
R["arm_auc"] = {ds: {a: [float(roc_auc_score(y, S[f"{a}|{s}|{ds}"])) for s in SEEDS] for a in ("baseline", "augmented", "oracle")} for ds in ("pm", "std")}
# walking-score quality on the evaluated windows (against the window-correct walking labels)
q = {}
for ds, lab in (("pm", S["wtrue_pm"]), ("std", S["wtrue_std"])):
    s = S[f"walk_{ds}"]; p = 1 / (1 + np.exp(-s))      # s is standardised; AUC is invariant, Brier uses the calibrated scale via stored decision below
    q[ds] = dict(walking_auc=float(roc_auc_score(lab, s)), n_pos=int(lab.sum()), n=len(lab),
                 cue_only_crossing_auc=float(roc_auc_score(y, s)))
    ch = S["changed"].astype(bool)
    for nm, m in (("changed", ch), ("unchanged", ~ch)):
        if 0 < lab[m].sum() < m.sum(): q[ds][f"walking_auc_{nm}"] = float(roc_auc_score(lab[m], s[m])); q[ds][f"n_{nm}"] = int(m.sum())
R["walking_quality"] = q
# walkers (PM-window walking annotation, subgroup selection only)
wk = S["wtrue_pm"].astype(bool)
w = dict(n_tracks=int(wk.sum()), n_clips=int(len(np.unique(clip[wk]))), pos=int(y[wk].sum()), neg=int((1 - y[wk]).sum()))
if min(w["pos"], w["neg"]) >= 15:
    w["contrast_pm"] = contrast("augmented", "baseline", "pm", wk)
    w["arm_auc_pm"] = {a: [float(auc(y[wk], S[f"{a}|{s}|pm"][wk])) for s in SEEDS] for a in ("baseline", "augmented")}
R["walkers_pm"] = w
c = [x for x in R["contrasts"] if x["set"] == "pm" and x["a"] == "augmented"][0]
R["gate"] = dict(delta=c["mean_diff"], ci_lo=c["ci_lo"], pass_=bool(c["mean_diff"] >= 0.03 and c["ci_lo"] > 0))
for x in R["contrasts"]: print(f"{x['set']:3s} {x['a']:9s}-{x['b']:8s} {x['mean_diff']:+.4f} [{x['ci_lo']:+.4f},{x['ci_hi']:+.4f}] {np.round(x['per_seed'],3)}")
print(json.dumps(R["walking_quality"], indent=0)); print("walkers", json.dumps(w)[:400]); print("gate", R["gate"])
json.dump(R, open(os.path.join(RES, "analysis.json"), "w"), indent=1)
