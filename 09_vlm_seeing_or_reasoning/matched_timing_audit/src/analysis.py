"""Paired clip-cluster bootstrap of the matched-timing contrasts (Qwen-3B). 2000 reps, default_rng(0), percentile 95% CI.
Contrasts are means over seeds 0-4 of paired AUC differences; the same resampled clips are used for every arm, seed and protocol."""
import json, os, sys
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tmcommon import RES, CACHE, SEEDS
S = np.load(os.path.join(RES, "scores.npz")); y = S["y"]
with np.load(os.path.join(CACHE, "feat_test.npz")) as z: peds = z["test__peds"]; clip = z["test__clip"]; chg = z["pm__changed"]
sc = {(a, p): np.stack([S[f"{a}__{s}__{p}"] for s in SEEDS]) for a in ("box", "vis") for p in ("std", "pm")}   # [5, N]
def auc(idx, a, p): return np.mean([roc_auc_score(y[idx], sc[(a, p)][k][idx]) for k in range(len(SEEDS))])
def stats(idx):
    b = {(a, p): auc(idx, a, p) for a in ("box", "vis") for p in ("std", "pm")}
    return dict(pm_gain=b["vis", "pm"] - b["box", "pm"], std_gain=b["vis", "std"] - b["box", "std"],
                gain_change=(b["vis", "pm"] - b["box", "pm"]) - (b["vis", "std"] - b["box", "std"]),
                box_pm_minus_std=b["box", "pm"] - b["box", "std"], vis_pm_minus_std=b["vis", "pm"] - b["vis", "std"],
                **{f"auc_{a}_{p}": v for (a, p), v in b.items()})
full = stats(np.arange(len(y)))
uc = np.unique(clip); members = [np.where(clip == c)[0] for c in uc]; rng = np.random.default_rng(0); B = []
for _ in range(2000):
    pick = rng.integers(0, len(uc), len(uc)); idx = np.concatenate([members[i] for i in pick])
    B.append(stats(idx))
B = pd.DataFrame(B); out = {k: dict(est=float(v), lo=float(B[k].quantile(.025)), hi=float(B[k].quantile(.975))) for k, v in full.items()}
# seed-level: contrasts per seed
seed_rows = [dict(seed=s, **{f"{a}_{p}": roc_auc_score(y, sc[(a, p)][i]) for a in ("box", "vis") for p in ("std", "pm")}) for i, s in enumerate(SEEDS)]
sd = pd.DataFrame(seed_rows); sd["pm_gain"] = sd.vis_pm - sd.box_pm; sd["std_gain"] = sd.vis_std - sd.box_std; sd["gain_change"] = sd.pm_gain - sd.std_gain
sd.to_csv(os.path.join(RES, "seed_level.csv"), index=False)
# subgroup: re-sampled vs unchanged windows (descriptive)
sub = {}
for nm, m in (("resampled_494", chg.astype(bool)), ("unchanged_200", ~chg.astype(bool))):
    sub[nm] = dict(n=int(m.sum()), n_pos=int(y[m].sum()), **({f"auc_{a}_{p}": float(np.mean([roc_auc_score(y[m], sc[(a, p)][k][m]) for k in range(5)])) for a in ("box", "vis") for p in ("std", "pm")} if 0 < y[m].sum() < m.sum() else {}))
json.dump(dict(n=int(len(y)), n_clips=int(len(uc)), n_pos=int(y.sum()), contrasts=out, subgroups=sub), open(os.path.join(RES, "contrasts.json"), "w"), indent=1)
pd.DataFrame({"ped": peds, "clip": clip, "label": y, "window_changed": chg, **{f"{a}_{p}_s{s}": sc[(a, p)][i] for (a, p) in sc for i, s in enumerate(SEEDS)}}).to_csv(os.path.join(RES, "per_track_predictions.csv"), index=False)
for k, v in out.items(): print(f"{k:20s} {v['est']:+.3f} [{v['lo']:+.3f}, {v['hi']:+.3f}]")
print(sd.round(3).to_string()); print(json.dumps(sub, indent=1))
