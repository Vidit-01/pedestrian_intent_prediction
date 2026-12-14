"""Cross-checkpoint summary on the intersection of eligible tracks. Raw 95% paired clip-bootstrap intervals for every checkpoint; Holm over the
checkpoints for the main endpoint (PM visual gain) only. Reads results/per_track_predictions.csv (q3b) and results/<tag>/per_track_predictions.csv.
  python matched_timing_audit/src/summarize_all.py"""
import json, os, sys
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ["MT_TAG"] = "q3b"
from tmcommon import MT, SEEDS
RESD = os.path.join(MT, "results")
NAMES = {"q3b": "Qwen2.5-VL-3B", "q7b": "Qwen2.5-VL-7B", "i2b": "InternVL3-2B", "i8b": "InternVL3-8B"}
T = {}
for tag in NAMES:
    p = os.path.join(RESD, "per_track_predictions.csv") if tag == "q3b" else os.path.join(RESD, tag, "per_track_predictions.csv")
    if os.path.exists(p): T[tag] = pd.read_csv(p)
common = sorted(set.intersection(*[set(d.ped) for d in T.values()]))
print("checkpoints scored:", list(T), "common tracks:", len(common), "coverage:", {t: len(d) for t, d in T.items()})
base = T["q3b"].set_index("ped").loc[common]; y = base.label.values; clip = base.clip.values
sc = {t: {(a, p): np.stack([d.set_index("ped").loc[common][f"{a}_{p}_s{s}"].values for s in SEEDS]) for a in ("box", "vis") for p in ("std", "pm")} for t, d in T.items()}
assert all(np.allclose(sc[t][("box", q)], sc["q3b"][("box", q)]) for t in sc for q in ("std", "pm")), "box-only predictions must be the shared fit"
def auc(idx, t, a, p): return np.mean([roc_auc_score(y[idx], sc[t][(a, p)][k][idx]) for k in range(len(SEEDS))])
def stats(idx, t):
    b = {(a, p): auc(idx, t, a, p) for a in ("box", "vis") for p in ("std", "pm")}
    return dict(pm_gain=b["vis", "pm"] - b["box", "pm"], std_gain=b["vis", "std"] - b["box", "std"], gain_change=(b["vis", "pm"] - b["box", "pm"]) - (b["vis", "std"] - b["box", "std"]),
                box_pm_minus_std=b["box", "pm"] - b["box", "std"], auc_box_std=b["box", "std"], auc_box_pm=b["box", "pm"], auc_vis_std=b["vis", "std"], auc_vis_pm=b["vis", "pm"])
uc = np.unique(clip); members = [np.where(clip == c)[0] for c in uc]; rng = np.random.default_rng(0)
B = {t: [] for t in T}
for _ in range(2000):
    idx = np.concatenate([members[i] for i in rng.integers(0, len(uc), len(uc))])
    for t in T: B[t].append(stats(idx, t))
rows, P = [], {}
for t in T:
    full, bt = stats(np.arange(len(y)), t), pd.DataFrame(B[t])
    for k, v in full.items(): rows.append(dict(checkpoint=NAMES[t], quantity=k, est=v, lo=bt[k].quantile(.025), hi=bt[k].quantile(.975)))
    b = bt.pm_gain.values; P[t] = max(2 * min((b <= 0).mean(), (b >= 0).mean()), 1 / 2001)
order = sorted(P, key=P.get); holm = {}; run = 0.0
for i, t in enumerate(order): run = max(run, min(1.0, (len(P) - i) * P[t])); holm[t] = run
df = pd.DataFrame(rows); df.to_csv(os.path.join(RESD, "cross_checkpoint.csv"), index=False)
json.dump(dict(common_tracks=len(common), checkpoints=list(T), p_raw_pm_gain=P, p_holm_pm_gain=holm), open(os.path.join(RESD, "cross_checkpoint.json"), "w"), indent=1)
print(df.pivot(index="quantity", columns="checkpoint", values="est").round(3).to_string()); print("raw p (PM gain)", {k: round(v, 4) for k, v in P.items()}, "\nHolm", {k: round(v, 4) for k, v in holm.items()})
