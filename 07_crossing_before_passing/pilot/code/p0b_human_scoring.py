"""Score the HUMAN G0 labels (p0b_human_blind.csv filled in by the rater).
Compares against (1) the repaired `rep` rule and (2) the model-rater labels (only available for the 30 fresh PIE tracks).
Pass = ego_passed / left_road_area ; censored = occluded / clip_end / other. Reports agreement and Cohen's kappa overall and by stratum.
Usage: python p0b_human_scoring.py [path_to_filled_csv]"""
import os, sys
import numpy as np, pandas as pd
from sklearn.metrics import cohen_kappa_score, confusion_matrix
ROOT = r"C:\Users\Siddhesh\OneDrive\Desktop\Sweden\Final\pilot"
PASS = {"ego_passed", "left_road_area", "ego passed", "left road area"}
path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "p0b_human_blind.csv")
h = pd.read_csv(path); key = pd.read_csv(os.path.join(ROOT, "p0b_human_key.csv"))
d = h.merge(key, on="track_id")
d["true_end_reason"] = d["true_end_reason"].fillna("").astype(str).str.strip().str.lower()
n_missing = int((d.true_end_reason == "").sum())
if n_missing:
    print(f"WARNING: {n_missing} of {len(d)} rows are unlabelled; scoring the labelled ones only.")
d = d[d.true_end_reason != ""].copy()
d["human_pass"] = d.true_end_reason.isin(PASS).astype(int)
d["mr_pass"] = d.model_rater_label.isin(["ego_passed", "left_road_area"]).astype(float).where(d.model_rater_label.notna())

def stats(y, p):
    if len(y) == 0: return dict(n=0, agreement=np.nan, kappa=np.nan, tp=0, tn=0, fp=0, fn=0)
    k = cohen_kappa_score(y, p) if len(set(y)) > 1 and len(set(p)) > 1 else np.nan
    tn, fp, fn, tp = confusion_matrix(y, p, labels=[0, 1]).ravel()
    return dict(n=len(y), agreement=float((y == p).mean()), kappa=float(k) if k == k else np.nan, tp=int(tp), tn=int(tn), fp=int(fp), fn=int(fn))

rows = []
for name, sub in [("ALL", d)] + [(g, s) for g, s in d.groupby("group")]:
    r = stats(sub.human_pass.values, sub.rule_rep_pass.values); rows.append(dict(comparison="human vs rep rule", stratum=name, **r))
mr = d[d.mr_pass.notna()]
for name, sub in [("ALL (fresh30 only)", mr)]:
    r = stats(sub.human_pass.values, sub.mr_pass.astype(int).values); rows.append(dict(comparison="human vs model rater", stratum=name, **r))
    r = stats(sub.human_pass.values, sub.rule_rep_pass.values); rows.append(dict(comparison="human vs rep rule", stratum="fresh30 only", **r))
R = pd.DataFrame(rows); pd.set_option("display.width", 200); print(R.round(3).to_string(index=False))
R.to_csv(os.path.join(ROOT, "results", "g0_human_scores.csv"), index=False)
a = R[(R.comparison == "human vs rep rule") & (R.stratum == "ALL")].iloc[0]
print("\nG0 (human) vs rep rule: agreement %.1f%%, kappa %.2f -> %s" % (100 * a.agreement, a.kappa, "PASS" if a.agreement >= 0.9 and a.kappa >= 0.8 else "below the 90%/0.8 gate"))
print("Note: the sample over-represents slow-ego border exits and JAAD 'irrelevant' tracks by design, so it is a stress test, not a random draw.")
