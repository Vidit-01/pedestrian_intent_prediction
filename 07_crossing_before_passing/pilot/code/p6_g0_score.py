"""Score G0: heuristic end typing vs the model-rater's labels (pass = ego_passed/left_road_area; censored = clip_end/occluded/other)."""
import pandas as pd, numpy as np, json, os
from sklearn.metrics import cohen_kappa_score, confusion_matrix
ROOT = r"C:\Users\Siddhesh\OneDrive\Desktop\Sweden\Final\pilot"
s = pd.read_csv(os.path.join(ROOT, "p0b_labels_model_rater.csv"))
a = pd.read_csv(os.path.join(ROOT, "audit", "audit_tracks_pie.csv")); b = pd.read_csv(os.path.join(ROOT, "audit", "audit_tracks_jaad.csv"))
aud = pd.concat([a, b]); aud = aud.drop_duplicates(["ds", "video", "pid"])
s = s.merge(aud[["ds", "video", "pid", "crossing", "K_2b"]], on=["ds", "video", "pid"], how="left")
s["man_pass"] = s.true_end_reason.isin(["ego_passed", "left_road_area"]).astype(int)
# heuristic end-of-track call, independent of whether a crossing occurred earlier
s["h_main"] = ((s.end_reason == "border") & ((s.ds == "jaad") | (s.ego_end > 5)) | (s.crossing == -1)).astype(int)     # main rule incl. irrelevant -> pass
s["h_border_only"] = ((s.end_reason == "border") | (s.crossing == -1)).astype(int)                                  # variant 2b
s["h_no_irrel"] = ((s.end_reason == "border") & ((s.ds == "jaad") | (s.ego_end > 5))).astype(int)                    # main border+speed rule only
out = {}
rows = []
def score(name, sub, h):
    y, p = sub.man_pass.values, sub[h].values
    ag = (y == p).mean(); k = cohen_kappa_score(y, p) if len(set(y)) > 1 and len(set(p)) > 1 else np.nan
    tn, fp, fn, tp = confusion_matrix(y, p, labels=[0, 1]).ravel()
    rows.append(dict(analysis=name, rule=h, n=len(sub), agreement=ag, kappa=k, manual_pass_heur_pass=tp, manual_cens_heur_cens=tn, manual_cens_heur_pass=fp, manual_pass_heur_cens=fn))
for ds_name, sub in [("all 120", s), ("PIE 60", s[s.ds == "pie"]), ("JAAD 60", s[s.ds == "jaad"])]:
    for h in ["h_main", "h_border_only", "h_no_irrel"]:
        score(ds_name, sub, h)
# typed tracks only (K=0 or 2: the tracks whose label is decided by the end rule)
t = s[s.K_main.isin([0, 2])]
for ds_name, sub in [("K in {0,2}: all", t), ("K in {0,2}: PIE", t[t.ds == "pie"]), ("K in {0,2}: JAAD", t[t.ds == "jaad"])]:
    for h in ["h_main", "h_border_only"]:
        score(ds_name, sub, h)
# non-irrelevant only (tests the border rule itself)
n = s[s.crossing != -1]
for ds_name, sub in [("non-irrelevant: all", n), ("non-irrelevant: PIE", n[n.ds == "pie"]), ("non-irrelevant: JAAD", n[n.ds == "jaad"])]:
    for h in ["h_main", "h_border_only"]:
        score(ds_name, sub, h)
R = pd.DataFrame(rows); R.to_csv(os.path.join(ROOT, "results", "g0_scores.csv"), index=False)
pd.set_option("display.width", 250); print(R.round(3).to_string())
# where do they disagree under the main rule (non-irrelevant, border+speed)?
d = s[(s.man_pass != s.h_main)]
print("\nDisagreements under main rule:", len(d)); print(pd.crosstab([d.ds, d.crossing], [d.true_end_reason, d.h_main]).to_string())
d[["ds", "set", "video", "pid", "crossing", "stratum", "end_reason", "ego_end", "true_end_reason", "h_main"]].to_csv(os.path.join(ROOT, "results", "g0_disagreements.csv"), index=False)
