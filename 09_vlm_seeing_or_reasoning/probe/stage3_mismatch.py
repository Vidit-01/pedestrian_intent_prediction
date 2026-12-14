"""PR-12 condition checks on |s_hooked - s_cached| > 2e-2 (no probe metric is computed). Writes outputs/stage3_checks/."""
import glob, json, os
import numpy as np, pandas as pd
from scipy.stats import fisher_exact, chi2_contingency
H = os.path.dirname(os.path.abspath(__file__)); P = os.path.dirname(H)
SOR = os.path.join(P, "seeing_or_reasoning"); O = os.path.join(H, "outputs")
cue_col = {"walking": "walking", "looking": "looking", "intersection": "intersection", "crosswalk": "crosswalk_C", "signal": "signal_S"}
frames = []
for sp, f, cues in [("val", "val/passes_VAL.parquet", [f"{SOR}/cues_val.csv"]), ("train", "train/passes_TRAIN.parquet", [f"{SOR}/cues_train.csv"]),
                    ("test", "test/passes_TEST.parquet", [f"{SOR}/cues_test.csv"]),
                    ("jaad", "jaad_all/passes_JAAD_all.parquet", [f"{P}/jaad/data/build/cues_test.csv", f"{P}/jaad/data/build/cues_val.csv"])]:
    df = pd.read_parquet(os.path.join(O, f)); df["set"] = sp
    c = pd.concat([pd.read_csv(x) for x in cues]).drop_duplicates("track_id").set_index("track_id")
    if sp == "jaad":
        c = c.rename(columns={"crosswalk": "crosswalk_C", "signal": "signal_S"})
    df["crossing"] = df.ped.map(c.label)
    df["cue_label"] = [c.at[p, cue_col[q]] if p in c.index else np.nan for p, q in zip(df.ped, df.cue)]
    frames.append(df)
d = pd.concat(frames, ignore_index=True); d["big"] = d.d_cached > 2e-2
out = {}
dist = d.groupby("set").d_cached.describe(percentiles=[.5, .9, .99, .999]).round(5)
dist["n_gt_2e-2"] = d.groupby("set").big.sum(); dist["n_gt_0.028"] = d.groupby("set").d_cached.apply(lambda x: (x > 0.028).sum())
print(dist.to_string()); out["distribution"] = dist.reset_index().to_dict("records")
for by in ["view", "cue", "crossing", "cue_label"]:
    t = pd.crosstab([d.set, d[by]], d.big); t["rate"] = (t[True] / t.sum(1)).round(4)
    print("\n", t.to_string())
    ps = {}
    for sp in ["train", "test", "jaad"]:
        x = pd.crosstab(d[d.set == sp][by], d[d.set == sp].big).reindex(columns=[False, True], fill_value=0)
        if x.shape[0] == 2: ps[sp] = float(fisher_exact(x.values)[1])
        elif x.shape[0] > 2: ps[sp] = float(chi2_contingency(x.values)[1])
    print(" p (Fisher/chi2, within set):", {k: round(v, 3) for k, v in ps.items()})
    out[by] = dict(table=t.reset_index().astype(str).to_dict("records"), p=ps)
tr = pd.crosstab(d.set, d.big); print("\n", tr.to_string()); out["by_set_p"] = float(chi2_contingency(tr.values)[1])
print(" p across sets:", round(out["by_set_p"], 4))
json.dump(out, open(os.path.join(O, "stage3_checks", "mismatch_crosstabs.json"), "w"), indent=1, default=str)
