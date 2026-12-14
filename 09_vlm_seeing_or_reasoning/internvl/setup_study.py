"""Build internvl/study_<m>/ : a copy of the model-independent study inputs for one InternVL model (as S7-24 for 7B).
Only change in the copy: C1/C2 of stageB_val_predictions.csv = this model's val R0 order-mean; C3-C6, BLR blank.
Also writes the R2-only val score file (the VCR0 run holds R2 and R0 rows together)."""
import os, shutil, sys, json
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); SOR = os.path.join(HERE, "..", "seeing_or_reasoning")
m, run = sys.argv[1], sys.argv[2]           # e.g. 8b I8_VCR0
st = os.path.join(HERE, f"study_{m}"); os.makedirs(os.path.join(st, "jobs"), exist_ok=True)
for f in ["cues_val.csv", "cues_train.csv", "cues_test.csv", "flagged_tracks.csv", "geometry_split.csv",
          "jobs/d2_subset.json", "r1_text_val_predictions.csv", "stageB_models.pkl", "stageB_results.json"]:
    shutil.copyfile(os.path.join(SOR, f), os.path.join(st, f))
df = pd.read_parquet(os.path.join(HERE, "outputs", run, f"scores_{run}.parquet"))
assert df.nan.sum() == 0
r2 = df[df.cond == "R2"]; r0 = df[df.cond == "R0"]
r2.to_parquet(os.path.join(st, f"scores_{run}_R2.parquet")); r0.to_parquet(os.path.join(st, f"scores_{run}_R0.parquet"))
p = r0.pivot_table(index=["ped", "variant"], columns="order", values="s"); p["s"] = (p.YN + p.NY) / 2; p = p.reset_index()
B = pd.read_csv(os.path.join(SOR, "stageB_val_predictions.csv"), keep_default_na=False)
for v in ("C1", "C2"):
    B[v] = B.track_id.map(p[p.variant == v].set_index("ped").s)
    assert B[v].notna().all()
for v in ("C3", "C4", "C5", "C6", "BLR"):
    B[v] = ""
B.to_csv(os.path.join(st, "stageB_val_predictions.csv"), index=False)
print(m, "R2 rows", len(r2), "R0 rows", len(r0), "tracks", len(B))
