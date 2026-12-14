"""Merge JAAD (GPU-1 half, 116 tracks) and JAADR (117 rerun tracks) into outputs/jaad_all (PR-11). No values change."""
import glob, json, os, shutil, hashlib
import pandas as pd
H = os.path.dirname(os.path.abspath(__file__))
O = os.path.join(H, "outputs")
a = pd.read_parquet(os.path.join(O, "jaad", "passes_JAAD.parquet"))
b = pd.read_parquet(os.path.join(O, "jaadr", "passes_JAADR.parquet"))
jobs = [json.loads(l) for l in open(os.path.join(H, "jobs", "jobs_JAAD.jsonl"))]
jk = {j["key"] for j in jobs}
ka, kb = set(a.key), set(b.key)
rep = dict(n_jobs=len(jk), n_jaad=len(ka), n_jaadr=len(kb), overlap=len(ka & kb),
           missing=sorted(jk - ka - kb), extra=sorted((ka | kb) - jk),
           tracks_jaad=a.ped.nunique(), tracks_jaadr=b.ped.nunique(), track_overlap=len(set(a.ped) & set(b.ped)))
assert rep["overlap"] == 0 and not rep["missing"] and not rep["extra"] and rep["track_overlap"] == 0, rep
d = os.path.join(O, "jaad_all"); os.makedirs(os.path.join(d, "features"), exist_ok=True)
pd.concat([a.assign(run="JAAD"), b.assign(run="JAADR")], ignore_index=True).to_parquet(os.path.join(d, "passes_JAAD_all.parquet"))
for run in ["jaad", "jaadr"]:
    for p in glob.glob(os.path.join(O, run, "features", "*.npz")):
        shutil.copy2(p, os.path.join(d, "features", f"{run}_{os.path.basename(p)}"))
rep["n_feature_files"] = len(glob.glob(os.path.join(d, "features", "*.npz")))
json.dump(rep, open(os.path.join(d, "merge_report.json"), "w"), indent=1)
print(rep)
