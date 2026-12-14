"""SCR phase-matched follow-up, step 0 (CPU; SC-05). Builds the phase-matched PIE test windows with the FROZEN Phase 2b
rule (audit_geometry.phase_matched, seed 0), checks they reproduce the audit (G AUC 0.7562, same sampling log), writes
the window list + sha256, and scores the frozen geometry readers on it (G, G6 box-only, speed-only; fitted on PIE
train S1 exactly as in scr_g6.py). No VLM pass is involved.

  python scr/pm_windows.py --pie <Final/pilot/data_pie/repo>/annotations
Writes scr/outputs/pm/{pm_windows_test.jsonl, pm_windows_test.sha256, pm_geometry.json}.
"""
import argparse, hashlib, json, os, sys
import numpy as np, pandas as pd

H = os.path.dirname(os.path.abspath(__file__)); P = os.path.dirname(H); SOR = os.path.join(P, "seeing_or_reasoning")
sys.path[:0] = [os.path.join(SOR, "phase2b", "src"), os.path.join(SOR, "src"), os.path.join(P, "src")]
from audit_geometry import check_s1, feats_df, phase_matched, rel_pos  # noqa: E402
from stageB import G_COLS, fit_G  # noqa: E402
from pidvlm import SPLITS, load_db_local  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--pie", required=True); a = ap.parse_args()
OUT = os.path.join(H, "outputs", "pm"); os.makedirs(OUT, exist_ok=True)
db = load_db_local(a.pie, SPLITS["test"])
val, rows = check_s1(db, "test", os.path.join(SOR, "outputs", "samples_all"))
if val["mismatches"] or val["only_rebuilt"] or val["only_existing"]:
    raise SystemExit(f"DATA-VALIDITY FAIL (S1 test rebuild): {val}")
pm, log = phase_matched(db, "test", rows)
AUD = json.load(open(os.path.join(SOR, "phase2b", "audit_geometry.json")))["splits"]["test"]["phase_matched"]
assert {k: v for k, v in log.items()} == AUD["log"], (log, AUD["log"])

s1 = {r["ped"]: r for r in rows}
KEEP = ["set", "video", "ped", "label", "f0", "f1", "frames", "contiguous", "boxes", "tte", "track_start", "track_end",
        "v0", "v1", "v_mean", "event"]
lines = []
for r in sorted(pm, key=lambda r: (r["set"], r["video"], r["ped"])):
    d = {k: r.get(k) for k in KEEP}
    d["relpos"] = rel_pos(r)
    d["window_changed"] = int(r["f1"] != s1[r["ped"]]["f1"])
    lines.append(json.dumps(d, sort_keys=True, default=float))
full = sorted(pm, key=lambda r: (r["set"], r["video"], r["ped"]))      # full pidvlm rows (renderer / cue builder input)
os.makedirs(os.path.join(OUT, "samples"), exist_ok=True)
open(os.path.join(OUT, "samples", "samples_test_S1.jsonl"), "w").write("".join(json.dumps(r) + "\n" for r in full))
blob = ("\n".join(lines) + "\n").encode()
open(os.path.join(OUT, "pm_windows_test.jsonl"), "wb").write(blob)
sha = hashlib.sha256(blob).hexdigest()
open(os.path.join(OUT, "pm_windows_test.sha256"), "w").write(sha + "  pm_windows_test.jsonl\n")

# frozen geometry readers on the phase-matched set
tr = pd.read_csv(os.path.join(SOR, "cues_train.csv"), keep_default_na=False).set_index("track_id")
te = pd.read_csv(os.path.join(SOR, "cues_test.csv"), keep_default_na=False).set_index("track_id")
F = feats_df(pm); F.index = [r["ped"] for r in pm]
y = np.array([r["label"] for r in pm]); clip = te.loc[F.index, "clip"].values
SPEED = ["G_v0", "G_v1", "G_dv", "G_v_mean"]
SETS = {"G": G_COLS, "G6": [c for c in G_COLS if c not in SPEED], "G_speed_only": SPEED}
sys.path.insert(0, os.path.join(P, "probe"))
from sklearn.metrics import roc_auc_score  # noqa: E402
pred, res = {}, {}
for n, cols in SETS.items():
    m = fit_G(tr[cols].values.astype(float), tr.label.values.astype(int))
    pred[n] = m.predict_proba(F[cols].values.astype(float))[:, 1]
    res[n] = float(roc_auc_score(y, pred[n]))
assert abs(res["G"] - AUD["auc"]["auc"]) < 1e-9, (res["G"], AUD["auc"]["auc"])
pd.DataFrame(pred, index=F.index).assign(label=y, clip=clip).to_csv(os.path.join(OUT, "pm_geometry_predictions.csv"))
neg = [json.loads(l) for l in lines if json.loads(l)["label"] == 0]
R = dict(sha256=sha, n=len(pm), crossers=int(y.sum()), clips=int(len(set(clip))), sampling_log=log,
         new_noncrosser_windows=int(sum(d["window_changed"] for d in neg)), noncrossers=len(neg),
         noncontiguous_new=int(sum(1 - d["contiguous"] for d in neg if d["window_changed"])),
         relpos_mean=dict(pos=float(np.mean([rel_pos(r) for r in pm if r["label"] == 1])), neg=float(np.mean([d["relpos"] for d in neg]))),
         geometry_auc_pm=res, note="G reproduces audit_geometry.json phase_matched AUC exactly.")
json.dump(R, open(os.path.join(OUT, "pm_geometry.json"), "w"), indent=1)
print(json.dumps(R, indent=1))
