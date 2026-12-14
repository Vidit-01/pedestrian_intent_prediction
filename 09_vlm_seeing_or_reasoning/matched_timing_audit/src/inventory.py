"""Cache inventory per checkpoint (read-only). Writes results/inventory.json."""
import glob, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tmcommon import *
inv = {}
def n_rows(globpat, view=None):
    peds = set()
    for p in glob.glob(globpat):
        z = np.load(p, allow_pickle=True)
        for k in z["vis_keys"]:
            ped, c, cue, v, _ = str(k).split("|")
            if view is None or v == view: peds.add(ped)
    return len(peds)
q3 = {}
for sp in ("train", "val", "test"):
    d = os.path.join(P, "probe", "outputs", sp, "features", "*.npz")
    q3[sp] = dict(person=n_rows(d, "person"), scene=n_rows(d, "scene"))
d = os.path.join(PM, "kaggle_pass", "features", "*.npz"); q3["pm_cache"] = dict(person=n_rows(d, "person"), scene=n_rows(d, "scene"))
inv["qwen2.5-vl-3b"] = dict(status="eligible if V1-V3 pass", per_split_tracks=q3, native_grid="8 groups x 2 frames (Qwen temporal patch 2)",
    hooks="ENC (vision tower+merger) and LM hidden states at visual tokens, layers [4,9,14,18,23,27,32,36], per group, d=2048")
c7 = glob.glob(os.path.join(P, "cbh", "outputs", "s0_p7b", "features", "*.npz"))
inv["qwen2.5-vl-7b"] = dict(status="BLOCKED", found=dict(files=len(c7), tracks=n_rows(os.path.join(P, "cbh", "outputs", "s0_p7b", "features", "*.npz")), note="smoke run S0_P7B: 10 tracks, d=3584, not the PIE train/val/test/PM caches"),
    missing="PIE train (843), val (239), standard test (694) and PM (494 re-sampled windows + 10 anchors) hidden-state extraction with the probe hooks at the 7B layers [3,7,11,14,18,21,25,28], person and scene views. Needs a Kaggle GPU extraction (7B split over 2xT4) with an authorised account; earlier 7B runs stored prompt scores only.")
inv["internvl3-2b"] = dict(status="BLOCKED", found="no feature cache (only prompt scores, parquet/csv/json, and stageB_models.pkl in internvl/study_2b)",
    missing="Per-frame visual hidden states for PIE train/val/test/PM windows, person and scene views, then frame-pair pooling to the 8-step grid; GPU extraction on Kaggle with an authorised account. Native grouping: per frame (no temporal merge).")
inv["internvl3-8b"] = dict(status="BLOCKED", found="no feature cache (internvl/study_8b: scores only)", missing="same as InternVL3-2B for the 8B checkpoint.")
json.dump(inv, open(os.path.join(RES, "inventory.json"), "w"), indent=1); print(json.dumps(inv, indent=1)[:2500])
