"""P5b: phase-matched control on my pipeline, following the reference's rule (target frames-to-track-end drawn from TRAIN positives,
floor = train-positive minimum, clipped to what each track allows, short tracks dropped) AND its protocol (retrain on matched data)."""
import numpy as np, pandas as pd, torch, os, json, sys
from sklearn.metrics import roc_auc_score
from common import *
import p1_build as P1

rng = np.random.RandomState(42)
tracks = load_tracks()["pie"]
rows = {"orig": [], "match": []}; XS = {"orig": [], "match": []}
dropped_peds = 0; kept_peds = 0
olap = int((1 - 0.6) * OBS)
# ---- pass 1: original std windows (frame-based r) + collect train positive r
std = []
for t in tracks:
    fr = t["frames"]; cp = int(t["crossing_point"])
    if cp not in set(fr.tolist()): continue
    end_idx = int(np.where(fr == cp)[0][0]); L = end_idx + 1
    if L < OBS + 30: continue
    F = P1.frame_feats(t); sp = P1.split_of(t); key = f"{t['video']}_{t['pid']}"; y = int(t["crossing"] > 0)
    st0 = max(0, L - OBS - 60); st1 = L - OBS - 30
    wins = [(st, int(fr[-1] - fr[st + OBS - 1])) for st in range(st0, st1 + 1, olap)]
    std.append(dict(t=t, F=F, sp=sp, key=key, y=y, wins=wins))
train_pos_r = np.array([r for s in std if s["sp"] == "train" and s["y"] == 1 for _, r in s["wins"]])
floor = int(train_pos_r.min())
print("rule from TRAIN positives: n=%d floor=%d quantiles(0,25,50,75,100)=%s" % (len(train_pos_r), floor, np.percentile(train_pos_r, [0, 25, 50, 75, 100]).round(0)))
for s in std:
    t, F, fr = s["t"], s["F"], s["t"]["frames"]
    for st, r in s["wins"]:
        XS["orig"].append(F[st:st + OBS]); rows["orig"].append(dict(split=s["sp"], key=s["key"], y=s["y"], r=r))
        if s["y"] == 1:
            XS["match"].append(F[st:st + OBS]); rows["match"].append(dict(split=s["sp"], key=s["key"], y=1, r=r))
    if s["y"] == 0:
        hi = int(fr[-1] - fr[OBS - 1])
        if hi < floor:
            dropped_peds += 1; continue
        kept_peds += 1
        for _ in s["wins"]:
            te = int(np.clip(rng.choice(train_pos_r), floor, hi)); anchor = fr[-1] - te
            pos = int(np.searchsorted(fr, anchor))
            if pos < OBS - 1 or pos >= len(fr) or (fr[pos] - fr[pos - OBS + 1]) != OBS - 1: continue
            XS["match"].append(F[pos - OBS + 1:pos + 1]); rows["match"].append(dict(split=s["sp"], key=s["key"], y=0, r=int(fr[-1] - fr[pos])))
D = {k: (np.stack(XS[k]), pd.DataFrame(rows[k])) for k in XS}
print("negative pedestrians dropped (track too short for floor): %d, kept %d" % (dropped_peds, kept_peds))
summ = {"floor": floor, "dropped_neg_peds": dropped_peds, "kept_neg_peds": kept_peds}
for k, (X, m) in D.items():
    print(k, "n", len(m), m.groupby(["split", "y"]).size().to_dict())
    summ[k + "_r_auc"] = {sp: float(roc_auc_score(m[m.split == sp].y, m[m.split == sp].r)) for sp in ["train", "val", "test"]}
    print("  AUC of r alone by split:", {a: round(b, 4) for a, b in summ[k + "_r_auc"].items()},
          "| r median pos %.0f neg %.0f" % (m[m.y == 1].r.median(), m[m.y == 0].r.median()))


import numpy as np
for k,(X,m) in D.items():
    np.save(os.path.join(WORK,f"match_{k}_X.npy"),X); m.to_parquet(os.path.join(WORK,f"match_{k}_meta.parquet"))
print("saved matched sets", {k:len(v[1]) for k,v in D.items()})
