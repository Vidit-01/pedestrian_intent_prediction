"""PCA-64 whitened pooled target and scene features per source (prereg section 4).
  --stage trainval : fit StandardScaler+PCA(64) on the 843 TRAIN pooled vectors per (view, source); transform train and val; pickle transformers.
  --stage test     : apply the pickled transformers to standard-test and phase-matched features (unchanged windows reuse standard features)
                     and apply the FROZEN walking predictor. Only run after selection is committed."""
import argparse, json, os, pickle, sys
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tgcommon import *

ap = argparse.ArgumentParser(); ap.add_argument("--stage", required=True); A = ap.parse_args()
VAL = json.load(open(os.path.join(RES, "validation.json")))
SRC = [s for s in VSRC if VAL["crossing_source_eligible"][s]]
KIDX = {s: k for k, s in enumerate(VSRC)}      # index into the [7, 2048] pooled vector stack

if A.stage == "trainval":
    tr = dict(np.load(os.path.join(CACHE, "pooled_train.npz"))); va = dict(np.load(os.path.join(CACHE, "pooled_val.npz")))
    out, tf, evr = {}, {}, {}
    for view in ("person", "scene"):
        for s in SRC:
            Xtr = tr[view][:, KIDX[s]]
            sc = StandardScaler().fit(Xtr); pca = PCA(64, whiten=True, random_state=0).fit(sc.transform(Xtr))
            tf[f"{view}|{s}"] = (sc, pca); evr[f"{view}|{s}"] = float(pca.explained_variance_ratio_.sum())
            out[f"train__{view}__{s}"] = pca.transform(sc.transform(Xtr)).astype(np.float32)
            out[f"val__{view}__{s}"] = pca.transform(sc.transform(va[view][:, KIDX[s]])).astype(np.float32)
    w = np.load(os.path.join(CACHE, "walking_trainval.npz"))
    ctr, cva = cues("train"), cues("val")
    out.update(train__walk=w["train"].astype(np.float32), val__walk=w["val"].astype(np.float32),
               train__y=ctr.label.values.astype(int), val__y=cva.label.values.astype(int),
               train__wtrue=ctr.walking.astype(int).values, val__wtrue=cva.walking.astype(int).values)
    np.savez(os.path.join(CACHE, "xv_trainval.npz"), **out); pickle.dump(tf, open(os.path.join(CACHE, "pca_transformers.pkl"), "wb"))
    json.dump(dict(evr=evr, sources=SRC), open(os.path.join(RES, "feature_build.json"), "w"), indent=1)
    print("trainval done", len(out))
else:
    tf = pickle.load(open(os.path.join(CACHE, "pca_transformers.pkl"), "rb"))
    wp = pickle.load(open(os.path.join(CACHE, "walking_final.pkl"), "rb"))
    from walking_predictor_lib import decide_with  # noqa
    te = dict(np.load(os.path.join(CACHE, "pooled_test.npz"))); pmc = dict(np.load(os.path.join(CACHE, "pooled_pm_cache.npz")))
    peds = list(te["peds"]); W = pm_windows(); PMC = pm_cues(); CU = cues("test")
    pidx = {p: i for i, p in enumerate(pmc["peds"])}
    pm = {k: te[k].copy() for k in ("person", "scene", "q")}
    for i, p in enumerate(peds):
        if W[p]["window_changed"] == 1:
            for k in pm: pm[k][i] = pmc[k][pidx[p]]
    out = dict(peds=np.array(peds), clip=CU["clip"].values.astype(str), y=CU.label.values.astype(int),
               changed=np.array([W[p]["window_changed"] for p in peds]),
               wtrue_std=CU.walking.astype(int).values, wtrue_pm=PMC.loc[peds, "walking"].astype(int).values)
    for ds, d in (("std", te), ("pm", pm)):
        for view in ("person", "scene"):
            for s in SRC:
                sc, pca = tf[f"{view}|{s}"]
                out[f"{ds}__{view}__{s}"] = pca.transform(sc.transform(d[view][:, KIDX[s]])).astype(np.float32)
        dec = decide_with(wp["final"], d)
        s_ = np.clip(wp["platt"].predict_proba(dec[:, None])[:, 1], 1e-4, 1 - 1e-4)
        out[f"{ds}__walk_dec"] = dec; out[f"{ds}__walk"] = ((np.log(s_ / (1 - s_)) - wp["mu"]) / wp["sd"]).astype(np.float32)
    np.savez(os.path.join(CACHE, "xv_test.npz"), **out); print("test done")
