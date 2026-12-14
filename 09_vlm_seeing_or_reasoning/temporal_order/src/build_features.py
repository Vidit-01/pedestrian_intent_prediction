"""Build the per-source group tensors (prereg section 3). CPU only, no model.
Writes cache/feat_trainval.npz (train + val) and cache/feat_test.npz (standard test + phase-matched test) so that the
selection stage can load train/val without ever opening a test file.
  python temporal_order/src/build_features.py"""
import os, sys, json
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *

ELIGIBLE = ["ENC", "VIS@4", "VIS@9", "VIS@14", "VIS@18", "VIS@23", "VIS@27"]   # TO-02
NC = 64


def source_array(src, enc, vis):
    return enc if src == "ENC" else vis[:, LAYERS.index(int(src.split("@")[1]))]


meta, raw = {}, {}
for sp in ("train", "val", "test"):
    cu = cues(sp); S = s1_samples(sp); peds = list(cu.track_id)
    idx = person_index([os.path.join(P, "probe", "outputs", sp, "features")])
    assert set(peds) <= set(idx), sp
    enc, vis = load_person(idx, peds)
    assert np.isfinite(enc).all() and np.isfinite(vis).all()
    raw[sp] = (enc, vis)
    meta[sp] = dict(peds=np.array(peds), clip=cu["clip"].values.astype(str), y=cu.label.values.astype(int), walking=cu.walking.astype(int).values,
                    seq=np.stack([g6_seq(S[p]["boxes"]) for p in peds]))

# phase-matched test: unchanged windows keep the standard-test features; changed windows use the PM cache
W = pm_windows(); peds = list(meta["test"]["peds"]); changed = [p for p in peds if W[p]["window_changed"] == 1]
idx_pm = person_index([os.path.join(PM, "kaggle_pass", "features")])
e_pm, v_pm = load_person(idx_pm, changed)
enc_t, vis_t = raw["test"]; enc_pm, vis_pm = enc_t.copy(), vis_t.copy()
ci = [peds.index(p) for p in changed]
enc_pm[ci], vis_pm[ci] = e_pm, v_pm
raw["pm"] = (enc_pm, vis_pm)
assert all(int(W[p]["label"]) == int(y) for p, y in zip(peds, meta["test"]["y"]))
meta["pm"] = dict(meta["test"], seq=np.stack([g6_seq(W[p]["boxes"]) for p in peds]), changed=np.array([W[p]["window_changed"] for p in peds]))

# box-motion standardisation (train only), used by the box arm
Btr = meta["train"]["seq"].reshape(len(meta["train"]["seq"]), -1)
bmu, bsd = Btr.mean(0), Btr.std(0) + 1e-6

out_tv, out_te, info = {}, {}, {}
for src in ELIGIBLE:
    tr = source_array(src, *raw["train"]).reshape(-1, 2048)
    sc = StandardScaler().fit(tr)
    pca = PCA(NC, whiten=True, random_state=0).fit(sc.transform(tr))
    info[src] = dict(evr=float(pca.explained_variance_ratio_.sum()))
    for sp in raw:
        X = source_array(src, *raw[sp])
        Z = pca.transform(sc.transform(X.reshape(-1, 2048))).reshape(len(X), 8, NC).astype(np.float32)
        (out_tv if sp in ("train", "val") else out_te)[f"{sp}__{src}"] = Z
    print(src, info[src], flush=True)
for sp, m in meta.items():
    tgt = out_tv if sp in ("train", "val") else out_te
    for k, v in m.items():
        tgt[f"{sp}__{k}"] = v
    tgt[f"{sp}__box"] = ((m["seq"].reshape(len(m["seq"]), -1) - bmu) / bsd).astype(np.float32)
np.savez_compressed(os.path.join(CACHE, "feat_trainval.npz"), **out_tv)
np.savez_compressed(os.path.join(CACHE, "feat_test.npz"), **out_te)
json.dump(info, open(os.path.join(RES, "feature_build.json"), "w"), indent=1)
print("n", {sp: len(m["y"]) for sp, m in meta.items()}, "clips", {sp: len(set(m["clip"])) for sp, m in meta.items()})
