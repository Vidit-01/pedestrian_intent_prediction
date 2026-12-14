"""V1-V3 (prereg section 3) for Qwen-3B, then the per-group PCA-64 tensors for the eligible sources.
Writes results/validation.json, cache/feat_trainval.npz (train, val) and cache/feat_test.npz (standard test, PM test)."""
import json, os, sys
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tmcommon import *

R = {}
M = json.load(open(os.path.join(PM, "manifest_PM.json"))); FZ = json.load(open(os.path.join(P, "probe", "frozen_probe.json")))
W = pm_windows(); CU = cues("test"); STC = CU.set_index("track_id"); peds_te = list(CU.track_id)
PMS = {r["ped"]: r for r in jl(os.path.join(PM, "samples_test_PM.jsonl"))}
hw, hs = sha256(os.path.join(PM, "pm_windows_test.jsonl")), sha256(os.path.join(PM, "samples_test_PM.jsonl"))
chg = [p for p in peds_te if W[p]["window_changed"] == 1]
lab = np.array([int(W[p]["label"]) for p in peds_te])
R["V1"] = dict(windows_sha_ok=hw == M["windows_sha256"], samples_sha_ok=hs == M["samples_sha256"], revision=M["revision"], revision_matches_probe=M["revision"] == FZ["revision"],
               ids_equal=set(W) == set(peds_te), labels_equal=all(int(W[p]["label"]) == int(STC.loc[p, "label"]) for p in peds_te),
               n_windows=len(W), crossers=int(lab.sum()), noncrossers=int((1 - lab).sum()), resampled_windows=len(chg), unchanged_windows=len(peds_te) - len(chg),
               unchanged_noncrossers=int(sum(1 for p in peds_te if W[p]["window_changed"] == 0 and W[p]["label"] == 0)),
               resampled_all_noncrossers=all(W[p]["label"] == 0 for p in chg), pm_samples_rows=len(PMS), manifest_n_rows=M["n_rows"], manifest_n_new=M["n_new"], manifest_anchors=len(M["anchors"]),
               frames_differ_for_resampled=all(W[p]["frames"] != s1_samples("test")[p]["frames"] for p in chg),
               frames_equal_for_unchanged=all(W[p]["frames"] == s1_samples("test")[p]["frames"] for p in peds_te if W[p]["window_changed"] == 0))
R["V1"]["ok"] = all(R["V1"][k] for k in ("windows_sha_ok", "samples_sha_ok", "revision_matches_probe", "ids_equal", "labels_equal", "resampled_all_noncrossers", "frames_differ_for_resampled", "frames_equal_for_unchanged")) and R["V1"]["manifest_n_rows"] == len(chg) + len(ANCHORS)
print(json.dumps(R["V1"]), flush=True)

splits = {sp: list(cues(sp).track_id) for sp in ("train", "val", "test")}
tens = {}                                 # (view, split) -> [N,7,8,2048]
V2 = {}
for view in ("person", "scene"):
    raw = {}
    for sp, peds in splits.items():
        g = load_groups([os.path.join(P, "probe", "outputs", sp, "features")], view, peds); assert set(g) == set(peds), (view, sp)
        raw[sp] = np.stack([g[p] for p in peds])
    gp = load_groups([os.path.join(PM, "kaggle_pass", "features")], view); assert all(p in gp for p in chg + ANCHORS)
    ti = {p: i for i, p in enumerate(peds_te)}
    pm = raw["test"].copy()
    for p in chg: pm[ti[p]] = gp[p]
    raw["pm"] = pm
    for si, s in enumerate(SRC):
        ra, co = [], []
        for a in ANCHORS:
            x, y = gp[a][si].ravel(), raw["test"][ti[a], si].ravel()
            ra.append(float(np.linalg.norm(x - y) / np.linalg.norm(y))); co.append(float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y))))
        rc = [float(np.linalg.norm(gp[p][si] - raw["test"][ti[p], si]) / np.linalg.norm(raw["test"][ti[p], si])) for p in chg]
        V2[f"{view}:{s}"] = dict(max_rel_l2=max(ra), min_cos=min(co), n_bit_identical=int(sum(r == 0 for r in ra)), pass_V2=bool(max(ra) <= 1e-2 and min(co) >= 0.9999),
                                 changed_median_rel_l2=float(np.median(rc)), pass_V3=bool(np.median(rc) > 10 * max(max(ra), 1e-6)))
        print(view, s, V2[f"{view}:{s}"], flush=True)
    for sp in raw: tens[(view, sp)] = raw[sp]
R["V2_V3"] = V2
elig = [s for s in SRC if all(V2[f"{v}:{s}"]["pass_V2"] and V2[f"{v}:{s}"]["pass_V3"] for v in ("person", "scene"))]
R["eligible_sources"] = elig
json.dump(R, open(os.path.join(RES, "validation.json"), "w"), indent=1)
print("eligible", elig)

# PCA-64 (train group vectors only), per view and source
out_tv, out_te, evr = {}, {}, {}
for s in elig:
    si = SRC.index(s)
    for view in ("person", "scene"):
        tr = tens[(view, "train")][:, si].reshape(-1, 2048)
        sc = StandardScaler().fit(tr); pca = PCA(64, whiten=True, random_state=0).fit(sc.transform(tr)); evr[f"{view}|{s}"] = float(pca.explained_variance_ratio_.sum())
        for sp in ("train", "val", "test", "pm"):
            X = tens[(view, sp)][:, si]; Z = pca.transform(sc.transform(X.reshape(-1, 2048))).reshape(len(X), 8, 64).astype(np.float32)
            (out_tv if sp in ("train", "val") else out_te)[f"{sp}__{view}__{s}"] = Z
S1 = {sp: s1_samples(sp) for sp in ("train", "val", "test")}
for sp in ("train", "val"):
    pe = splits[sp]; c = cues(sp)
    out_tv.update({f"{sp}__peds": np.array(pe), f"{sp}__clip": c["clip"].values.astype(str), f"{sp}__y": c.label.values.astype(int),
                   f"{sp}__seq": np.stack([g6_seq(S1[sp][p]["boxes"]) for p in pe])})
pe = splits["test"]
out_te.update({"test__peds": np.array(pe), "test__clip": CU["clip"].values.astype(str), "test__y": CU.label.values.astype(int), "test__seq": np.stack([g6_seq(S1["test"][p]["boxes"]) for p in pe]),
               "pm__seq": np.stack([g6_seq(W[p]["boxes"]) for p in pe]), "pm__changed": np.array([W[p]["window_changed"] for p in pe])})
np.savez(os.path.join(CACHE, "feat_trainval.npz"), **out_tv); np.savez(os.path.join(CACHE, "feat_test.npz"), **out_te)
json.dump(dict(evr=evr, eligible=elig), open(os.path.join(RES, "feature_build.json"), "w"), indent=1); print("built")
