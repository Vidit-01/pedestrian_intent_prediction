"""V0-V3 (prereg + addendum) for an extracted checkpoint, then per-group PCA-64 tensors for the eligible sources.
  MT_TAG=q7b|i2b|i8b python matched_timing_audit/src/validate_build_ext.py
Reads EXT/<tag>/{A,B}/features/<split>/*.npz (downloaded kernel outputs). Writes results/<tag>/validation.json, feature_build.json,
cache/<tag>/feat_trainval.npz and feat_test.npz in the same layout as the Qwen-3B run."""
import glob, json, os, sys
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tmcommon import *
assert TAG != "q3b", "use validate_build.py for Qwen-3B"
SRCX = ["ENC"] + [f"VIS@L{l}" for l in VL_EXT]            # sources; VIS@L3 = relative depth of the 3B VIS@4, ... L21 <-> VIS@27
FD = {"train": os.path.join(EXT, TAG, "A", "features", "train"), "val": os.path.join(EXT, TAG, "B", "features", "val"),
      "test": os.path.join(EXT, TAG, "B", "features", "test"), "pm": os.path.join(EXT, TAG, "B", "features", "pm")}
R = {}
summ = {k: json.load(open(os.path.join(EXT, TAG, k, "summary.json"))) for k in "AB"}
R["V0_extraction"] = {k: dict(model=v["model"], revision=v["revision"], n_passes=v["n_passes"], expected=v["expected"], n_missing=v["n_missing"], n_oom=v["n_oom"],
                              n_nan_logits=v["n_nan_logits"], n_feat_nonfinite=v["n_feat_nonfinite"], max_d_hook=v["max_d_hook"], n_hook_checked=v["n_hook_checked"],
                              determinism=v["determinism"], T=v["T"], d=v["d"], layers=v["layers"], kernel_hours=v["kernel_hours"]) for k, v in summ.items()}
R["V0_extraction"]["ok"] = all(v["n_missing"] == 0 and v["n_feat_nonfinite"] == 0 and v["n_passes"] == v["expected"] and v["T"] == [8] for v in summ.values()) and summ["A"]["revision"] == summ["B"]["revision"]
print(json.dumps(R["V0_extraction"]), flush=True)

M = json.load(open(os.path.join(PM, "manifest_PM.json")))
W = pm_windows(); CU = cues("test"); STC = CU.set_index("track_id"); peds_te = list(CU.track_id)
PMS = {r["ped"]: r for r in jl(os.path.join(PM, "samples_test_PM.jsonl"))}
hw, hs = sha256(os.path.join(PM, "pm_windows_test.jsonl")), sha256(os.path.join(PM, "samples_test_PM.jsonl"))
chg = [p for p in peds_te if W[p]["window_changed"] == 1]
lab = np.array([int(W[p]["label"]) for p in peds_te])
R["V1"] = dict(windows_sha_ok=hw == M["windows_sha256"], samples_sha_ok=hs == M["samples_sha256"], ids_equal=set(W) == set(peds_te),
               labels_equal=all(int(W[p]["label"]) == int(STC.loc[p, "label"]) for p in peds_te), n_windows=len(W), crossers=int(lab.sum()), noncrossers=int((1 - lab).sum()),
               resampled_windows=len(chg), unchanged_windows=len(peds_te) - len(chg), manifest_n_rows=M["n_rows"], manifest_n_new=M["n_new"],
               resampled_all_noncrossers=all(W[p]["label"] == 0 for p in chg),
               frames_differ_for_resampled=all(W[p]["frames"] != s1_samples("test")[p]["frames"] for p in chg),
               frames_equal_for_unchanged=all(W[p]["frames"] == s1_samples("test")[p]["frames"] for p in peds_te if W[p]["window_changed"] == 0))
R["V1"]["ok"] = all(R["V1"][k] for k in ("windows_sha_ok", "samples_sha_ok", "ids_equal", "labels_equal", "resampled_all_noncrossers", "frames_differ_for_resampled", "frames_equal_for_unchanged")) and R["V1"]["manifest_n_rows"] == len(chg) + len(ANCHORS)
print(json.dumps(R["V1"]), flush=True)


def load_ext(d, view, want):
    """{ped: [7 sources, 8 steps, d] float32}: ENC then VIS at the VL_EXT layers; one PR pass per (ped, view)."""
    out = {}
    for p in sorted(glob.glob(os.path.join(d, "*.npz"))):
        z = np.load(p, allow_pickle=True); vk = [str(k).split("|") for k in z["vis_keys"]]
        sel = [i for i, k in enumerate(vk) if k[1] == "PR" and k[3] == view and k[0] in want and k[0] not in out]
        if not sel: continue
        E, V = z["ENC"], z["VIS"]
        for i in sel: out[vk[i][0]] = np.concatenate([E[i].astype(np.float32)[None], V[i][[L7.index(l) for l in VL_EXT]].astype(np.float32)], 0)
    return out


splits = {sp: list(cues(sp).track_id) for sp in ("train", "val", "test")}
tens, V2 = {}, {}
for view in ("person", "scene"):
    raw = {}
    for sp, peds in splits.items():
        g = load_ext(FD[sp], view, set(peds)); assert set(g) == set(peds), (view, sp, len(g), len(peds))
        raw[sp] = np.stack([g[p] for p in peds])
    gp = load_ext(FD["pm"], view, set(chg + ANCHORS)); assert all(p in gp for p in chg + ANCHORS)
    ti = {p: i for i, p in enumerate(peds_te)}; pm = raw["test"].copy()
    for p in chg: pm[ti[p]] = gp[p]
    raw["pm"] = pm
    for si, s in enumerate(SRCX):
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
elig = [s for s in SRCX if all(V2[f"{v}:{s}"]["pass_V2"] and V2[f"{v}:{s}"]["pass_V3"] for v in ("person", "scene"))] if R["V1"]["ok"] and R["V0_extraction"]["ok"] else []
R["eligible_sources"] = elig
json.dump(R, open(os.path.join(RES, "validation.json"), "w"), indent=1)
print("eligible", elig)
if not elig: raise SystemExit("no eligible source: checkpoint BLOCKED")

d = tens[("person", "train")].shape[-1]
out_tv, out_te, evr = {}, {}, {}
for s in elig:
    si = SRCX.index(s)
    for view in ("person", "scene"):
        tr = tens[(view, "train")][:, si].reshape(-1, d)
        sc = StandardScaler().fit(tr); pca = PCA(64, whiten=True, random_state=0).fit(sc.transform(tr)); evr[f"{view}|{s}"] = float(pca.explained_variance_ratio_.sum())
        for sp in ("train", "val", "test", "pm"):
            X = tens[(view, sp)][:, si]; Z = pca.transform(sc.transform(X.reshape(-1, d))).reshape(len(X), 8, 64).astype(np.float32)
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
json.dump(dict(evr=evr, eligible=elig, d=int(d)), open(os.path.join(RES, "feature_build.json"), "w"), indent=1); print("built")
