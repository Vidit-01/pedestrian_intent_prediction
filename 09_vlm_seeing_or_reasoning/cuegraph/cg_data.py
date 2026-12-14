"""CueGraph pilot: build the cached dataset (prereg_cuegraph_pilot.md §1). CPU only, no forward passes.
Writes cuegraph/cache/cg_data.npz (+ data_checks.json). Feature .npz is not committed."""
import glob, json, os
import numpy as np, pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

H = os.path.dirname(os.path.abspath(__file__)); P = os.path.dirname(H)
SOR = os.path.join(P, "seeing_or_reasoning"); OUT = os.path.join(H, "cache"); os.makedirs(OUT, exist_ok=True)
VIEWS = ["person", "scene", "full"]
PIE_C = ["walking", "looking", "signal_S", "crosswalk_C", "intersection"]
JAAD_C = ["walking", "looking", "signal", "crosswalk", "intersection"]
CHK = {}


def jl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")]


def enc_index(dirs, cond="PR"):
    """{(ped, view): (file, row)} for ENC rows (question-independent; first occurrence)."""
    idx = {}
    for d in dirs:
        for p in sorted(glob.glob(os.path.join(d, "*.npz"))):
            z = np.load(p)
            for i, k in enumerate(z["vis_keys"]):
                ped, c, cue, view, _ = str(k).split("|")
                if c == cond and (ped, view) not in idx:
                    idx[(ped, view)] = (p, i)
    return idx


def load_enc(idx, peds):
    out = np.zeros((len(peds), len(VIEWS), 8, 2048), np.float32); byf = {}
    for a, ped in enumerate(peds):
        for b, v in enumerate(VIEWS):
            f, i = idx[(ped, v)]; byf.setdefault(f, []).append((a, b, i))
    for f, lst in byf.items():
        E = np.load(f)["ENC"]
        for a, b, i in lst:
            out[a, b] = E[i]
    return out


def g6_seq(boxes, W=1920.0, Hh=1080.0):
    b = np.asarray(boxes, float); cx = (b[:, 0] + b[:, 2]) / 2; cy = (b[:, 1] + b[:, 3]) / 2
    w = b[:, 2] - b[:, 0]; h = b[:, 3] - b[:, 1]
    dcx = np.r_[0, np.diff(cx)]; dh = np.r_[0, np.diff(h)]
    return np.stack([cx / W, cy / Hh, w / W, h / Hh, dcx / W, dh / Hh], 1).astype(np.float32)


def g6_static(boxes):
    b = np.asarray(boxes, float); b0, b1 = b[0], b[-1]
    cx = lambda q: (q[0] + q[2]) / 2; hh = lambda q: q[3] - q[1]
    return np.array([cx(b1), (b1[1] + b1[3]) / 2, b1[2] - b1[0], hh(b1), cx(b1) - cx(b0), hh(b1) - hh(b0)])


def gate_feats(boxes):
    b = np.asarray(boxes, float); h = b[:, 3] - b[:, 1]; cx = (b[:, 0] + b[:, 2]) / 2
    return np.array([h[-1], b[-1, 2] - b[-1, 0], (b[-1, 1] + b[-1, 3]) / 2, np.abs(np.diff(cx)).mean(), np.diff(h).mean(), h[-1] / max(h[0], 1.0)])


G6C = ["G_cx", "G_cy", "G_w", "G_h", "G_dcx", "G_dh"]
D = {}
# ---------------- PIE train / val / test (S1)
for sp in ["train", "val", "test"]:
    cu = pd.read_csv(os.path.join(SOR, f"cues_{sp}.csv"), keep_default_na=False).sort_values(["clip", "track_id"]).set_index("track_id")
    S = {r["ped"]: r for r in jl(os.path.join(SOR, "outputs", "samples_all", f"samples_{sp}_S1.jsonl"))}
    peds = list(cu.index); assert set(peds) == set(S), sp
    assert all(int(S[p]["label"]) == int(cu.loc[p, "label"]) for p in peds), f"label mismatch {sp}"
    st = np.stack([g6_static(S[p]["boxes"]) for p in peds]); ref = cu[G6C].values.astype(float)
    CHK[f"g6_static_maxdiff_{sp}"] = float(np.abs(st - ref).max())
    assert CHK[f"g6_static_maxdiff_{sp}"] < 1e-3, f"DATA-VALIDITY FAIL: G6 {sp} {CHK[f'g6_static_maxdiff_{sp}']}"
    idx = enc_index([os.path.join(P, "probe", "outputs", sp, "features")])
    E = load_enc(idx, peds); assert np.isfinite(E).all(), f"non-finite ENC {sp}"
    D[sp] = dict(peds=np.array(peds), clip=cu["clip"].values.astype(str), y=cu.label.values.astype(int),
                 C=cu[PIE_C].values.astype(np.float32), seq=np.stack([g6_seq(S[p]["boxes"]) for p in peds]),
                 g6=ref.astype(np.float32), gf=np.stack([gate_feats(S[p]["boxes"]) for p in peds]).astype(np.float32),
                 h_last=cu.box_h_last.values.astype(float), E=E)
    print(sp, len(peds), "ENC ok, G6 maxdiff", CHK[f"g6_static_maxdiff_{sp}"], flush=True)

# ---------------- PIE test, phase-matched
W = {r["ped"]: r for r in jl(os.path.join(P, "scr", "outputs", "pm", "pm_windows_test.jsonl"))}
te = D["test"]; peds = list(te["peds"]); assert set(peds) == set(W)
MAN = json.load(open(os.path.join(P, "scr", "outputs", "pm", "manifest_PM.json")))
pp = pd.read_parquet(os.path.join(P, "scr", "outputs", "pm", "kaggle_pass", "passes_PM.parquet"))
new = sorted(pp[pp.role == "new"].ped.unique()); assert len(new) == MAN["n_new"] == 494
assert all(int(W[p]["window_changed"]) == (p in new) for p in peds), "PM window_changed != new set"
pidx = enc_index([os.path.join(P, "scr", "outputs", "pm", "kaggle_pass", "features")])
Epm = te["E"].copy(); inew = [peds.index(p) for p in new]
Epm[inew] = load_enc(pidx, new)
anc = MAN["anchors"]; Ea = load_enc(pidx, anc); Es = te["E"][[peds.index(p) for p in anc]]
CHK["pm_anchor_enc_maxabs"] = float(np.abs(Ea - Es).max()); CHK["pm_anchor_enc_meanabs"] = float(np.abs(Ea - Es).mean())
CHK["enc_abs_scale_test"] = float(np.abs(Es).mean())
ypm = np.array([int(W[p]["label"]) for p in peds]); assert (ypm == te["y"]).all()
D["pm"] = dict(te, seq=np.stack([g6_seq(W[p]["boxes"]) for p in peds]), E=Epm,
               gf=np.stack([gate_feats(W[p]["boxes"]) for p in peds]).astype(np.float32),
               h_last=np.array([W[p]["boxes"][-1][3] - W[p]["boxes"][-1][1] for p in peds]),
               g6=np.stack([g6_static(W[p]["boxes"]) for p in peds]).astype(np.float32), new=np.isin(peds, new))
print("pm: new windows", len(new), "anchor ENC max|d|", CHK["pm_anchor_enc_maxabs"], flush=True)

# ---------------- JAAD test
cj = pd.read_csv(os.path.join(P, "jaad", "data", "build", "cues_test.csv"), keep_default_na=False).sort_values(["clip", "track_id"]).set_index("track_id")
SJ = {r["ped"]: r for r in jl(os.path.join(P, "jaad", "data", "kaggle_data", "samples_jaad_test_S1.jsonl"))}
peds = list(cj.index); assert set(peds) == set(SJ)
assert all(int(SJ[p]["label"]) == int(cj.loc[p, "label"]) for p in peds)
st = np.stack([g6_static(SJ[p]["boxes"]) for p in peds]); CHK["g6_static_maxdiff_jaad"] = float(np.abs(st - cj[G6C].values.astype(float)).max())
assert CHK["g6_static_maxdiff_jaad"] < 1e-3, CHK
jdx = enc_index([os.path.join(P, "probe", "outputs", "jaad_all", "features")])
E = load_enc(jdx, peds); assert np.isfinite(E).all()
D["jaad"] = dict(peds=np.array(peds), clip=cj["clip"].values.astype(str), y=cj.label.values.astype(int), C=cj[JAAD_C].values.astype(np.float32),
                 seq=np.stack([g6_seq(SJ[p]["boxes"], SJ[p]["img_w"], SJ[p]["img_h"]) for p in peds]), g6=st.astype(np.float32),
                 gf=np.stack([gate_feats(SJ[p]["boxes"]) for p in peds]).astype(np.float32), h_last=cj.box_h_last.values.astype(float), E=E)
print("jaad", len(peds), flush=True)

# ---------------- PCA per view (fit on PIE train per-group vectors), 64 comps
Z = {}
for b, v in enumerate(VIEWS):
    Xtr = D["train"]["E"][:, b].reshape(-1, 2048)
    sc = StandardScaler().fit(Xtr); pca = PCA(64, random_state=0).fit(sc.transform(Xtr))
    CHK[f"pca_evr_{v}"] = float(pca.explained_variance_ratio_.sum())
    for sp in D:
        X = D[sp]["E"][:, b].reshape(-1, 2048)
        Z.setdefault(sp, []).append(pca.transform(sc.transform(X)).reshape(-1, 8, 64).astype(np.float32))
arr = {}
for sp in D:
    for k, v in D[sp].items():
        if k != "E":
            arr[f"{sp}__{k}"] = v
    arr[f"{sp}__Z"] = np.stack(Z[sp], 1)        # [N, 3 views, 8, 64]
np.savez_compressed(os.path.join(OUT, "cg_data.npz"), **arr)
json.dump(CHK, open(os.path.join(H, "data_checks.json"), "w"), indent=1)
print(json.dumps(CHK, indent=1))
