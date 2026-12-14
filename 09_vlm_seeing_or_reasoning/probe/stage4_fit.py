"""Stage 4: probe fitting (PIE train, clip-grouped 5-fold CV) and selection (PIE val). prereg_probe.md §3-§5.
No PIE test or JAAD feature is read. Writes outputs/stage4/ and the "selection" block of frozen_probe.json.
Usage: python probe/stage4_fit.py [--cues walking,signal,...] [--no-shuffle]"""
import argparse, glob, hashlib, json, os, pickle, time
import numpy as np, pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, brier_score_loss
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

H = os.path.dirname(os.path.abspath(__file__)); P = os.path.dirname(H); SOR = os.path.join(P, "seeing_or_reasoning")
OUT = os.path.join(H, "outputs", "stage4"); os.makedirs(OUT, exist_ok=True)
FZ = json.load(open(os.path.join(H, "frozen_probe.json")))
LAYERS = FZ["layers"]; VIEW = FZ["views"]
CGRID = np.logspace(-4, 2, 13)
LABEL = {"walking": "walking", "looking": "looking", "intersection": "intersection", "crosswalk": "crosswalk_C", "signal": "signal_S"}
VIS_CUE = {"walking": "walking", "looking": "walking", "signal": "signal", "crosswalk": "crosswalk", "intersection": "crosswalk"}  # PR-04
G10 = FZ["box_baseline"]["G10"]; G6 = FZ["box_baseline"]["G6"]
ap = argparse.ArgumentParser(); ap.add_argument("--cues", default="walking,signal,crosswalk,looking,intersection")
ap.add_argument("--no-shuffle", action="store_true"); A = ap.parse_args()
CUES = A.cues.split(",")
LOG = open(os.path.join(OUT, "stage4_log.txt"), "a")


def say(*a):
    s = time.strftime("%H:%M:%S ") + " ".join(map(str, a)); print(s, flush=True); LOG.write(s + "\n"); LOG.flush()


# ---------------- data (train, val only)
cues = {sp: pd.read_csv(os.path.join(SOR, f"cues_{sp}.csv")).set_index("track_id") for sp in ["train", "val"]}
for sp in cues:   # clip-grouped CV needs a stable row order: sorted by clip, then track
    cues[sp] = cues[sp].reset_index().sort_values(["clip", "track_id"]).set_index("track_id")
    assert cues[sp][list(LABEL.values())].notna().all().all(), f"missing labels in {sp}"


def load_feats(split, keys_wanted):
    """Return {key: dict(Q=[nL,d], ENC=[T,d]?, VIS=[nL,T,d]?)} for the wanted keys only."""
    out = {}
    for p in sorted(glob.glob(os.path.join(H, "outputs", split, "features", "*.npz"))):
        z = np.load(p)
        ks = [str(k) for k in z["keys"]]
        idx = [i for i, k in enumerate(ks) if k in keys_wanted]
        if idx:
            Q = z["Q"]                                   # read once per file; copy rows so the file array is freed
            for i in idx:
                out.setdefault(ks[i], {})["Q"] = Q[i].copy()
            del Q
        if "vis_keys" in z.files:
            vk = [str(k) for k in z["vis_keys"]]
            idx = [i for i, k in enumerate(vk) if k in keys_wanted]
            if idx:
                E, V = z["ENC"], z["VIS"]
                for i in idx:
                    out.setdefault(vk[i], {}).update(ENC=E[i].copy(), VIS=V[i].copy())
                del E, V
    return out


def key(ped, cue):
    return f"{ped}|PR|{cue}|{VIEW[cue]}|YN"


def static(x):        # [T,d] -> d
    return x.astype(np.float32).mean(0)


def temporal(x):      # [T,d] -> 3d
    x = x.astype(np.float32)
    return np.concatenate([x.mean(0), np.abs(np.diff(x, axis=0)).mean(0), x[-1] - x[0]])


def combos():
    c = [("ENC", None, "static"), ("ENC", None, "temporal")]
    for L in LAYERS:
        c += [("VIS", L, "static"), ("VIS", L, "temporal")]
    c += [("Q", L, "static") for L in LAYERS]
    return c


def matrix(F, peds, cue, combo):
    loc, L, fs = combo
    rows = []
    for p in peds:
        if loc == "Q":
            rows.append(F[key(p, cue)]["Q"][LAYERS.index(L)].astype(np.float32))
        else:
            v = F[key(p, VIS_CUE[cue])]
            x = v["ENC"] if loc == "ENC" else v["VIS"][LAYERS.index(L)]
            rows.append(static(x) if fs == "static" else temporal(x))
    return np.stack(rows)


def fit_transform(Xtr, Xte_list, extra_tr=None, extra_te=None):
    sc = StandardScaler().fit(Xtr)
    pca = PCA(n_components=min(256, Xtr.shape[0] - 1, Xtr.shape[1]), random_state=0).fit(sc.transform(Xtr))
    Ztr = pca.transform(sc.transform(Xtr)); Zte = [pca.transform(sc.transform(x)) for x in Xte_list]
    gsc = None
    if extra_tr is not None:     # G standardised, appended after PCA
        gsc = StandardScaler().fit(extra_tr)
        Ztr = np.hstack([Ztr, gsc.transform(extra_tr)]); Zte = [np.hstack([z, gsc.transform(e)]) for z, e in zip(Zte, extra_te)]
    return Ztr, Zte, (sc, pca, gsc)


def lr(C):
    return LogisticRegression(C=C, penalty="l2", solver="lbfgs", max_iter=5000, random_state=0)


def auc(y, s):
    return float(roc_auc_score(y, s)) if len(set(y)) == 2 else np.nan


def cv_select_C(X, y, groups, extra=None, no_pca=False):
    """Mean fold AUC per C over GroupKFold(5) by clip; returns best C, curve, folds skipped."""
    res = np.full((5, len(CGRID)), np.nan)
    for f, (tr, te) in enumerate(GroupKFold(5).split(X, y, groups)):
        if len(set(y[tr])) < 2:
            continue
        if no_pca:
            sc = StandardScaler().fit(X[tr]); Ztr, Zte = sc.transform(X[tr]), sc.transform(X[te])
        else:
            Ztr, (Zte,), _ = fit_transform(X[tr], [X[te]], None if extra is None else extra[tr],
                                           None if extra is None else [extra[te]])
        for ci, C in enumerate(CGRID):
            m = lr(C).fit(Ztr, y[tr])
            res[f, ci] = auc(y[te], m.predict_proba(Zte)[:, 1])
    curve = np.nanmean(res, 0)
    ci = int(np.nanargmax(curve))          # first max = smallest C on ties
    return float(CGRID[ci]), curve.tolist(), int(np.isnan(res).all(1).sum()), int(np.isnan(res).any(1).sum())


def fit_eval(Xtr, ytr, gtr, Xva, yva, extra_tr=None, extra_va=None, no_pca=False):
    C, curve, n_skip, n_part = cv_select_C(Xtr, ytr, gtr, extra_tr, no_pca)
    if no_pca:
        sc = StandardScaler().fit(Xtr); Ztr, Zva = sc.transform(Xtr), sc.transform(Xva); objs = (sc, None, None)
    else:
        Ztr, (Zva,), objs = fit_transform(Xtr, [Xva], extra_tr, None if extra_va is None else [extra_va])
    m = lr(C).fit(Ztr, ytr)
    pva = m.predict_proba(Zva)[:, 1]
    return dict(C=C, cv_auc=float(np.nanmax(curve)), cv_curve=curve, folds_one_class=n_skip, val_auc=auc(yva, pva),
                val_brier=float(brier_score_loss(yva, pva)), val_acc=float(((pva > 0.5) == yva).mean()),
                val_yes_rate=float((pva > 0.5).mean())), (objs, m), pva


def rank_key(r):
    """Ties: earlier layer (ENC earliest), then static over temporal."""
    lay = -1 if r["loc"] == "ENC" else r["layer"]
    return (-round(r["val_auc"], 12), lay, 0 if r["fs"] == "static" else 1, {"ENC": 0, "VIS": 1, "Q": 2}[r["loc"]])


def shuffle_within_clip(y, groups, seed=0):
    rng = np.random.default_rng(seed); y2 = y.copy()
    for g in sorted(set(groups)):
        idx = np.where(groups == g)[0]; y2[idx] = y[rng.permutation(idx)]
    return y2


def sha(obj):
    return hashlib.sha256(pickle.dumps(obj)).hexdigest()


# ---------------- native scores (train KP, val D3), order-averaged at the frozen view
def native(files, peds, cue):
    c = pd.concat([pd.read_parquet(f) for f in files]).set_index("key").s
    return np.array([(c[f"{p}|P|{cue}|{VIEW[cue]}|YN"] + c[f"{p}|P|{cue}|{VIEW[cue]}|NY"]) / 2 for p in peds])


NAT = {"train": [os.path.join(SOR, "outputs", f"KP{x}_qwen", f"scores_KP{x}_qwen.parquet") for x in "abcd"],
       "val": [os.path.join(SOR, "outputs", "d3_qwen", "v1", "D3_qwen", "scores_D3_qwen.parquet")]}

ptr, pva = list(cues["train"].index), list(cues["val"].index)
gtr = cues["train"]["clip"].values
results = json.load(open(os.path.join(OUT, "results.json"))) if os.path.exists(os.path.join(OUT, "results.json")) else {}
os.makedirs(os.path.join(OUT, "models"), exist_ok=True)

for cue in CUES:
    t0 = time.time()
    ytr = cues["train"][LABEL[cue]].values.astype(int); yva = cues["val"][LABEL[cue]].values.astype(int)
    want_tr = {key(p, cue) for p in ptr} | {key(p, VIS_CUE[cue]) for p in ptr}
    want_va = {key(p, cue) for p in pva} | {key(p, VIS_CUE[cue]) for p in pva}
    Ftr, Fva = load_feats("train", want_tr), load_feats("val", want_va)
    assert len(Ftr) == len(want_tr) and len(Fva) == len(want_va), (cue, len(Ftr), len(want_tr), len(Fva), len(want_va))
    say(f"[{cue}] train n={len(ptr)} pos={ytr.mean():.3f}; val n={len(pva)} pos={yva.mean():.3f}; features loaded")
    R = dict(n_train=len(ptr), n_val=len(pva), prev_train=float(ytr.mean()), prev_val=float(yva.mean()), grid=[], shuffled=[])
    # native reference (val), native + Platt (1-D LR on train)
    ntr, nva = native(NAT["train"], ptr, cue), native(NAT["val"], pva, cue)
    platt = LogisticRegression(C=1e6, max_iter=5000).fit(ntr[:, None], ytr); pn = platt.predict_proba(nva[:, None])[:, 1]
    R["native"] = dict(val_auc=auc(yva, nva), val_auc_platt=auc(yva, pn), val_brier_platt=float(brier_score_loss(yva, pn)),
                       val_yes_rate_raw=float((nva > 0).mean()), val_acc_platt=float(((pn > 0.5) == yva).mean()))
    fitted = {}
    for combo in combos():
        Xtr, Xva = matrix(Ftr, ptr, cue, combo), matrix(Fva, pva, cue, combo)
        r, obj, p = fit_eval(Xtr, ytr, gtr, Xva, yva)
        r.update(loc=combo[0], layer=combo[1], fs=combo[2], dim=int(Xtr.shape[1]))
        R["grid"].append(r); fitted[combo] = (obj, p)
        if not A.no_shuffle:
            ysh = shuffle_within_clip(ytr, gtr, 0)
            rs, _, _ = fit_eval(Xtr, ysh, gtr, Xva, yva)
            rs.update(loc=combo[0], layer=combo[1], fs=combo[2]); R["shuffled"].append(rs)
        say(f"[{cue}] {combo} C={r['C']:.4g} cv={r['cv_auc']:.3f} val={r['val_auc']:.3f}"
            + ("" if A.no_shuffle else f" | shuffled val={rs['val_auc']:.3f}"))
    g = sorted(R["grid"], key=rank_key)
    sel = lambda rows: {k: rows[0][k] for k in ["loc", "layer", "fs", "C", "cv_auc", "val_auc", "val_brier", "val_acc", "val_yes_rate"]}
    R["primary"] = sel(g)
    R["ENC_best"] = sel([r for r in g if r["loc"] == "ENC"])
    R["VIS_best"] = sel([r for r in g if r["loc"] == "VIS"])
    R["Q_best"] = sel([r for r in g if r["loc"] == "Q"])
    if not A.no_shuffle:
        R["shuffled_primary"] = sel(sorted(R["shuffled"], key=rank_key))   # same pipeline AND selection, on shuffled train labels
    hashes = {}
    for name in ["primary", "ENC_best", "VIS_best", "Q_best"]:
        s = R[name]; combo = (s["loc"], s["layer"], s["fs"])
        (objs, m), p = fitted[combo]
        fn = os.path.join(OUT, "models", f"{cue}_{name}.pkl")
        pickle.dump(dict(combo=combo, scaler=objs[0], pca=objs[1], lr=m), open(fn, "wb"))
        hashes[name] = hashlib.sha256(open(fn, "rb").read()).hexdigest()
        np.save(os.path.join(OUT, "models", f"{cue}_{name}_pval.npy"), p)
    R["model_sha256"] = hashes
    # box-motion baselines (walking): G10, G6 alone (scaler + LR, same C grid/CV), and primary probe + G10 / + G6
    if cue == "walking":
        for gname, gcols in [("G10", G10), ("G6", G6)]:
            Gtr, Gva = cues["train"][gcols].values.astype(float), cues["val"][gcols].values.astype(float)
            rg, objg, _ = fit_eval(Gtr, ytr, gtr, Gva, yva, no_pca=True)
            combo = (R["primary"]["loc"], R["primary"]["layer"], R["primary"]["fs"])
            rpg, objpg, _ = fit_eval(matrix(Ftr, ptr, cue, combo), ytr, gtr, matrix(Fva, pva, cue, combo), yva, Gtr, Gva)
            R[gname] = {k: rg[k] for k in ["C", "cv_auc", "val_auc", "val_brier"]}
            R[f"primary+{gname}"] = {k: rpg[k] for k in ["C", "cv_auc", "val_auc", "val_brier"]}
            for nm, ob in [(gname, objg), (f"primary+{gname}", objpg)]:
                fn = os.path.join(OUT, "models", f"walking_{nm}.pkl")
                pickle.dump(dict(scaler=ob[0][0], pca=ob[0][1], gscaler=ob[0][2], lr=ob[1]), open(fn, "wb"))
                R["model_sha256"][nm] = hashlib.sha256(open(fn, "rb").read()).hexdigest()
    R["secs"] = time.time() - t0
    results[cue] = R
    json.dump(results, open(os.path.join(OUT, "results.json"), "w"), indent=1, default=float)
    say(f"[{cue}] PRIMARY {R['primary']} | native val {R['native']['val_auc']:.3f} | {R['secs']/60:.1f} min")
    del Ftr, Fva

say("done", list(results))
