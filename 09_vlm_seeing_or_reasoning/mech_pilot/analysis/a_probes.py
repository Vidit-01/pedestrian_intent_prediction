"""Experiment A (CPU): layer x temporal-group x token-group linear probes for the five cues.
Fit on PIE train only (C by GroupKFold(5) by clip), evaluate on val with clip-bootstrap CIs, within-clip label-shuffle
control, pre-specified dynamic-vs-static contrasts D1, D2 (EXPERIMENT_CONFIG.md section 5).
  python mech_pilot/analysis/a_probes.py <dir with A_g*_*.npz and a_scores_g*.jsonl>"""
import glob, json, os, sys, time
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

HERE = os.path.dirname(os.path.abspath(__file__))
MP = os.path.join(HERE, "..")
SOR = os.environ.get("MP_SOR", os.path.join(MP, "..", "seeing_or_reasoning"))
RES = os.environ.get("MP_RES", os.path.join(MP, "results"))
CUES = ["walking", "looking", "crosswalk", "signal", "intersection"]
COL = dict(walking="walking", looking="looking", crosswalk="crosswalk_C", signal="signal_S", intersection="intersection")
KEYS6 = ["cross"] + CUES
NL, T = 37, 8
CGRID = np.logspace(-4, 2, 7)
B = 1000


def load(d):
    keys, V, L, cnt = [], [], [], []
    for p in sorted(glob.glob(os.path.join(d, "A_g*_*.npz"))):
        z = np.load(p)
        keys += list(z["keys"]); V.append(z["V"]); L.append(z["L"]); cnt.append(z["cnt"])
    V, L, cnt = np.concatenate(V), np.concatenate(L), np.concatenate(cnt)
    sc = pd.DataFrame([json.loads(l) for p in sorted(glob.glob(os.path.join(d, "a_scores_g*.jsonl"))) for l in open(p)])
    return np.array(keys), V, L, cnt, sc


def labels(keys):
    rows = []
    for s in ("train", "val"):
        c = pd.read_csv(os.path.join(SOR, f"cues_{s}.csv"))
        c["split"] = s
        rows.append(c)
    c = pd.concat(rows).set_index(["split", "track_id"])
    idx = [tuple(k.split("|")) for k in keys]
    df = c.loc[idx].reset_index()
    return df


def features(V, L, cnt, ell, loc):
    """loc: ('person'|'scene', t) / ('person_pool'|'scene_pool', None) / ('final_cross'|'final_own', cue)."""
    kind, arg = loc
    if kind in ("person", "scene"):
        return V[:, ell, arg, 0 if kind == "person" else 1].astype(np.float32)
    if kind in ("person_pool", "scene_pool"):
        g = 0 if kind == "person_pool" else 1
        w = cnt[:, :, g].astype(np.float32)
        w = w / w.sum(1, keepdims=True)
        return (V[:, ell, :, g].astype(np.float32) * w[:, :, None]).sum(1)
    if kind == "temporal":
        x = V[:, ell, :, 0].astype(np.float32)
        return np.concatenate([x.mean(1), np.abs(np.diff(x, axis=1)).mean(1), x[:, -1] - x[:, 0]], 1)
    if kind == "final_cross":
        return L[:, 0, ell].astype(np.float32)
    if kind == "final_own":
        return L[:, KEYS6.index(arg), ell].astype(np.float32)
    raise ValueError(kind)


def auc(y, s):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, s))


def boot_auc(y, s, W):
    """Weighted AUC for every bootstrap weight row of W [B, n] (clip multiplicities expanded to tracks)."""
    o = np.argsort(s, kind="mergesort")
    ys, Ws = y[o], W[:, o]
    neg = Ws * (ys == 0)
    pos = Ws * (ys == 1)
    cneg = np.cumsum(neg, 1) - neg
    num = (pos * cneg).sum(1)
    den = pos.sum(1) * neg.sum(1)
    return np.where(den > 0, num / np.maximum(den, 1e-12), np.nan)


def shuffle_within(y, groups, seed):
    rng = np.random.default_rng(seed)
    y2 = y.copy()
    for g in np.unique(groups):
        i = np.where(groups == g)[0]
        y2[i] = y[rng.permutation(i)]
    return y2


def fit_location(X, tr, va, Y, groups, n_perm_peak=0):
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(X[tr])
    Z = sc.transform(X)
    pca = PCA(n_components=min(256, len(tr) - 1, X.shape[1]), random_state=0).fit(Z[tr])
    Z = pca.transform(Z)
    Ztr, Zva = Z[tr], Z[va]
    out = {}
    gkf = list(GroupKFold(5).split(Ztr, Y[CUES[0]][tr], groups[tr]))
    for c in CUES:
        y = Y[c]
        ytr = y[tr]
        cv = []
        for C in CGRID:
            f = []
            for a, b in gkf:
                if len(np.unique(ytr[b])) < 2 or len(np.unique(ytr[a])) < 2:
                    continue
                m = LogisticRegression(C=C, max_iter=5000).fit(Ztr[a], ytr[a])
                f.append(auc(ytr[b], m.decision_function(Ztr[b])))
            cv.append(np.mean(f) if f else np.nan)
        bi = int(np.nanargmax(cv))
        C = CGRID[bi]
        m = LogisticRegression(C=C, max_iter=5000).fit(Ztr, ytr)
        pv = m.decision_function(Zva)
        ysh = shuffle_within(ytr, groups[tr], 0)
        psh = LogisticRegression(C=C, max_iter=5000).fit(Ztr, ysh).decision_function(Zva)
        out[c] = dict(C=float(C), cv_auc=float(cv[bi]), val_pred=pv.astype(np.float32), shuf_pred=psh.astype(np.float32))
    return out


def run_layer(path, ell, tr, va, Y, groups, locs):
    V, L, cnt = (np.load(os.path.join(path, n_ + ".npy"), mmap_mode="r") for n_ in ("V", "L", "cnt"))
    res = {}
    for loc in locs:
        if loc[0] == "final_own":
            for c in CUES:
                X = features(V, L, cnt, ell, ("final_own", c))
                r = fit_location(X, tr, va, {c: Y[c]} | {k: Y[k] for k in CUES if k != c}, groups)
                res[(ell, "final_own", None, c)] = r[c]
            continue
        X = features(V, L, cnt, ell, loc)
        r = fit_location(X, tr, va, Y, groups)
        for c in CUES:
            res[(ell, loc[0], loc[1], c)] = r[c]
    return res


def main(d):
    t0 = time.time()
    keys, V, L, cnt, sc = load(d)
    df = labels(keys)
    tr = np.where(df.split == "train")[0]
    va = np.where(df.split == "val")[0]
    Y = {c: df[COL[c]].astype(int).values for c in CUES}
    groups = df["clip"].values
    print("loaded", V.shape, L.shape, "train", len(tr), "val", len(va), f"{time.time() - t0:.0f}s")
    cache = os.environ.get("MP_CACHE", os.path.join(d, "A_all"))
    if not os.path.exists(os.path.join(cache, "V.npy")):
        os.makedirs(cache, exist_ok=True)
        for n_, a_ in (("V", V), ("L", L), ("cnt", cnt)):
            np.save(os.path.join(cache, n_ + ".npy"), a_)
    del V, L
    locs = ([("person", t) for t in range(T)] + [("scene", t) for t in range(T)] +
            [("person_pool", None), ("scene_pool", None), ("final_cross", None), ("final_own", None)])
    jobs = [(ell, locs + ([("temporal", None)] if ell % 2 == 0 else [])) for ell in range(NL)]
    outs = Parallel(n_jobs=int(os.environ.get("MP_JOBS", "14")), verbose=5)(delayed(run_layer)(cache, ell, tr, va, Y, groups, lc) for ell, lc in jobs)
    R = {}
    for o in outs:
        R.update(o)
    # clip bootstrap weights on val (shared by every location -> paired contrasts)
    yv_clip = groups[va]
    uc = np.unique(yv_clip)
    rng = np.random.default_rng(0)
    draw = rng.integers(0, len(uc), size=(B, len(uc)))
    mult = np.stack([np.bincount(r, minlength=len(uc)) for r in draw])            # [B, n_clips]
    ci = {c: i for i, c in enumerate(uc)}
    W = mult[:, [ci[c] for c in yv_clip]].astype(np.float64)                        # [B, n_val]
    rows, boots = [], {}
    for (ell, kind, t, c), r in R.items():
        y = Y[c][va]
        a = auc(y, r["val_pred"])
        bs = boot_auc(y, r["val_pred"].astype(np.float64), W)
        boots[(ell, kind, t, c)] = bs
        rows.append(dict(cue=c, layer=ell, group=kind, t=-1 if t is None else t, C=r["C"], cv_auc=r["cv_auc"], val_auc=a,
                         lo=float(np.nanpercentile(bs, 2.5)), hi=float(np.nanpercentile(bs, 97.5)),
                         shuf_auc=auc(y, r["shuf_pred"])))
    tab = pd.DataFrame(rows).sort_values(["cue", "group", "t", "layer"])
    tab["decodable"] = (tab.lo > 0.5) & (tab.val_auc >= tab.shuf_auc + 0.05)
    os.makedirs(RES, exist_ok=True)
    tab.to_csv(os.path.join(RES, "a_probe_grid.csv"), index=False)
    np.savez_compressed(os.path.join(RES, "a_val_preds.npz"),
                        **{f"{c}|{ell}|{k}|{t}": r["val_pred"] for (ell, k, t, c), r in R.items()})
    # peaks: by train-CV AUC (selection on train), per cue, over the 740 non-temporal locations
    peaks = {}
    for c in CUES:
        g = tab[(tab.cue == c) & (tab.group != "temporal")]
        p = g.loc[g.cv_auc.idxmax()]
        pv = g.loc[g.val_auc.idxmax()]
        peaks[c] = dict(by_train_cv=p.to_dict(), val_argmax_descriptive=pv.to_dict())
    # peak shuffle null (20 within-clip permutations at the train-CV peak)
    z = {n_: np.load(os.path.join(cache, n_ + ".npy"), mmap_mode="r") for n_ in ("V", "L", "cnt")}
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    for c in CUES:
        p = peaks[c]["by_train_cv"]
        loc = (p["group"], None if p["t"] < 0 else int(p["t"])) if p["group"] != "final_own" else ("final_own", c)
        X = features(z["V"], z["L"], z["cnt"], int(p["layer"]), loc)
        s_ = StandardScaler().fit(X[tr]); Z = s_.transform(X)
        Z = PCA(n_components=min(256, X.shape[1]), random_state=0).fit(Z[tr]).transform(Z)
        null = []
        for sd in range(20):
            ysh = shuffle_within(Y[c][tr], groups[tr], sd)
            null.append(auc(Y[c][va], LogisticRegression(C=p["C"], max_iter=5000).fit(Z[tr], ysh).decision_function(Z[va])))
        peaks[c]["shuffle_null_20"] = dict(mean=float(np.mean(null)), max=float(np.max(null)), sd=float(np.std(null)))
    # native perception score AUC (the model's own yes/no score, full view, mean of orders) on val, with CI
    sc = sc.set_index(sc.split + "|" + sc.ped).loc[keys]
    native = {}
    for c in CUES:
        s = ((sc[f"{c}_YN"] + sc[f"{c}_NY"]) / 2).values[va]
        bs = boot_auc(Y[c][va], s, W)
        native[c] = dict(auc=auc(Y[c][va], s), lo=float(np.nanpercentile(bs, 2.5)), hi=float(np.nanpercentile(bs, 97.5)))
    # D1, D2 (paired over the shared bootstrap)
    dyn, sta = ["walking", "looking"], ["crosswalk", "signal", "intersection"]

    def stat(fn):
        per = {c: fn(c) for c in CUES}                                                # each: (point, boot[B])
        pt = np.mean([per[c][0] for c in dyn]) - np.mean([per[c][0] for c in sta])
        bt = np.mean([per[c][1] for c in dyn], 0) - np.mean([per[c][1] for c in sta], 0)
        return per, pt, bt

    def rho(c):
        pts, bss = [], []
        for ell in range(1, NL):
            a = tab[(tab.cue == c) & (tab.layer == ell)]
            pp = a[a.group == "person_pool"].val_auc.iloc[0] - a[a.group == "scene_pool"].val_auc.iloc[0]
            pts.append(pp)
            bss.append(boots[(ell, "person_pool", None, c)] - boots[(ell, "scene_pool", None, c)])
        return float(np.mean(pts)), np.mean(bss, 0)

    def gamma(c):
        pts, bss = [], []
        for ell in range(0, NL, 2):
            a = tab[(tab.cue == c) & (tab.layer == ell)]
            pts.append(a[a.group == "temporal"].val_auc.iloc[0] - a[a.group == "person_pool"].val_auc.iloc[0])
            bss.append(boots[(ell, "temporal", None, c)] - boots[(ell, "person_pool", None, c)])
        return float(np.mean(pts)), np.mean(bss, 0)
    tests = {}
    for name, fn in (("D1_region", rho), ("D2_temporal_gain", gamma)):
        per, pt, bt = stat(fn)
        p_one = float((1 + np.sum(bt <= 0)) / (B + 1))
        tests[name] = dict(per_cue={c: dict(point=v[0], lo=float(np.nanpercentile(v[1], 2.5)), hi=float(np.nanpercentile(v[1], 97.5)))
                                    for c, v in per.items()},
                           contrast=float(pt), lo=float(np.nanpercentile(bt, 2.5)), hi=float(np.nanpercentile(bt, 97.5)), p_one_sided=p_one)
    ps = sorted(tests, key=lambda k: tests[k]["p_one_sided"])
    for i, k in enumerate(ps):
        tests[k]["p_holm"] = min(1.0, max(tests[kk]["p_one_sided"] * (len(ps) - j) for j, kk in enumerate(ps[:i + 1])))
    # D3 depth: train-CV peak layer of person_pool per cue
    d3 = {c: int(tab[(tab.cue == c) & (tab.group == "person_pool")].sort_values("cv_auc").layer.iloc[-1]) for c in CUES}
    # steering directions (train only): mean difference and probe weight mapped to the residual space, unit norm,
    # for every cue x layer x {person_pool, scene_pool, final_own, final_cross}
    from sklearn.decomposition import PCA as _PCA
    dirs = {}
    for c in CUES:
        for kind in ("person_pool", "scene_pool", "final_own", "final_cross"):
            for ell in range(NL):
                loc = ("final_own", c) if kind == "final_own" else (kind, None)
                X = features(z["V"], z["L"], z["cnt"], ell, loc)
                y = Y[c][tr]
                md = X[tr][y == 1].mean(0) - X[tr][y == 0].mean(0)
                s_ = StandardScaler().fit(X[tr]); Z = s_.transform(X[tr])
                pc = _PCA(n_components=min(256, X.shape[1]), random_state=0).fit(Z)
                Cb = float(tab[(tab.cue == c) & (tab.layer == ell) & (tab.group == kind)].C.iloc[0])
                m = LogisticRegression(C=Cb, max_iter=5000).fit(pc.transform(Z), y)
                w = (pc.components_.T @ m.coef_[0]) / s_.scale_
                dirs[f"{c}|{kind}|{ell}|md"] = (md / np.linalg.norm(md)).astype(np.float32)
                dirs[f"{c}|{kind}|{ell}|lr"] = (w / np.linalg.norm(w)).astype(np.float32)
                dirs[f"{c}|{kind}|{ell}|norm"] = np.float32(np.linalg.norm(X[tr], axis=1).mean())
    np.savez_compressed(os.path.join(RES, "a_directions_train.npz"), **dirs)
    summ = dict(n_train=len(tr), n_val=len(va), n_val_clips=len(uc), peaks=peaks, native_val=native, tests=tests,
                D3_person_pool_peak_layer=d3, minutes=(time.time() - t0) / 60)
    json.dump(summ, open(os.path.join(RES, "a_summary.json"), "w"), indent=1, default=float)
    print(json.dumps({k: summ[k] for k in ("tests", "D3_person_pool_peak_layer", "native_val")}, indent=1, default=float))


if __name__ == "__main__":
    main(sys.argv[1])
