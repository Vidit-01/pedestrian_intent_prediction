"""SCR analysis (prereg_scr.md, committed 12ac970 before this script ran). CPU only, existing outputs only.
Steps A-E, families F1 (H1-H3, Holm) and F2 (H4). Writes scr/outputs/{scr_results.json, predictions_*.csv, scr_log.txt}.
"""
import hashlib, json, os, pickle, sys, time
import numpy as np, pandas as pd
from scipy.optimize import minimize
from scipy.stats import rankdata
from sklearn.model_selection import GroupKFold

H = os.path.dirname(os.path.abspath(__file__)); P = os.path.dirname(H); PR = os.path.join(P, "probe")
OUT = os.path.join(H, "outputs"); os.makedirs(OUT, exist_ok=True)
FZ = json.load(open(os.path.join(H, "frozen_scr.json")))
sha = lambda f: hashlib.sha256(open(f, "rb").read()).hexdigest()
for k, rel in FZ["input_paths"].items():                      # data validity: inputs unchanged since the freeze
    assert sha(os.path.join(P, rel)) == FZ["input_sha256"][k], f"input changed since freeze: {k}"

# ---- probe-study definitions (stage5_eval data section), log redirected
src5 = open(os.path.join(PR, "stage5_eval.py"), encoding="utf-8").read()
src5 = src5[:src5.index("H1H2 = dict(pie={}, jaad={})")]
src5 = src5.replace('LOG = open(os.path.join(OUT, "stage5_log.txt"), "a")', f'LOG = open({os.path.join(OUT, "scr_log.txt")!r}, "a")')
NS = {"__file__": os.path.join(PR, "stage5_eval.py"), "__name__": "stage5_defs"}
exec(compile(src5, "stage5_defs", "exec"), NS)
g, say, auc, boot_draws, holm, sig = NS["g"], NS["say"], NS["auc"], NS["boot_draws"], NS["holm"], NS["sig"]
SOR, JD = NS["SOR"], NS["JD"]
cues_pie, cj, pte, pj, ptr, gtr = NS["cues_pie"], NS["cj"], NS["pte"], NS["pj"], NS["ptr"], NS["gtr"]
native_jaad, native_pie, SELP, apply_obj = NS["native_jaad"], NS["native_pie"], NS["SEL"], NS["apply"]
sys.path.insert(0, os.path.join(SOR, "src"))
from stageB import fit_lr_grouped  # noqa: E402
assert np.allclose(np.logspace(-3, 2, 11), FZ["reader"]["C_grid"])

CUES = ["walking", "signal", "crosswalk", "looking", "intersection"]   # reader input order
PRIM = ["walking", "signal", "crosswalk"]
TRUE = {"walking": "walking", "signal": "signal_S", "crosswalk": "crosswalk_C", "looking": "looking", "intersection": "intersection"}
V7 = FZ["views"]["qwen7b"]
logit = lambda p: np.log(np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6) / (1 - np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)))
RES = dict(prereg_commit="12ac970")
t00 = time.time()

# ------------------------------------------------------------------ data
S = os.path.join(P, "scale_7b")
AP3 = pd.read_csv(os.path.join(SOR, "analysis_predictions_test.csv"), keep_default_na=False).set_index("track_id").loc[pte]
AP7 = pd.read_csv(os.path.join(S, "val_rushabh", "study7b", "analysis_predictions_test.csv"), keep_default_na=False).set_index("track_id").loc[pte]
JP3 = pd.read_csv(os.path.join(JD, "results", "predictions_test.csv"), keep_default_na=False).set_index("track_id").loc[pj]
JP7 = pd.read_csv(os.path.join(S, "jaad7b", "results", "predictions_test.csv"), keep_default_na=False).set_index("track_id").loc[pj]
PP = pd.read_csv(os.path.join(PR, "outputs", "stage5", "predictions_pie_probe.csv"), index_col=0).loc[pte]
PJ = pd.read_csv(os.path.join(PR, "outputs", "stage5", "predictions_jaad_probe.csv"), index_col=0).loc[pj]
cva = pd.read_csv(os.path.join(SOR, "cues_val.csv")).sort_values(["clip", "track_id"]).set_index("track_id"); pva = list(cva.index)
y_te, clip_te = cues_pie["test"].label.values.astype(int), cues_pie["test"]["clip"].values
y_tr, y_va = cues_pie["train"].label.values.astype(int), cva.label.values.astype(int)
y_j, clip_j = cj.label.values.astype(int), cj["clip"].values
for A in (AP3, AP7):
    assert np.array_equal(A.label.values.astype(int), y_te)
for A in (JP3, JP7):
    assert np.array_equal(A.label.values.astype(int), y_j)
assert np.array_equal(AP3.R1_cues.values, AP7.R1_cues.values) and np.allclose(AP3.G.values, AP7.G.values)

NAT3 = dict(train={c: g["native"](g["NAT"]["train"], ptr, c) for c in CUES}, val={c: g["native"](g["NAT"]["val"], pva, c) for c in CUES},
            test={c: AP3[f"s_{c}"].values.astype(float) for c in CUES}, jaad={c: native_jaad(pj, c) for c in CUES})
for c in CUES:
    assert np.allclose(native_pie(pte, c), NAT3["test"][c], atol=1e-9), c
    assert np.allclose(JP3[f"s_{c}"].values.astype(float), NAT3["jaad"][c], atol=1e-9), c
    assert np.allclose(PP[f"native_{c}"].values, NAT3["test"][c], atol=1e-9), c
v7 = pd.read_parquet(os.path.join(S, "val_rushabh", "outputs", "merged", "scores_V7_D3.parquet")).set_index("key").s
NAT7 = dict(val={c: np.array([(v7[f"{p}|P|{c}|{V7[c]}|YN"] + v7[f"{p}|P|{c}|{V7[c]}|NY"]) / 2 for p in pva]) for c in CUES},
            test={c: AP7[f"s_{c}"].values.astype(float) for c in CUES}, jaad={c: JP7[f"s_{c}"].values.astype(float) for c in CUES})
for d in (NAT3, NAT7):
    for sp in d:
        assert all(np.isfinite(d[sp][c]).all() for c in CUES), sp
say(f"[SCR] data ok: train {len(ptr)}, val {len(pva)} ({cva['clip'].nunique()} clips), test {len(pte)}, JAAD {len(pj)}")

# ------------------------------------------------------------------ probe features (frozen primaries)
OBJ = {}
for c in CUES:
    fn = os.path.join(PR, "outputs", "stage4", "models", f"{c}_primary.pkl")
    assert sha(fn) == SELP[c]["model_sha256"]["primary"], c
    OBJ[c] = pickle.load(open(fn, "rb"))
want = lambda peds, cs: {g["key"](p, c) for p in peds for c in cs} | {g["key"](p, g["VIS_CUE"][c]) for p in peds for c in cs}
X = {}
for split, peds, cs in (("train", ptr, CUES), ("val", pva, PRIM), ("test", pte, PRIM), ("jaad_all", pj, PRIM)):
    t0 = time.time(); F = g["load_feats"](split, want(peds, cs))
    X[split] = {c: g["matrix"](F, peds, c, tuple(OBJ[c]["combo"])) for c in cs}
    del F
    say(f"[SCR] features {split}: {', '.join(f'{c} {X[split][c].shape}' for c in cs)} | {(time.time() - t0) / 60:.1f} min")
X["jaad"] = X.pop("jaad_all")
# validity: frozen objects on recomputed features reproduce the stored test / JAAD primary predictions
for c in PRIM:
    assert np.allclose(apply_obj(OBJ[c], X["test"][c]), PP[f"{c}_primary"].values, atol=1e-6), c
    assert np.allclose(apply_obj(OBJ[c], X["jaad"][c]), PJ[f"{c}_primary"].values, atol=1e-6), c
say("[SCR] frozen probes reproduce stored PIE test and JAAD primary predictions")

# ------------------------------------------------------------------ cross-fitted train probe probabilities (A3 procedure)
FOLDS = list(GroupKFold(5).split(np.zeros(len(ptr)), y_tr, gtr))
OOF = {}
for c in CUES:
    yc = cues_pie["train"][g["LABEL"][c]].values.astype(int); C = float(OBJ[c]["lr"].C); oof = np.full(len(ptr), np.nan)
    for a, b in FOLDS:
        Za, (Zb,), _ = g["fit_transform"](X["train"][c][a], [X["train"][c][b]])
        oof[b] = g["lr"](C).fit(Za, yc[a]).predict_proba(Zb)[:, 1]
    OOF[c] = oof
o6 = pd.read_csv(os.path.join(PR, "outputs", "stage6", "oof_probe_train.csv")).set_index("track_id").loc[ptr]
for c in PRIM:
    md = float(np.abs(o6[f"oof_{c}"].values - OOF[c]).max())
    assert md < 1e-6, (c, md)
say("[SCR] cross-fitted train probe probabilities reproduce A3 (stage6 oof_probe_train.csv); looking/intersection added")


# ------------------------------------------------------------------ anchored probe
def fit_anchor(Z, s, y, lam):
    """logit p = a*s + b + beta.Z ; minimise sum logloss + lam/2 ||beta||^2 (a, b unpenalised)."""
    D = np.column_stack([s, np.ones(len(s)), Z]); y = y.astype(float)
    pen = np.r_[0.0, 0.0, np.full(Z.shape[1], lam)]

    def f(t):
        eta = D @ t
        l = np.logaddexp(0, eta).sum() - y @ eta + 0.5 * (pen * t * t).sum()
        return l, D.T @ (sig(eta) - y) + pen * t
    r = minimize(f, np.zeros(D.shape[1]), jac=True, method="L-BFGS-B", options=dict(maxiter=50000, maxfun=100000, gtol=1e-7))
    return r.x, dict(converged=bool(r.success), nit=int(r.nit), message=str(r.message))


def pred_anchor(t, Z, s):
    return sig(np.column_stack([s, np.ones(len(s)), Z]) @ t)


def pcs(c, Xs):
    o = OBJ[c]; return o["pca"].transform(o["scaler"].transform(Xs))


LAM = np.array(FZ["anchored_probe"]["lambda_grid"])
ANC, ANC_P, LCURVE = {}, {}, {}
lab = dict(train=lambda c: cues_pie["train"][g["LABEL"][c]].values.astype(int), val=lambda c: cva[g["LABEL"][c]].values.astype(int),
           test=lambda c: cues_pie["test"][g["LABEL"][c]].values.astype(int), jaad=lambda c: cj[c].values.astype(int))
for c in PRIM:
    Zs = {sp: pcs(c, X[sp][c]) for sp in ("train", "val", "test", "jaad")}
    curve = []
    for lam in LAM:
        th, info = fit_anchor(Zs["train"], NAT3["train"][c], lab["train"](c), lam)
        pv, pt_, pjj = (pred_anchor(th, Zs[sp], NAT3[sp][c]) for sp in ("val", "test", "jaad"))
        curve.append(dict(lam=float(lam), val_auc=auc(lab["val"](c), pv), pie_test_auc=auc(lab["test"](c), pt_), jaad_auc=auc(lab["jaad"](c), pjj),
                          a=float(th[0]), b=float(th[1]), beta_norm=float(np.linalg.norm(th[2:])), **info))
    va = np.array([r["val_auc"] for r in curve])
    k = int(np.flatnonzero(va == va.max()).max())            # ties -> larger lambda
    lam_star = float(LAM[k])
    th, info = fit_anchor(Zs["train"], NAT3["train"][c], lab["train"](c), lam_star)
    ANC_P[c] = {sp: pred_anchor(th, Zs[sp], NAT3[sp][c]) for sp in ("val", "test", "jaad")}
    # cross-fitted train (same folds as A3; scaler+PCA refitted per fold)
    yc, oof = lab["train"](c), np.full(len(ptr), np.nan); conv = []
    for a, b in FOLDS:
        Za, (Zb,), _ = g["fit_transform"](X["train"][c][a], [X["train"][c][b]])
        tf, inf = fit_anchor(Za, NAT3["train"][c][a], yc[a], lam_star); conv.append(inf["converged"])
        oof[b] = pred_anchor(tf, Zb, NAT3["train"][c][b])
    ANC_P[c]["train_oof"] = oof
    LCURVE[c] = curve
    ANC[c] = dict(lambda_selected=lam_star, val_auc_selected=float(va[k]), full_fit=dict(a=float(th[0]), b=float(th[1]), beta_norm=float(np.linalg.norm(th[2:])), **info),
                  crossfit_converged=conv, oof_train_auc=auc(yc, oof), frozen_probe_C=float(OBJ[c]["lr"].C),
                  native_val_auc=auc(lab["val"](c), NAT3["val"][c]), frozen_probe_val_auc=auc(lab["val"](c), apply_obj(OBJ[c], X["val"][c])))
    say(f"[SCR] anchored {c}: lambda* {lam_star:g} (val AUC {va[k]:.4f}; native {ANC[c]['native_val_auc']:.4f}, frozen probe {ANC[c]['frozen_probe_val_auc']:.4f}) | "
        f"a {th[0]:.3f} |beta| {np.linalg.norm(th[2:]):.3f} | conv {info['converged']} / folds {conv} | OOF train AUC {ANC[c]['oof_train_auc']:.3f}")
RES["anchored_probe"] = dict(selection=ANC, lambda_curve=LCURVE)

# ------------------------------------------------------------------ SCR readers
INP = {  # name -> {split: matrix [n, 5]} in CUES order
    "SCR_probe_3B": dict(fit=np.column_stack([logit(OOF["walking"]), logit(OOF["signal"]), logit(OOF["crosswalk"]), NAT3["train"]["looking"], NAT3["train"]["intersection"]]),
                         test=np.column_stack([logit(PP.walking_primary), logit(PP.signal_primary), logit(PP.crosswalk_primary), NAT3["test"]["looking"], NAT3["test"]["intersection"]]),
                         jaad=np.column_stack([logit(PJ.walking_primary), logit(PJ.signal_primary), logit(PJ.crosswalk_primary), NAT3["jaad"]["looking"], NAT3["jaad"]["intersection"]])),
    "SCR_probe_all_3B": dict(fit=np.column_stack([logit(OOF[c]) for c in CUES]), test=np.column_stack([logit(PP[f"{c}_primary"]) for c in CUES]),
                             jaad=np.column_stack([logit(PJ[f"{c}_primary"]) for c in CUES])),
    "SCR_native_3B": dict(fit=np.column_stack([NAT3["train"][c] for c in CUES]), test=np.column_stack([NAT3["test"][c] for c in CUES]),
                          jaad=np.column_stack([NAT3["jaad"][c] for c in CUES])),
    "SCR_anchored_3B": dict(fit=np.column_stack([logit(ANC_P["walking"]["train_oof"]), logit(ANC_P["signal"]["train_oof"]), logit(ANC_P["crosswalk"]["train_oof"]),
                                                 NAT3["train"]["looking"], NAT3["train"]["intersection"]]),
                            test=np.column_stack([logit(ANC_P["walking"]["test"]), logit(ANC_P["signal"]["test"]), logit(ANC_P["crosswalk"]["test"]),
                                                  NAT3["test"]["looking"], NAT3["test"]["intersection"]]),
                            jaad=np.column_stack([logit(ANC_P["walking"]["jaad"]), logit(ANC_P["signal"]["jaad"]), logit(ANC_P["crosswalk"]["jaad"]),
                                                  NAT3["jaad"]["looking"], NAT3["jaad"]["intersection"]])),
    "SCR_native_7B": dict(fit=np.column_stack([NAT7["val"][c] for c in CUES]), test=np.column_stack([NAT7["test"][c] for c in CUES]),
                          jaad=np.column_stack([NAT7["jaad"][c] for c in CUES])),
}
FITSET = {k: ("train", y_tr, gtr, cues_pie["train"]) for k in INP} | {"SCR_native_7B": ("val", y_va, cva["clip"].values, cva)}
for k, v in INP.items():
    for sp, M in v.items():
        assert np.isfinite(M).all(), (k, sp)
READ, COEF = {}, {}
SCORES_PIE, SCORES_J = {}, {}
for k, v in INP.items():
    fs, yf, gf, tab = FITSET[k]
    m, info = fit_lr_grouped(v["fit"], yf, gf); READ[k] = m
    sc, lrm = m.named_steps["standardscaler"], m.named_steps["logisticregression"]
    raw = lrm.coef_[0] / sc.scale_
    COEF[k] = dict(fit_set=fs, n=int(len(yf)), C=info["C"], cv_auc=info["cv_auc"], features=CUES,
                   coef_std=lrm.coef_[0].tolist(), coef_raw=raw.tolist(), intercept_raw=float(lrm.intercept_[0] - (raw * sc.mean_).sum()),
                   true_cue_direction=[int(np.sign(auc(yf, tab[TRUE[c]].values.astype(int)) - 0.5)) for c in CUES],
                   true_cue_auc=[auc(yf, tab[TRUE[c]].values.astype(int)) for c in CUES],
                   input_univariate_auc=[auc(yf, v["fit"][:, i]) for i in range(5)])
    COEF[k]["sign_disagrees_with_true_direction"] = [CUES[i] for i in range(5) if np.sign(COEF[k]["coef_std"][i]) != COEF[k]["true_cue_direction"][i]]
    SCORES_PIE[k] = m.predict_proba(v["test"])[:, 1]; SCORES_J[k] = m.predict_proba(v["jaad"])[:, 1]
    say(f"[SCR] reader {k} ({fs}): C {info['C']:g} cv {info['cv_auc']:.3f} | std coef " + ", ".join(f"{c} {b:+.2f}" for c, b in zip(CUES, lrm.coef_[0]))
        + f" | sign vs truth disagrees: {COEF[k]['sign_disagrees_with_true_direction']}")
# 7B test cross-fitted (secondary)
M7t = INP["SCR_native_7B"]["test"]; cf = np.full(len(pte), np.nan); cfC = []
for a, b in GroupKFold(5).split(M7t, y_te, clip_te):
    m, info = fit_lr_grouped(M7t[a], y_te[a], clip_te[a]); cf[b] = m.predict_proba(M7t[b])[:, 1]; cfC.append(info["C"])
SCORES_PIE["SCR_native_7B_cf"] = cf; COEF["SCR_native_7B_cf"] = dict(fit_set="PIE test, 5 clip-grouped outer folds (test cross-fitted)", C_per_fold=cfC)
# A3 readers rebuilt (probabilities, §21.6)
A3p, _ = fit_lr_grouped(np.column_stack([OOF["walking"], OOF["signal"], OOF["crosswalk"], sig(NAT3["train"]["looking"]), sig(NAT3["train"]["intersection"])]), y_tr, gtr)
A3n, _ = fit_lr_grouped(sig(INP["SCR_native_3B"]["fit"]), y_tr, gtr)
SCORES_PIE["A3_learned_probe_3B"] = A3p.predict_proba(np.column_stack([PP.walking_primary, PP.signal_primary, PP.crosswalk_primary, sig(NAT3["test"]["looking"]), sig(NAT3["test"]["intersection"])]))[:, 1]
SCORES_PIE["A3_learned_native_3B"] = A3n.predict_proba(sig(INP["SCR_native_3B"]["test"]))[:, 1]
SCORES_J["A3_learned_probe_3B"] = A3p.predict_proba(np.column_stack([PJ.walking_primary, PJ.signal_primary, PJ.crosswalk_primary, sig(NAT3["jaad"]["looking"]), sig(NAT3["jaad"]["intersection"])]))[:, 1]
SCORES_J["A3_learned_native_3B"] = A3n.predict_proba(sig(INP["SCR_native_3B"]["jaad"]))[:, 1]
S6 = json.load(open(os.path.join(PR, "outputs", "stage6", "stage6_extra.json")))["A3"]
assert abs(auc(y_te, SCORES_PIE["A3_learned_probe_3B"]) - S6["pie"]["R3_learned_probe"]["auc"]) < 1e-9
assert abs(auc(y_te, SCORES_PIE["A3_learned_native_3B"]) - S6["pie"]["R3_learned_native"]["auc"]) < 1e-9
say("[SCR] A3 readers rebuilt; PIE test AUCs reproduce §21.6 exactly")
RES["readers"] = COEF

# references
REF = FZ["reference_columns"]
for tag, A in (("3B", AP3), ("7B", AP7)):
    for name, col in REF[f"pie_{tag}"].items():
        if name in ("R1", "G") and tag == "7B":
            continue
        SCORES_PIE[f"{name}_{tag}" if name not in ("R1", "G") else name] = A[col].values.astype(float)
for tag, A in (("3B", JP3), ("7B", JP7)):
    for name, col in REF["jaad"].items():
        if name in ("R1", "G") and tag == "7B":
            continue
        SCORES_J[f"{name}_{tag}" if name not in ("R1", "G") else name] = A[col].values.astype(float)
assert np.allclose(JP3.R1.values, JP7.R1.values) and np.allclose(JP3.G.values, JP7.G.values)
for d in (SCORES_PIE, SCORES_J):
    for k, v in d.items():
        assert np.isfinite(v).all(), k

# ------------------------------------------------------------------ bootstrap machinery (shared draws, §21)
def fast_auc(y, s):
    npos = y.sum(); nneg = len(y) - npos
    if npos == 0 or nneg == 0:
        return np.nan, 0.0
    r = rankdata(s)
    return (r[y == 1].sum() - npos * (npos + 1) / 2) / (npos * nneg), float(npos * nneg)


def strat_auc(y, s, bins, qual):
    num = den = 0.0
    for k in qual:
        m = bins == k
        a, w = fast_auc(y[m], s[m])
        if w > 0:
            num += a * w; den += w
    return num / den if den > 0 else np.nan


def boot_matrix(y, scores, draws, bins=None, qual=None, subset=None):
    names = list(scores); out = np.full((len(draws), len(names)), np.nan)
    for i, idx in enumerate(draws):
        if subset is not None:
            idx = idx[subset[idx]]
        yy = y[idx]
        for j, n in enumerate(names):
            s = scores[n][idx]
            out[i, j] = strat_auc(yy, s, bins[idx], qual) if bins is not None else fast_auc(yy, s)[0]
    return names, out


def point(y, s, bins=None, qual=None, subset=None):
    if subset is not None:
        y, s, bins = y[subset], s[subset], None if bins is None else bins[subset]
    return strat_auc(y, s, bins, qual) if bins is not None else fast_auc(y, s)[0]


B = FZ["bootstrap"]["B"]


def summarise(y, scores, names, Mx, bins=None, qual=None, subset=None):
    col = {n: j for j, n in enumerate(names)}
    tab = {}
    for n in names:
        v = Mx[:, col[n]]; v = v[np.isfinite(v)]
        tab[n] = dict(auc=float(point(y, scores[n], bins, qual, subset)), ci=[float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))])

    def diff(a, b, two_sided=False, closure=None):
        d = Mx[:, col[a]] - Mx[:, col[b]]; ok = np.isfinite(d); d = d[ok]
        r = dict(diff=float(point(y, scores[a], bins, qual, subset) - point(y, scores[b], bins, qual, subset)),
                 ci=[float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))], p_one_sided=float((1 + (d <= 0).sum()) / (B + 1)), n_boot=int(ok.sum()))
        if two_sided:
            r["p_two_sided"] = float(min(1.0, 2 * min((1 + (d <= 0).sum()), (1 + (d >= 0).sum())) / (B + 1)))
        if closure is not None:
            hi, lo = closure
            den = Mx[:, col[hi]] - Mx[:, col[lo]]; cl = (Mx[:, col[a]] - Mx[:, col[b]]) / den; cl = cl[np.isfinite(cl)]
            den0 = point(y, scores[hi], bins, qual, subset) - point(y, scores[lo], bins, qual, subset)
            r["closure"] = dict(value=float(r["diff"] / den0), ci=[float(np.percentile(cl, 2.5)), float(np.percentile(cl, 97.5))])
        return r
    return tab, diff


draws_pie, draws_j = boot_draws(clip_te), boot_draws(clip_j)
assert len(draws_pie) == B

# ------------------------------------------------------------------ Step A: full PIE test
t0 = time.time()
namesA, MA = boot_matrix(y_te, SCORES_PIE, draws_pie)
tabA, dA = summarise(y_te, SCORES_PIE, namesA, MA)
# cross-check against the probe study's diff_ci on one pair (same draws)
chk = NS["diff_ci"](y_te, SCORES_PIE["SCR_probe_3B"], SCORES_PIE["R0_C2_3B"], None, draws_pie)
assert abs(chk["ci"][0] - dA("SCR_probe_3B", "R0_C2_3B")["ci"][0]) < 1e-9
RES["stepA"] = dict(auc=tabA, diffs={
    "SCR_probe_3B - R0_C2_3B": dA("SCR_probe_3B", "R0_C2_3B"),
    "SCR_probe_3B - SCR_native_3B": dA("SCR_probe_3B", "SCR_native_3B"),
    "R1 - SCR_probe_3B": dA("R1", "SCR_probe_3B"),
    "SCR_probe_3B - R3a_3B (closure to R1)": dA("SCR_probe_3B", "R3a_3B", closure=("R1", "R3a_3B")),
    "SCR_probe_all_3B - SCR_probe_3B": dA("SCR_probe_all_3B", "SCR_probe_3B", two_sided=True),
    "SCR_anchored_3B - SCR_native_3B (PIE, descriptive)": dA("SCR_anchored_3B", "SCR_native_3B", two_sided=True),
    "SCR_native_7B - R0_C2_7B": dA("SCR_native_7B", "R0_C2_7B"),
    "SCR_native_7B - R3a_7B": dA("SCR_native_7B", "R3a_7B"),
    "R1 - SCR_native_7B": dA("R1", "SCR_native_7B"),
    "SCR_native_7B_cf - SCR_native_7B": dA("SCR_native_7B_cf", "SCR_native_7B", two_sided=True),
    "SCR_probe_3B - G": dA("SCR_probe_3B", "G", two_sided=True),
    "SCR_native_7B - G": dA("SCR_native_7B", "G", two_sided=True)})
say(f"[SCR] Step A done ({(time.time() - t0) / 60:.1f} min): " + " | ".join(f"{k} {v['auc']:.3f}" for k, v in tabA.items()))

# ------------------------------------------------------------------ Step B: phase-stratified
rows = {json.loads(l)["ped"]: json.loads(l) for l in open(os.path.join(SOR, "outputs", "samples_all", "samples_test_S1.jsonl"))}
rp = np.array([(rows[p]["f1"] - rows[p]["track_start"]) / (rows[p]["track_end"] - rows[p]["track_start"] + 1) for p in pte])
bins = np.digitize(rp, FZ["phase"]["edges"]); qual = FZ["phase"]["qualifying_bins"]
assert [int((bins == k).sum()) for k in range(5)] == [d["n"] for d in FZ["phase"]["bins"]]
t0 = time.time()
namesB, MB = boot_matrix(y_te, SCORES_PIE, draws_pie, bins, qual)
tabB, dB = summarise(y_te, SCORES_PIE, namesB, MB, bins, qual)
within = {n: {int(k): float(fast_auc(y_te[bins == k], SCORES_PIE[n][bins == k])[0]) for k in qual} for n in SCORES_PIE}
H1 = dB("SCR_probe_3B", "R0_C2_3B"); H2 = dB("SCR_native_7B", "R0_C2_7B")
RES["stepB"] = dict(phase_stratified_auc=tabB, within_bin_auc=within, full_minus_stratified={n: tabA[n]["auc"] - tabB[n]["auc"] for n in tabA},
                    diffs={"H1: SCR_probe_3B - R0_C2_3B": H1, "H2: SCR_native_7B - R0_C2_7B": H2,
                           "SCR_probe_3B - G (two-sided, not decisive)": dB("SCR_probe_3B", "G", two_sided=True),
                           "SCR_native_7B - G (two-sided, descriptive)": dB("SCR_native_7B", "G", two_sided=True),
                           "SCR_native_3B - R0_C2_3B": dB("SCR_native_3B", "R0_C2_3B"),
                           "SCR_probe_3B - SCR_native_3B": dB("SCR_probe_3B", "SCR_native_3B"),
                           "SCR_probe_3B - R3a_3B": dB("SCR_probe_3B", "R3a_3B"),
                           "SCR_native_7B - R3a_7B": dB("SCR_native_7B", "R3a_7B"),
                           "R1 - SCR_probe_3B": dB("R1", "SCR_probe_3B"),
                           "SCR_probe_3B - R0_C1_3B (C1 leakage-prone)": dB("SCR_probe_3B", "R0_C1_3B", two_sided=True)})
say(f"[SCR] Step B done ({(time.time() - t0) / 60:.1f} min): " + " | ".join(f"{k} {v['auc']:.3f}" for k, v in tabB.items()))

# ------------------------------------------------------------------ Step C: H3
H3 = dA("SCR_native_7B", "R3a_7B", closure=("R1", "R3a_7B"))
RES["stepC"] = dict(H3=H3, SCR_native_7B_minus_SCR_native_3B=dA("SCR_native_7B", "SCR_native_3B", two_sided=True))

# F1
p = [H1["p_one_sided"], H2["p_one_sided"], H3["p_one_sided"]]
adj = holm(p)
pG = RES["stepB"]["diffs"]["SCR_probe_3B - G (two-sided, not decisive)"]["p_two_sided"]
RES["F1"] = dict(tests=["H1", "H2", "H3"], p_one_sided=p, holm=adj, holds=[bool(a < 0.05) for a in adj],
                 sensitivity_m4=dict(tests=["H1", "H2", "H3", "SCR_probe_3B - G (two-sided p)"], holm=holm(p + [pG])))
say(f"[SCR] F1: H1 {H1['diff']:+.3f} {np.round(H1['ci'], 3).tolist()} | H2 {H2['diff']:+.3f} {np.round(H2['ci'], 3).tolist()} | "
    f"H3 {H3['diff']:+.3f} {np.round(H3['ci'], 3).tolist()} | Holm {np.round(adj, 4).tolist()}")

# ------------------------------------------------------------------ Step D: JAAD
t0 = time.time()
namesJ, MJ = boot_matrix(y_j, SCORES_J, draws_j)
tabJ, dJ = summarise(y_j, SCORES_J, namesJ, MJ)
H4 = dJ("SCR_anchored_3B", "SCR_native_3B", two_sided=True)
H4["lower_bound"] = H4["ci"][0]; H4["holds"] = bool(H4["ci"][0] > -0.03)
RES["F2"] = dict(H4=H4)
RES["stepD"] = dict(auc=tabJ, diffs={"H4: SCR_anchored_3B - SCR_native_3B": H4,
                                     "SCR_anchored_3B - SCR_probe_3B": dJ("SCR_anchored_3B", "SCR_probe_3B", two_sided=True),
                                     "SCR_probe_3B - SCR_native_3B": dJ("SCR_probe_3B", "SCR_native_3B", two_sided=True),
                                     "SCR_anchored_3B - R0_C2_3B": dJ("SCR_anchored_3B", "R0_C2_3B", two_sided=True),
                                     "SCR_native_3B - R0_C2_3B": dJ("SCR_native_3B", "R0_C2_3B", two_sided=True),
                                     "R1 - SCR_anchored_3B": dJ("R1", "SCR_anchored_3B", two_sided=True),
                                     "SCR_native_7B - R0_C2_7B": dJ("SCR_native_7B", "R0_C2_7B", two_sided=True),
                                     "SCR_native_7B - R3a_7B": dJ("SCR_native_7B", "R3a_7B", two_sided=True)})
# per-cue anchored vs native vs frozen probe
PC = {}
for ds, yl, drw, nat, prb in (("jaad", lambda c: cj[c].values.astype(int), draws_j, NAT3["jaad"], PJ),
                              ("pie_test", lambda c: cues_pie["test"][g["LABEL"][c]].values.astype(int), draws_pie, NAT3["test"], PP)):
    PC[ds] = {}
    for c in PRIM:
        yc = yl(c); sc = dict(anchored=ANC_P[c]["jaad" if ds == "jaad" else "test"], native=nat[c], probe=prb[f"{c}_primary"].values)
        nm, Mc = boot_matrix(yc, sc, drw); t, dd = summarise(yc, sc, nm, Mc)
        PC[ds][c] = dict(auc=t, anchored_minus_native=dd("anchored", "native", two_sided=True), anchored_minus_probe=dd("anchored", "probe", two_sided=True),
                         prevalence=float(yc.mean()), yes_rate=dict(anchored=float((sc["anchored"] > 0.5).mean()), probe=float((sc["probe"] > 0.5).mean()),
                                                                     native=float((sc["native"] > 0).mean())))
        say(f"[SCR] per-cue {ds} {c}: anchored {t['anchored']['auc']:.3f} native {t['native']['auc']:.3f} probe {t['probe']['auc']:.3f} | "
            f"yes {PC[ds][c]['yes_rate']} prev {yc.mean():.2f}")
RES["stepD"]["per_cue"] = PC
say(f"[SCR] Step D done ({(time.time() - t0) / 60:.1f} min): H4 {H4['diff']:+.3f} {np.round(H4['ci'], 3).tolist()} holds={H4['holds']}")

# ------------------------------------------------------------------ Step E: terciles
TER = dict(pie={}, jaad={})
terc_pie = AP3.tercile.values.astype(int)
terc_j = np.digitize(JP3.box_h_last.values.astype(float), FZ["terciles"]["jaad_edges_from_jaad_val_box_h"])
for ds, yv, scs, drw, terc in (("pie", y_te, SCORES_PIE, draws_pie, terc_pie), ("jaad", y_j, SCORES_J, draws_j, terc_j)):
    for t in (0, 1, 2):
        sub = terc == t
        nm, Mt = boot_matrix(yv, scs, drw, subset=sub)
        tb, _ = summarise(yv, scs, nm, Mt, subset=sub)
        TER[ds][t] = dict(n=int(sub.sum()), crossers=int(yv[sub].sum()), auc=tb)
RES["stepE_terciles"] = TER

# ------------------------------------------------------------------ save
pd.DataFrame(SCORES_PIE, index=pte).assign(label=y_te, clip=clip_te, phase_pos=rp, phase_bin=bins, tercile=terc_pie,
                                           **{f"anchored_{c}": ANC_P[c]["test"] for c in PRIM}).to_csv(os.path.join(OUT, "predictions_pie_test.csv"))
pd.DataFrame(SCORES_J, index=pj).assign(label=y_j, clip=clip_j, tercile=terc_j, **{f"anchored_{c}": ANC_P[c]["jaad"] for c in PRIM}).to_csv(
    os.path.join(OUT, "predictions_jaad_test.csv"))
RES["provenance"] = dict(script_sha256=sha(os.path.abspath(__file__)), frozen_scr_sha256=sha(os.path.join(H, "frozen_scr.json")),
                         minutes=(time.time() - t00) / 60)
json.dump(RES, open(os.path.join(OUT, "scr_results.json"), "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
say(f"[SCR] done in {(time.time() - t00) / 60:.1f} min")
