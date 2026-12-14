"""Walking predictor (prereg section 3), TRAIN data only for fitting/selection; val is scored with the frozen full-train predictor.
Out-of-fold train scores: outer GroupKFold(5) by clip, whole pipeline (scaler, PCA, source+C selection by inner GroupKFold(4), fit)
refitted on the other folds. Platt calibration fitted on the OOF train decisions. Test is NOT read here.
Writes cache/walking_trainval.npz, cache/walking_final.pkl, results/walking_predictor.json."""
import json, os, pickle, sys
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, brier_score_loss
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tgcommon import *

VAL = json.load(open(os.path.join(RES, "validation.json")))
CAND = [c for c in WORDER if VAL["walking_candidate_eligible"][c]]
CG = np.logspace(-4, 2, 13)


def feat(d, name):
    if name.startswith("Q@"): return d["q"][:, VL.index(int(name[2:]))]
    if name == "ENC": return d["person"][:, 0]
    return d["person"][:, 1 + VL.index(int(name.split("@")[1]))]


def lr(C): return LogisticRegression(C=C, penalty="l2", solver="lbfgs", max_iter=5000, random_state=0)


def prep(Xtr, Xte_list):
    sc = StandardScaler().fit(Xtr); pca = PCA(min(256, Xtr.shape[0] - 1, Xtr.shape[1]), random_state=0).fit(sc.transform(Xtr))
    return pca.transform(sc.transform(Xtr)), [pca.transform(sc.transform(x)) for x in Xte_list], (sc, pca)


def fit_pipeline(F, y, g):
    """F: {candidate: [n,d]} -> dict(src, C, sc, pca, model, cv_auc). Selection by inner GroupKFold(4) mean AUC."""
    best = (-1, None, None, None)
    for c in CAND:
        res = np.full((4, len(CG)), np.nan)
        for f, (a, b) in enumerate(GroupKFold(4).split(F[c], y, g)):
            if len(set(y[a])) < 2 or len(set(y[b])) < 2: continue
            Za, (Zb,), _ = prep(F[c][a], [F[c][b]])
            for ci, C in enumerate(CG): res[f, ci] = roc_auc_score(y[b], lr(C).fit(Za, y[a]).decision_function(Zb))
        curve = np.nanmean(res, 0); ci = int(np.nanargmax(curve))
        if curve[ci] > best[0]: best = (float(curve[ci]), c, float(CG[ci]), curve.tolist())
    cv, c, C, curve = best
    Z, _, (sc, pca) = prep(F[c], [])
    return dict(src=c, C=C, cv_auc=cv, sc=sc, pca=pca, model=lr(C).fit(Z, y))


def decide(pipe, F):
    c = pipe["src"]; return pipe["model"].decision_function(pipe["pca"].transform(pipe["sc"].transform(F[c])))


tr = dict(np.load(os.path.join(CACHE, "pooled_train.npz"))); va = dict(np.load(os.path.join(CACHE, "pooled_val.npz")))
ctr, cva = cues("train"), cues("val")
assert list(tr["peds"]) == list(ctr.track_id) and list(va["peds"]) == list(cva.track_id)
ytr, yva = ctr.walking.astype(int).values, cva.walking.astype(int).values
gtr = ctr["clip"].values
Ftr = {c: feat(tr, c) for c in CAND}; Fva = {c: feat(va, c) for c in CAND}

oof = np.zeros(len(ytr)); folds = []
for k, (a, b) in enumerate(GroupKFold(5).split(Ftr[CAND[0]], ytr, gtr)):
    pipe = fit_pipeline({c: Ftr[c][a] for c in CAND}, ytr[a], gtr[a])
    oof[b] = decide(pipe, {c: Ftr[c][b] for c in CAND})
    folds.append(dict(fold=k, n_train=len(a), n_heldout=len(b), heldout_clips=sorted(set(gtr[b])), src=pipe["src"], C=pipe["C"], inner_cv_auc=pipe["cv_auc"],
                      heldout_auc=float(roc_auc_score(ytr[b], oof[b])) if len(set(ytr[b])) == 2 else None))
    print(folds[-1], flush=True)
# no clip appears both in a fold's training part and its held-out part (asserted by GroupKFold); record it
final = fit_pipeline(Ftr, ytr, gtr)
dva = decide(final, Fva)
platt = LogisticRegression(C=1e6, max_iter=1000).fit(oof[:, None], ytr)
def score(d):
    p = np.clip(platt.predict_proba(np.asarray(d)[:, None])[:, 1], 1e-4, 1 - 1e-4); return np.log(p / (1 - p))
s_oof, s_va = score(oof), score(dva)
mu, sd = float(s_oof.mean()), float(s_oof.std())
norm = lambda s: (s - mu) / sd
pickle.dump(dict(final=final, platt=platt, mu=mu, sd=sd, cand=CAND), open(os.path.join(CACHE, "walking_final.pkl"), "wb"))
np.savez(os.path.join(CACHE, "walking_trainval.npz"), train=norm(s_oof), val=norm(s_va), train_dec=oof, val_dec=dva)
out = dict(candidates=CAND, folds=folds, final=dict(src=final["src"], C=final["C"], inner_cv_auc=final["cv_auc"]),
           platt=dict(coef=float(platt.coef_[0, 0]), intercept=float(platt.intercept_[0])), mu=mu, sd=sd,
           oof_train_auc=float(roc_auc_score(ytr, oof)), oof_train_brier=float(brier_score_loss(ytr, 1 / (1 + np.exp(-s_oof)))),
           val_auc=float(roc_auc_score(yva, dva)), val_brier=float(brier_score_loss(yva, 1 / (1 + np.exp(-s_va)))),
           n_train_pos=int(ytr.sum()), n_val_pos=int(yva.sum()), final_pickle_sha256=sha256(os.path.join(CACHE, "walking_final.pkl")))
json.dump(out, open(os.path.join(RES, "walking_predictor.json"), "w"), indent=1)
print(json.dumps({k: v for k, v in out.items() if k != "folds"}, indent=1))
