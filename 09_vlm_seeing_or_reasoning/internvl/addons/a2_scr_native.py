"""Add-on A2 (IV-12): SCR-native on InternVL native perception scores, descriptive. Reader construction copied from
scr/scr_analysis.py "SCR_native_7B" unchanged: inputs = order-mean native s of the 5 cues at the model's frozen views,
order [walking, signal, crosswalk, looking, intersection]; fit on PIE val (tracks sorted by clip, track_id) with
seeing_or_reasoning/src/stageB.fit_lr_grouped (GroupKFold over val clips, C grid logspace(-3,2,11)); applied to PIE test
and JAAD test. Also the test cross-fitted reader (5 clip-grouped outer folds), as SCR_native_7B_cf. SC-01 applies: one
val clip has 0 crossers, so the C choice is undefined and falls back to the first grid value; reported as run.
Diffs (descriptive, two-sided): SCR-native - R0-C2, SCR-native - R3(a); clip bootstrap B=2000 seed 0.
  python internvl/addons/a2_scr_native.py 8B|2B|Q7B   (Q7B = reproduction check against scr_results.json)"""
import hashlib, json, os, sys
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
HERE = os.path.dirname(os.path.abspath(__file__)); IV = os.path.dirname(HERE); P = os.path.dirname(IV)
SOR = os.path.join(P, "seeing_or_reasoning"); sys.path.insert(0, os.path.join(SOR, "src"))
from stageB import fit_lr_grouped  # noqa: E402
M = sys.argv[1]; CUES = ["walking", "signal", "crosswalk", "looking", "intersection"]
if M == "Q7B":
    V = json.load(open(os.path.join(P, "scr", "frozen_scr.json")))["views"]["qwen7b"]
    vfile = os.path.join(P, "scale_7b", "val_rushabh", "outputs", "merged", "scores_V7_D3.parquet")
    ap = os.path.join(P, "scale_7b", "val_rushabh", "study7b", "analysis_predictions_test.csv")
    jp = os.path.join(P, "scale_7b", "jaad7b", "results", "predictions_test.csv")
else:
    m = M.lower(); V = dict(json.load(open(os.path.join(IV, f"frozen_{M}.json")))["best_view"])
    vfile = os.path.join(IV, "outputs", f"I{M[0]}_VD3", f"scores_I{M[0]}_VD3.parquet")
    ap = os.path.join(IV, f"study_{m}", "analysis_predictions_test.csv")
    jp = os.path.join(IV, "jaad_ivl", m, "results", "predictions_test.csv")
cva = pd.read_csv(os.path.join(SOR, "cues_val.csv")).sort_values(["clip", "track_id"]).set_index("track_id"); pva = list(cva.index)
v = pd.read_parquet(vfile).set_index("key").s
Xva = np.column_stack([[(v[f"{p}|P|{c}|{V[c]}|YN"] + v[f"{p}|P|{c}|{V[c]}|NY"]) / 2 for p in pva] for c in CUES])
AP = pd.read_csv(ap, keep_default_na=False).sort_values("track_id").reset_index(drop=True)
Xte = np.column_stack([AP[f"s_{c}"].astype(float).values for c in CUES]); yte = AP.label.astype(int).values; cte = AP["clip"].values
have_j = os.path.exists(jp)
if have_j:
    JP = pd.read_csv(jp, keep_default_na=False)
    Xj = np.column_stack([JP[f"s_{c}"].astype(float).values for c in CUES]); yj = JP.label.astype(int).values; cj = JP["clip"].values
assert np.isfinite(Xva).all() and np.isfinite(Xte).all()
mdl, info = fit_lr_grouped(Xva, cva.label.values.astype(int), cva["clip"].values)
lr = mdl.named_steps["logisticregression"]
S = dict(SCR_native=mdl.predict_proba(Xte)[:, 1], R0_C2=AP.C2.astype(float).values, R3a=AP.R3.astype(float).values,
         C1=AP.C1.astype(float).values, G=AP.G.astype(float).values)
cf = np.full(len(yte), np.nan); cfC = []
for a, b in GroupKFold(5).split(Xte, yte, cte):
    mm, ii = fit_lr_grouped(Xte[a], yte[a], cte[a]); cf[b] = mm.predict_proba(Xte[b])[:, 1]; cfC.append(ii["C"])
S["SCR_native_cf"] = cf
auc = lambda yy, s: float(roc_auc_score(yy, s))
def boot(y, clip):
    uc = np.unique(clip); mem = {c: np.flatnonzero(clip == c) for c in uc}; rng = np.random.default_rng(0)
    return [np.concatenate([mem[c] for c in rng.choice(uc, len(uc))]) for _ in range(2000)]
def tab(y, clip, S, pairs):
    D = boot(y, clip); out = dict(auc={}, diffs={})
    for k, s in S.items():
        vv = [auc(y[i], s[i]) for i in D if len(set(y[i])) == 2]
        out["auc"][k] = dict(auc=auc(y, s), ci=[float(np.percentile(vv, 2.5)), float(np.percentile(vv, 97.5))])
    for a, b in pairs:
        d = np.array([auc(y[i], S[a][i]) - auc(y[i], S[b][i]) for i in D if len(set(y[i])) == 2])
        out["diffs"][f"{a} - {b}"] = dict(diff=auc(y, S[a]) - auc(y, S[b]), ci=[float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
                                         p_two_sided=float(min(1, 2 * min((1 + (d <= 0).sum()), (1 + (d >= 0).sum())) / (len(d) + 1))))
    return out
R = dict(model=M, reader=dict(C=info["C"], cv_auc=info["cv_auc"], coef_std=lr.coef_[0].tolist(), features=CUES, views=V, cf_C_per_fold=cfC),
         pie_test=tab(yte, cte, S, [("SCR_native", "R0_C2"), ("SCR_native", "R3a"), ("SCR_native_cf", "SCR_native"), ("SCR_native", "G")]))
if have_j:
    SJ = dict(SCR_native=mdl.predict_proba(Xj)[:, 1], R0_C2=JP.C2.astype(float).values, R3a=JP.R3_a.astype(float).values)
    R["jaad_test"] = tab(yj, cj, SJ, [("SCR_native", "R0_C2"), ("SCR_native", "R3a")])
R["script_sha256"] = hashlib.sha256(open(__file__, "rb").read()).hexdigest()
json.dump(R, open(os.path.join(HERE, f"a2_result_{M}.json"), "w"), indent=1, default=float)
print(M, "C", info["C"], "cv", info["cv_auc"], "coef_std", np.round(lr.coef_[0], 3))
for ds in ("pie_test", "jaad_test"):
    if ds in R:
        print(" ", ds, {k: round(x["auc"], 3) for k, x in R[ds]["auc"].items()})
        for k, d in R[ds]["diffs"].items():
            print("   ", k, f"{d['diff']:+.3f} [{d['ci'][0]:+.3f}, {d['ci'][1]:+.3f}]")
