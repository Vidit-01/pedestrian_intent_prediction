"""POST HOC (written after scr_analysis.py results were seen; SC-01, SC-02). Not confirmatory.
SC-01: the pre-registered C selection for SCR-native-7B (GroupKFold(5) on PIE val, mean fold AUC) is undefined because
       some val folds have no crossers (every fold AUC NaN -> GridSearchCV falls back to the first C, 0.001).
       Sensitivity: C chosen by POOLED out-of-fold AUC on the same folds; and fixed C = 1.
SC-02: phase-stratified sanity check (G should drop) failed; within-bin AUCs and per-bin class balance reported.
Writes scr/outputs/scr_posthoc.json.
"""
import json, os, sys
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

H = os.path.dirname(os.path.abspath(__file__)); P = os.path.dirname(H); OUT = os.path.join(H, "outputs")
sys.path.insert(0, os.path.join(P, "probe"))
FZ = json.load(open(os.path.join(H, "frozen_scr.json")))
R = json.load(open(os.path.join(OUT, "scr_results.json")))
SOR, S = os.path.join(P, "seeing_or_reasoning"), os.path.join(P, "scale_7b")
CUES = ["walking", "signal", "crosswalk", "looking", "intersection"]; V7 = FZ["views"]["qwen7b"]
CG = np.logspace(-3, 2, 11)
pe = pd.read_csv(os.path.join(OUT, "predictions_pie_test.csv"), index_col=0)
pjd = pd.read_csv(os.path.join(OUT, "predictions_jaad_test.csv"), index_col=0)
cva = pd.read_csv(os.path.join(SOR, "cues_val.csv")).sort_values(["clip", "track_id"]).set_index("track_id")
v7 = pd.read_parquet(os.path.join(S, "val_rushabh", "outputs", "merged", "scores_V7_D3.parquet")).set_index("key").s
Xv = np.column_stack([[(v7[f"{p}|P|{c}|{V7[c]}|YN"] + v7[f"{p}|P|{c}|{V7[c]}|NY"]) / 2 for p in cva.index] for c in CUES])
yv, gv = cva.label.values.astype(int), cva["clip"].values
AP7 = pd.read_csv(os.path.join(S, "val_rushabh", "study7b", "analysis_predictions_test.csv")).set_index("track_id").loc[pe.index]
JP7 = pd.read_csv(os.path.join(S, "jaad7b", "results", "predictions_test.csv")).set_index("track_id").loc[pjd.index]
Xt, Xj = AP7[[f"s_{c}" for c in CUES]].values, JP7[[f"s_{c}" for c in CUES]].values
folds = list(GroupKFold(5).split(Xv, yv, gv))
OUTJ = dict(note="POST HOC, after results were seen. Not confirmatory.",
            val_fold_composition=[dict(fold=k, clips=int(len(set(gv[b]))), n=int(len(b)), crossers=int(yv[b].sum())) for k, (a, b) in enumerate(folds)])


def pipe(C):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000))


pooled = []
for C in CG:
    oof = np.zeros(len(yv))
    for a, b in folds:
        oof[b] = pipe(C).fit(Xv[a], yv[a]).predict_proba(Xv[b])[:, 1]
    pooled.append(float(roc_auc_score(yv, oof)))
Cp = float(CG[int(np.argmax(pooled))])
OUTJ["pooled_oof_curve"] = dict(C=CG.tolist(), auc=pooled, C_selected=Cp)

# shared bootstrap machinery from scr_analysis (same draws, same stratified AUC)
src = open(os.path.join(H, "scr_analysis.py"), encoding="utf-8").read()
ns = {**globals(), "B": FZ["bootstrap"]["B"], "rankdata": __import__("scipy.stats", fromlist=["rankdata"]).rankdata}
exec(src[src.index("def fast_auc"):src.index("draws_pie, draws_j = ")], ns)
fast_auc, boot_matrix, summarise = ns["fast_auc"], ns["boot_matrix"], ns["summarise"]
exec(open(os.path.join(P, "probe", "stage5_eval.py"), encoding="utf-8").read().split("def boot_draws")[1].split("def auc(")[0].join(["def boot_draws", ""]),
     ns.update(SEED=0) or ns)
draws_pie, draws_j = ns["boot_draws"](pe["clip"].values), ns["boot_draws"](pjd["clip"].values)
y, bins, qual = pe.label.values.astype(int), pe.phase_bin.values, FZ["phase"]["qualifying_bins"]

alts = {}
for tag, C in (("pooledC", Cp), ("C1", 1.0)):
    m = pipe(C).fit(Xv, yv)
    alts[tag] = dict(C=C, coef_std=m[-1].coef_[0].tolist(), test=m.predict_proba(Xt)[:, 1], jaad=m.predict_proba(Xj)[:, 1])
sc = {"SCR_native_7B_prereg": pe.SCR_native_7B.values, "SCR_native_7B_pooledC": alts["pooledC"]["test"], "SCR_native_7B_C1": alts["C1"]["test"],
      "R0_C2_7B": pe.R0_C2_7B.values, "R3a_7B": pe.R3a_7B.values, "R1": pe.R1.values, "G": pe.G.values}
nA, MA = boot_matrix(y, sc, draws_pie); tA, dA = summarise(y, sc, nA, MA)
nB, MB = boot_matrix(y, sc, draws_pie, bins, qual); tB, dB = summarise(y, sc, nB, MB, bins, qual)
OUTJ["SC01"] = dict(alternatives={k: dict(C=v["C"], coef_std=v["coef_std"]) for k, v in alts.items()}, full_auc=tA, phase_stratified_auc=tB,
                    H2_alt={k: dB(f"SCR_native_7B_{k}", "R0_C2_7B") for k in ("pooledC", "C1")},
                    H3_alt={k: dA(f"SCR_native_7B_{k}", "R3a_7B", closure=("R1", "R3a_7B")) for k in ("pooledC", "C1")})
scj = {"SCR_native_7B_prereg": pjd.SCR_native_7B.values, "SCR_native_7B_pooledC": alts["pooledC"]["jaad"], "R0_C2_7B": pjd.R0_C2_7B.values, "R3a_7B": pjd.R3a_7B.values}
nJ, MJ = boot_matrix(pjd.label.values.astype(int), scj, draws_j); OUTJ["SC01"]["jaad_auc"] = summarise(pjd.label.values.astype(int), scj, nJ, MJ)[0]

# SC-02: per-bin view of the phase stratification
OUTJ["SC02"] = dict(
    within_bin={k: {n: R["stepB"]["within_bin_auc"][n][str(b)] for n in ("G", "R1", "R0_C2_3B", "SCR_probe_3B", "SCR_native_7B", "R0_C2_7B")}
                for k, b in enumerate(qual)},
    pairs_weight=[float(((bins == b) & (y == 1)).sum() * ((bins == b) & (y == 0)).sum()) for b in qual],
    tte_by_bin_class={int(b): dict(cross=float(pe.loc[(bins == b) & (y == 1)].index.size)) for b in qual})
json.dump(OUTJ, open(os.path.join(OUT, "scr_posthoc.json"), "w"), indent=1, default=float)
print("val folds:", OUTJ["val_fold_composition"])
print("pooled OOF curve:", np.round(pooled, 3).tolist(), "-> C", Cp)
for k in ("pooledC", "C1"):
    print(k, "coef", np.round(alts[k]["coef_std"], 2).tolist(), "| full", round(tA[f"SCR_native_7B_{k}"]["auc"], 3), "strat", round(tB[f"SCR_native_7B_{k}"]["auc"], 3),
          "| H2", round(OUTJ["SC01"]["H2_alt"][k]["diff"], 3), np.round(OUTJ["SC01"]["H2_alt"][k]["ci"], 3).tolist(),
          "| H3", round(OUTJ["SC01"]["H3_alt"][k]["diff"], 3), np.round(OUTJ["SC01"]["H3_alt"][k]["ci"], 3).tolist(), "p", OUTJ["SC01"]["H3_alt"][k]["p_one_sided"])
print("JAAD 7B:", {k: round(v["auc"], 3) for k, v in OUTJ["SC01"]["jaad_auc"].items()})
print("within-bin:", json.dumps(OUTJ["SC02"]["within_bin"], default=lambda x: round(x, 3)))
print("pair weights:", OUTJ["SC02"]["pairs_weight"])
