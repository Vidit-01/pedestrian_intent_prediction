"""Stage 5 / H3 P1 and the H3 Holm family (prereg_probe.md §6). Run after the Kaggle R4P scoring.
  python probe/stage5_p1.py --scores <scores_R4P_qwen.parquet>
P1 (primary, as pre-registered): AUC(R4-probe) − AUC(R4(a)), with R4(a) the frozen cached score (TD5 on PIE, JR4 on JAAD),
speed on; closure = P1 / (AUC R2 − AUC R4(a)). Alongside: speed off; the other control coding; and, as a sensitivity
analysis (PR-15), R4-probe vs the native R4(a) prompts scored in the same run (pairs within run and card).
Holm over {S1, P1} within PIE (3-level primary) and within JAAD (2-level primary)."""
import argparse, json, os, sys
import numpy as np, pandas as pd

H = os.path.dirname(os.path.abspath(__file__)); P = os.path.dirname(H)
SOR, JD = os.path.join(P, "seeing_or_reasoning"), os.path.join(P, "jaad")
OUT = os.path.join(H, "outputs", "stage5")
ap = argparse.ArgumentParser(); ap.add_argument("--scores", required=True); A = ap.parse_args()
src = open(os.path.join(H, "stage5_eval.py"), encoding="utf-8").read()
ns = {"np": np, "roc_auc_score": __import__("sklearn.metrics", fromlist=["roc_auc_score"]).roc_auc_score, "B": 2000, "SEED": 0,
      "hashlib": __import__("hashlib")}
exec(compile(src[src.index("# ------------------------------------------------------------------ statistics"):
                 src.index("# ------------------------------------------------------------------ data")], "stats", "exec"), ns)
boot_draws, auc_ci, diff_ci, holm = ns["boot_draws"], ns["auc_ci"], ns["diff_ci"], ns["holm"]

df = pd.read_parquet(A.scores)
assert df.nan.sum() == 0 or (df.retry_fp32_vision == True).sum() >= 0
piv = df.pivot_table(index=["ped", "variant", "speed"], columns="order", values="s")
piv["s"] = (piv.YN + piv.NY) / 2
S = piv.s


def get(peds, var, sp):
    return np.array([S[(p, var, sp)] for p in peds])


S1 = json.load(open(os.path.join(OUT, "h3_s1.json")))
MM = {}
for split, f in (("pie", "outputs/test/passes_TEST.parquet"), ("jaad", "outputs/jaad_all/passes_JAAD_all.parquet")):
    d = pd.read_parquet(os.path.join(H, f))
    MM[split] = {k.split("|")[0] for k in d.loc[d.d_cached.abs() > 2e-2, "key"]}
R = {}

# ---------------- PIE (3-level primary)
cues = pd.read_csv(os.path.join(SOR, "cues_test.csv")).sort_values(["clip", "track_id"])
pte = list(cues.track_id)
AP = pd.read_csv(os.path.join(SOR, "analysis_predictions_test.csv"), keep_default_na=False).set_index("track_id").loc[pte]
C2P = pd.read_csv(os.path.join(SOR, "phase2b", "control2_test_predictions.csv")).set_index("track_id").loc[pte]
y, cl = AP.label.values.astype(int), AP["clip"].values
dr = boot_draws(cl)
r = {}
for sp, suf in ((True, "sp1"), (False, "sp0")):
    p3, n3 = get(pte, "probe3", sp), get(pte, "native3", sp)
    p2, n2 = get(pte, "probe2", sp), get(pte, "native2", sp)
    r[suf] = dict(
        R4_probe=auc_ci(y, p3, None, dr), R4_a_cached=auc_ci(y, AP[f"R4_{suf}"].values, None, dr), R2=auc_ci(y, AP[f"R2_{suf}"].values, None, dr),
        P1=diff_ci(y, p3, AP[f"R4_{suf}"].values, None, dr, closure_ref=(AP[f"R2_{suf}"].values, AP[f"R4_{suf}"].values)),
        P1_same_run=diff_ci(y, p3, n3, None, dr, closure_ref=(AP[f"R2_{suf}"].values, n3)),
        native_same_run_vs_cached=dict(max_abs_ds=float(np.abs(n3 - AP[f"R4_{suf}"].values).max()),
                                       n_differ_1e3=int((np.abs(n3 - AP[f"R4_{suf}"].values) > 1e-3).sum())),
        alongside_2L=dict(R4_probe_2L=auc_ci(y, p2, None, dr), R4_a_2L_cached=auc_ci(y, C2P[f"R4_2L_{suf}"].values, None, dr),
                          P1_2L=diff_ci(y, p2, C2P[f"R4_2L_{suf}"].values, None, dr,
                                        closure_ref=(C2P[f"R2_2L_{suf}"].values, C2P[f"R4_2L_{suf}"].values)),
                          P1_2L_same_run=diff_ci(y, p2, n2, None, dr),
                          native2_same_run_vs_cached_max_abs_ds=float(np.abs(n2 - C2P[f"R4_2L_{suf}"].values).max())))
keep = np.array([p not in MM["pie"] for p in pte])
p3 = get(pte, "probe3", True)
r["P1_sensitivity_no_mismatch"] = dict(n_dropped=int((~keep).sum()), **diff_ci(y[keep], p3[keep], AP.R4_sp1.values[keep], cl[keep]))
fam = [S1["pie"]["S1"]["p_one_sided"], r["sp1"]["P1"]["p_one_sided"]]
r["holm_H3"] = dict(zip(["S1", "P1"], holm(fam)))
R["pie"] = r

# ---------------- JAAD (2-level primary)
cj = pd.read_csv(os.path.join(JD, "data", "build", "cues_test.csv"), keep_default_na=False).sort_values(["clip", "track_id"])
pj = list(cj.track_id)
JP = pd.read_csv(os.path.join(JD, "results", "predictions_test.csv"), keep_default_na=False).set_index("track_id").loc[pj]
yj, clj = JP.label.values.astype(int), JP["clip"].values
drj = boot_draws(clj)
r = {}
for sp, suf in ((True, ""), (False, "_sp0")):
    k = "sp1" if sp else "sp0"
    p2, n2 = get(pj, "probe2", sp), get(pj, "native2", sp)
    p3, n3 = get(pj, "probe3", sp), get(pj, "native3", sp)
    r[k] = dict(
        R4_probe=auc_ci(yj, p2, None, drj), R4_a_cached=auc_ci(yj, JP[f"R4_a{suf}"].values, None, drj), R2=auc_ci(yj, JP[f"R2{suf}"].values, None, drj),
        P1=diff_ci(yj, p2, JP[f"R4_a{suf}"].values, None, drj, closure_ref=(JP[f"R2{suf}"].values, JP[f"R4_a{suf}"].values)),
        P1_same_run=diff_ci(yj, p2, n2, None, drj, closure_ref=(JP[f"R2{suf}"].values, n2)),
        native_same_run_vs_cached=dict(max_abs_ds=float(np.abs(n2 - JP[f"R4_a{suf}"].values).max()),
                                       n_differ_1e3=int((np.abs(n2 - JP[f"R4_a{suf}"].values) > 1e-3).sum())),
        alongside_3L=dict(R4_probe_3L=auc_ci(yj, p3, None, drj), R4_a_3L_cached=auc_ci(yj, JP[f"R4_a_3L{suf}"].values, None, drj),
                          P1_3L=diff_ci(yj, p3, JP[f"R4_a_3L{suf}"].values, None, drj,
                                        closure_ref=(JP[f"R2_3L{suf}"].values, JP[f"R4_a_3L{suf}"].values)),
                          P1_3L_same_run=diff_ci(yj, p3, n3, None, drj)))
keep = np.array([p not in MM["jaad"] for p in pj])
p2 = get(pj, "probe2", True)
r["P1_sensitivity_no_mismatch"] = dict(n_dropped=int((~keep).sum()), **diff_ci(yj[keep], p2[keep], JP.R4_a.values[keep], clj[keep]))
fam = [S1["jaad"]["S1"]["p_one_sided"], r["sp1"]["P1"]["p_one_sided"]]
r["holm_H3"] = dict(zip(["S1", "P1"], holm(fam)))
R["jaad"] = r
R["run"] = dict(n_passes=int(len(df)), n_nan=int(df.nan.sum()), scores_file=os.path.abspath(A.scores))
json.dump(R, open(os.path.join(OUT, "h3_p1.json"), "w"), indent=1, default=float)
for sp in ("pie", "jaad"):
    q = R[sp]["sp1"]
    print(sp, f"R4-probe {q['R4_probe']['auc']:.3f} R4(a) {q['R4_a_cached']['auc']:.3f} R2 {q['R2']['auc']:.3f} | "
          f"P1 {q['P1']['diff']:+.3f} {q['P1']['ci']} p={q['P1']['p_one_sided']:.4f} closure {q['P1']['closure']['value']:.2f} | "
          f"same-run {q['P1_same_run']['diff']:+.3f} | Holm {R[sp]['holm_H3']}")
