"""Writes scr/frozen_scr.json (prereg_scr.md). Reads NO crossing score, perception score or probe output.
It reads only: S1 window positions and crossing labels for PIE test (phase bins), JAAD val box heights (tercile edges),
and the sha256 of every input file the analysis will use, so later changes are detectable.
"""
import hashlib, json, os
import numpy as np, pandas as pd

H = os.path.dirname(os.path.abspath(__file__)); P = os.path.dirname(H)
SOR, PR, JD, S7 = (os.path.join(P, d) for d in ("seeing_or_reasoning", "probe", "jaad", "scale_7b"))
sha = lambda f: hashlib.sha256(open(f, "rb").read()).hexdigest()

# ---------------- phase bins: positions only (labels used only to list class counts per bin)
rows = [json.loads(l) for l in open(os.path.join(SOR, "outputs", "samples_all", "samples_test_S1.jsonl"))]
rp = {r["ped"]: (r["f1"] - r["track_start"]) / (r["track_end"] - r["track_start"] + 1) for r in rows}
ct = pd.read_csv(os.path.join(SOR, "cues_test.csv")).set_index("track_id")
assert set(ct.index) == set(rp) and len(rp) == 694
x = np.array([rp[p] for p in ct.index]); y = ct.label.values
edges = np.quantile(x, [0.2, 0.4, 0.6, 0.8])
audit = json.load(open(os.path.join(SOR, "phase2b", "audit_geometry.json")))["splits"]["test"]["relpos_edges"]
assert np.allclose(edges, audit, atol=0, rtol=0)
b = np.digitize(x, edges)
bins = [dict(bin=k, n=int((b == k).sum()), crossers=int(y[b == k].sum()), non_crossers=int((1 - y[b == k]).sum())) for k in range(5)]
for d in bins:
    d["qualifies"] = bool(d["crossers"] >= 5 and d["non_crossers"] >= 5)

# ---------------- JAAD tercile edges from JAAD val box heights (as probe A4.5)
jv = pd.read_csv(os.path.join(JD, "data", "build", "cues_val.csv"), keep_default_na=False)
jedges = [float(q) for q in jv.box_h_last.quantile([1 / 3, 2 / 3])]

INPUTS = {
    "pie_test_3B_predictions": os.path.join(SOR, "analysis_predictions_test.csv"),
    "pie_test_7B_predictions": os.path.join(S7, "val_rushabh", "study7b", "analysis_predictions_test.csv"),
    "jaad_test_3B_predictions": os.path.join(JD, "results", "predictions_test.csv"),
    "jaad_test_7B_predictions": os.path.join(S7, "jaad7b", "results", "predictions_test.csv"),
    "pie_val_7B_native_scores": os.path.join(S7, "val_rushabh", "outputs", "merged", "scores_V7_D3.parquet"),
    "probe_predictions_pie_test": os.path.join(PR, "outputs", "stage5", "predictions_pie_probe.csv"),
    "probe_predictions_jaad_test": os.path.join(PR, "outputs", "stage5", "predictions_jaad_probe.csv"),
    "probe_oof_train_A3": os.path.join(PR, "outputs", "stage6", "oof_probe_train.csv"),
    "frozen_probe": os.path.join(PR, "frozen_probe.json"),
    "frozen_7b": os.path.join(S7, "frozen_7b.json"),
    "stageB_models": os.path.join(SOR, "stageB_models.pkl"),
    "samples_test_S1": os.path.join(SOR, "outputs", "samples_all", "samples_test_S1.jsonl"),
}
for c in ("walking", "signal", "crosswalk", "looking", "intersection"):
    INPUTS[f"probe_model_{c}_primary"] = os.path.join(PR, "outputs", "stage4", "models", f"{c}_primary.pkl")

FZ = dict(
    study="SCR (soft-cue route), prereg_scr.md",
    models=dict(qwen3b="Qwen2.5-VL-3B rev 6628554", qwen7b="Qwen2.5-VL-7B rev cc594898"),
    bootstrap=dict(B=2000, seed=0, unit="clip", draws="probe/stage5_eval.boot_draws over np.unique(clip) of rows sorted by (clip, track_id)"),
    reader=dict(model="StandardScaler + L2 LogisticRegression (seeing_or_reasoning/src/stageB.fit_lr_grouped)",
                C_grid=np.logspace(-3, 2, 11).tolist(), cv="GroupKFold(5) by clip, rows sorted by (clip, track_id), scoring roc_auc, first max",
                inputs_order=["walking", "signal", "crosswalk", "looking", "intersection"],
                probe_to_logit="log(p/(1-p)), p clipped to [1e-6, 1-1e-6]", native="s = logP(Yes)-logP(No), averaged over YN/NY, frozen view"),
    views=dict(qwen3b=json.load(open(INPUTS["frozen_probe"]))["views"], qwen7b=json.load(open(INPUTS["frozen_7b"]))["best_view"]),
    anchored_probe=dict(cues=["walking", "signal", "crosswalk"], form="logit p = a*s_native + b + beta . PC (PC = frozen probe scaler+PCA, 256 comps)",
                        objective="sum_i logloss_i + (lambda/2)*||beta||^2 ; a, b unpenalised ; scipy L-BFGS-B",
                        lambda_grid=np.logspace(-2, 3, 10).tolist(), selection="max PIE val AUC (fit on all PIE train, frozen PCs); ties -> larger lambda",
                        cross_fit="GroupKFold(5) by clip on sorted PIE train; scaler+PCA(256) refitted on each fold's training part (as A3); selected lambda"),
    phase=dict(position="(f1 - track_start) / (track_end - track_start + 1), PIE test S1 windows", edges=edges.tolist(), bins=bins,
               qualifying_bins=[d["bin"] for d in bins if d["qualifies"]],
               stratified_auc="sum over qualifying bins of concordant crosser x non-crosser pairs (ties 0.5) / sum of pairs, i.e. within-bin AUCs weighted by n_pos*n_neg; bins fixed per track in every bootstrap draw"),
    terciles=dict(pie="frozen `tercile` column of analysis_predictions_test.csv (main-study frozen edges)", jaad_edges_from_jaad_val_box_h=jedges),
    tests=dict(F1=dict(members=["H1", "H2", "H3"], correction="Holm", alpha=0.05, one_sided_p="(1 + #{delta* <= 0}) / (B + 1)",
                       also_reported="SCR-probe-3B - G (phase-stratified), two-sided, not in the Holm set; Holm with m = 4 as a sensitivity line"),
               F2=dict(members=["H4"], rule="lower 2.5th percentile of the JAAD clip-bootstrap difference > -0.03")),
    reference_columns=dict(pie_3B=dict(R0_C2="C2", R0_C1="C1", R4a="R4_sp1", R4a_speed_off="R4_sp0", R3a="R3", R1="R1_cues", G="G"),
                           pie_7B=dict(R0_C2="C2", R0_C1="C1", R4a="R4_sp1", R4a_speed_off="R4_sp0", R3a="R3", R1="R1_cues", G="G"),
                           jaad=dict(R0_C2="C2", R0_C1="C1", R4a="R4_a", R4a_speed_off="R4_a_sp0", R3a="R3_a", R1="R1", G="G")),
    input_sha256={k: sha(v) for k, v in INPUTS.items()},
    input_paths={k: os.path.relpath(v, P).replace("\\", "/") for k, v in INPUTS.items()},
)
json.dump(FZ, open(os.path.join(H, "frozen_scr.json"), "w"), indent=1)
print("edges", edges.round(4).tolist(), "| bins", [(d["crossers"], d["non_crossers"]) for d in bins], "| JAAD edges", jedges)
