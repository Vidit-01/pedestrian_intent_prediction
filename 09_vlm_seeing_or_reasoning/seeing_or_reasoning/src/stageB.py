"""Stage B: geometry-hard split + CPU references (val only; train is used for fitting).

B1 G = the pilot's B-LR (10 features, same fitting as pilot analysis.fit_blr), cross-fitted by leave-one-clip-out
   over train + val.
B2 H = |p_G − 0.5| < 0.25  OR  misclassified at the threshold maximising balanced accuracy on train OOF scores.
   E = complement. Sensitivity H30 = bottom 30% by per-track log-likelihood of the true label (within each split).
B3 R1-cues / R1-full (L2 LR, C by clip-grouped CV on train), R1-GBT (depth <= 3, cues-only and full), G (trained on
   train), incremental AUC(R1-full) − AUC(G); on all / H / E (+ H30 and all-excluding-flagged sensitivity lines).
B4 Pilot Qwen-3B @672 C1–C6 re-sliced by H/E.
Usage: python stageB.py --study <seeing_or_reasoning dir> --samples <pie_val dir> --pilot_scores <track_scores_S1.csv>
"""
import argparse, json, os, pickle, sys
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, GroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from sor_stats import auc, auc_ci, diff_ci, fmt  # noqa: E402

SEED = 0
G_COLS = ["G_v0", "G_v1", "G_dv", "G_v_mean", "G_cx", "G_cy", "G_w", "G_h", "G_dcx", "G_dh"]
CUE_COLS = ["walking", "looking", "intersection", "ctrl1", "ctrl2"]      # D18: control as two indicators


def load(study, split):
    df = pd.read_csv(os.path.join(study, f"cues_{split}.csv"), keep_default_na=False)
    df["ctrl1"] = (df.control == 1).astype(int)
    df["ctrl2"] = (df.control == 2).astype(int)
    df["split"] = split
    return df


def fit_G(X, y):
    """Exactly the pilot's B-LR fitting (analysis.fit_blr): StandardScaler + LR, C grid by stratified 5-fold AUC."""
    gs = GridSearchCV(make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)),
                      {"logisticregression__C": np.logspace(-3, 2, 11)}, scoring="roc_auc",
                      cv=StratifiedKFold(5, shuffle=True, random_state=SEED))
    gs.fit(X, y)
    return gs.best_estimator_


def fit_lr_grouped(X, y, groups):
    gs = GridSearchCV(make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, penalty="l2")),
                      {"logisticregression__C": np.logspace(-3, 2, 11)}, scoring="roc_auc", cv=GroupKFold(5))
    gs.fit(X, y, groups=groups)
    return gs.best_estimator_, dict(C=float(gs.best_params_["logisticregression__C"]), cv_auc=float(gs.best_score_))


def fit_gbt_grouped(X, y, groups):
    gs = GridSearchCV(GradientBoostingClassifier(random_state=SEED, learning_rate=0.05),
                      {"max_depth": [1, 2, 3], "n_estimators": [50, 100, 200], "min_samples_leaf": [5, 20]},
                      scoring="roc_auc", cv=GroupKFold(5))
    gs.fit(X, y, groups=groups)
    return gs.best_estimator_, dict(params=gs.best_params_, cv_auc=float(gs.best_score_))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--study", required=True)
    ap.add_argument("--pilot_scores", required=True)
    a = ap.parse_args()
    tr, va = load(a.study, "train"), load(a.study, "val")
    flagged = set(pd.read_csv(os.path.join(a.study, "flagged_tracks.csv")).track_id)
    R = {}

    # ---------------- B1: cross-fitted G (leave-one-clip-out over train + val)
    allt = pd.concat([tr, va], ignore_index=True)
    allt["p_G_loco"] = np.nan
    for c in sorted(allt["clip"].unique()):
        m = allt["clip"] == c
        g = fit_G(allt.loc[~m, G_COLS].values, allt.loc[~m, "label"].values)
        allt.loc[m, "p_G_loco"] = g.predict_proba(allt.loc[m, G_COLS].values)[:, 1]
    R["G_loco_auc"] = {s: auc(allt[allt.split == s].label, allt[allt.split == s].p_G_loco) for s in ("train", "val")}

    # ---------------- B2: H / E
    t_oof = allt[allt.split == "train"]
    best_t, best_ba = 0.5, -1
    for t in np.unique(t_oof.p_G_loco):
        pred = t_oof.p_G_loco >= t
        ba = 0.5 * ((pred & (t_oof.label == 1)).sum() / (t_oof.label == 1).sum()
                    + (~pred & (t_oof.label == 0)).sum() / (t_oof.label == 0).sum())
        if ba > best_ba:
            best_t, best_ba = float(t), float(ba)
    R["H_threshold"] = dict(t_balacc=best_t, train_oof_balacc=best_ba)
    p, y = allt.p_G_loco, allt.label
    allt["unsure"] = (p - 0.5).abs() < 0.25
    allt["miscls"] = (p >= best_t).astype(int) != y
    allt["H"] = (allt.unsure | allt.miscls).astype(int)
    ll = np.where(y == 1, np.log(np.clip(p, 1e-9, 1)), np.log(np.clip(1 - p, 1e-9, 1)))
    allt["loglik"] = ll
    allt["H30"] = 0
    for s in ("train", "val"):
        m = allt.split == s
        q = allt.loc[m, "loglik"].quantile(0.30)
        allt.loc[m, "H30"] = (allt.loc[m, "loglik"] <= q).astype(int)
    allt[["track_id", "clip", "split", "label", "p_G_loco", "unsure", "miscls", "H", "H30", "loglik"]].to_csv(
        os.path.join(a.study, "geometry_split.csv"), index=False)
    R["split_stats"] = {}
    for s in ("train", "val"):
        d = allt[allt.split == s]
        for name, m in (("all", np.ones(len(d), bool)), ("H", d.H == 1), ("E", d.H == 0), ("H30", d.H30 == 1),
                        ("H_unsure_only", d.unsure & ~d.miscls), ("H_miscls", d.miscls)):
            dd = d[np.asarray(m)]
            R["split_stats"][f"{s}/{name}"] = dict(n=len(dd), pos=int(dd.label.sum()), clips=int(dd["clip"].nunique()),
                                                   pos_rate=round(float(dd.label.mean()), 3) if len(dd) else None)
    va = va.merge(allt.loc[allt.split == "val", ["track_id", "p_G_loco", "H", "H30"]], on="track_id")

    # ---------------- B3: references trained on train only
    Xtr_c, Xtr_f = tr[CUE_COLS].values, tr[CUE_COLS + G_COLS].values
    ytr, gtr = tr.label.values, tr["clip"].values
    models, info = {}, {}
    models["G"] = fit_G(tr[G_COLS].values, ytr)
    models["R1_cues"], info["R1_cues"] = fit_lr_grouped(Xtr_c, ytr, gtr)
    models["R1_full"], info["R1_full"] = fit_lr_grouped(Xtr_f, ytr, gtr)
    models["R1_GBT_cues"], info["R1_GBT_cues"] = fit_gbt_grouped(Xtr_c, ytr, gtr)
    models["R1_GBT_full"], info["R1_GBT_full"] = fit_gbt_grouped(Xtr_f, ytr, gtr)
    lr = models["R1_cues"].named_steps["logisticregression"]
    info["R1_cues"]["coef_std"] = dict(zip(CUE_COLS, map(float, lr.coef_[0])))   # descriptive only (D18 §4)
    R["fit"] = info
    pickle.dump(models, open(os.path.join(a.study, "stageB_models.pkl"), "wb"))
    cols = {"G": G_COLS, "R1_cues": CUE_COLS, "R1_full": CUE_COLS + G_COLS,
            "R1_GBT_cues": CUE_COLS, "R1_GBT_full": CUE_COLS + G_COLS}
    for k, m in models.items():
        va[k] = m.predict_proba(va[cols[k]].values)[:, 1]

    # GBT partial dependence on val-like grid: direction of each cue (D18 §4: directions from GBT, not LR coef)
    gb = models["R1_GBT_cues"]
    base = tr[CUE_COLS].copy()
    gdir = {}
    for c, (lo, hi) in {"walking": (0, 1), "looking": (0, 1), "intersection": (0, 1)}.items():
        b0, b1 = base.copy(), base.copy(); b0[c] = lo; b1[c] = hi
        gdir[c] = float(gb.predict_proba(b1.values)[:, 1].mean() - gb.predict_proba(b0.values)[:, 1].mean())
    for lvl in (0, 1, 2):
        b = base.copy(); b["ctrl1"] = int(lvl == 1); b["ctrl2"] = int(lvl == 2)
        gdir[f"control={lvl}"] = float(gb.predict_proba(b.values)[:, 1].mean())
    R["gbt_cue_effects_train_pd"] = gdir

    # ---- pilot scores (B4)
    ps = pd.read_csv(a.pilot_scores).rename(columns={"ped": "track_id"})
    va = va.merge(ps[["track_id", "C1", "C2", "C3", "C4", "C5", "C6", "BLR"]], on="track_id", how="left")
    va.to_csv(os.path.join(a.study, "stageB_val_predictions.csv"), index=False)

    slices = {"all": np.ones(len(va), bool), "H": va.H.values == 1, "E": va.H.values == 0,
              "H30": va.H30.values == 1, "all_excl_flagged": ~va.track_id.isin(flagged).values,
              "H_excl_flagged": (va.H.values == 1) & ~va.track_id.isin(flagged).values}
    preds = ["R1_cues", "R1_full", "R1_GBT_cues", "R1_GBT_full", "G", "C1", "C2", "C3", "C4", "C5", "C6"]
    T = {}
    for sl, m in slices.items():
        d = va[m]
        T[sl] = {k: auc_ci(d.label, d[k], d["clip"]) for k in preds}
        T[sl]["inc_full_minus_G"] = diff_ci(d.label, d.R1_full, d.G, d["clip"])
        T[sl]["inc_GBTfull_minus_G"] = diff_ci(d.label, d.R1_GBT_full, d.G, d["clip"])
        T[sl]["R1cues_minus_C1"] = diff_ci(d.label, d.R1_cues, d.C1, d["clip"])
    R["val"] = T
    # per-cue univariate AUC by slice (oracle cue as a score)
    R["cue_auc_by_slice"] = {sl: {c: auc(va[m].label, va[m][c] if c != "control" else va[m].control)
                                  for c in ["walking", "looking", "intersection", "control"]}
                             for sl, m in slices.items()}
    json.dump(R, open(os.path.join(a.study, "stageB_results.json"), "w"), indent=1, default=float)
    write_report(a.study, R)


def write_report(study, R):
    V = R["val"]
    L = ["# Stage B report: geometry-hard split and CPU references (PIE val)", "",
         "*Code: `src/stageB.py`, `src/sor_stats.py`. Numbers: `stageB_results.json`; per-track: "
         "`stageB_val_predictions.csv`, `geometry_split.csv`. CIs: clip-cluster bootstrap (2,000; primary) in "
         "brackets; track-bootstrap and DeLong CIs are in the JSON. All models are trained on train only "
         "(843 tracks, 23 clips) and evaluated on val (239 tracks, 11 clips).*", "",
         "## B1–B2: geometry model and split", "",
         f"- G (pilot B-LR, 10 features), leave-one-clip-out over train + val (34 clips): AUC train "
         f"{R['G_loco_auc']['train']:.3f}, val {R['G_loco_auc']['val']:.3f}.",
         f"- Threshold maximising balanced accuracy on train OOF: p = {R['H_threshold']['t_balacc']:.3f} "
         f"(balanced accuracy {R['H_threshold']['train_oof_balacc']:.3f}).", "",
         "| Split / subset | n | positives | clips | positive rate |", "|---|---|---|---|---|"]
    for k, s in R["split_stats"].items():
        L.append(f"| {k} | {s['n']} | {s['pos']} | {s['clips']} | {s['pos_rate']} |")
    L += ["", "H = unsure (|p_G − 0.5| < 0.25) or misclassified at that threshold; E = complement; "
          "H30 = bottom 30% of per-track log-likelihood of the true label (sensitivity).", "",
          "## B3–B4: AUC on val by slice (clip-cluster 95% CI)", "",
          "| Predictor | all | H | E | H30 (sens.) | all excl. flagged |", "|---|---|---|---|---|---|"]
    names = {"R1_cues": "R1-cues (LR, 5 cue indicators)", "R1_full": "R1-full (cues + G features)",
             "R1_GBT_cues": "R1-GBT cues only", "R1_GBT_full": "R1-GBT full", "G": "G alone (trained on train)",
             "C1": "Pilot C1 = R0 (Qwen-3B, video + speed)", "C2": "Pilot C2 (video, no speed text)",
             "C3": "Pilot C3 (gray frames + speed)", "C4": "Pilot C4 (gray frames, no speed: constant score)", "C5": "Pilot C5 (pedestrian masked)",
             "C6": "Pilot C6 (same-size area masked elsewhere)"}
    for k, n in names.items():
        row = [fmt(V[sl][k]) for sl in ("all", "H", "E", "H30", "all_excl_flagged")]
        if k == "G":
            row[1] = row[1] + " *(chance by construction; not a comparison)*"
            row[3] = row[3] + " *(idem)*"
        L.append(f"| {n} | " + " | ".join(row) + " |")
    L += ["", "**Incremental value over geometry (paired, same tracks):**", "",
          "| Quantity | all | H | E | all excl. flagged |", "|---|---|---|---|---|"]
    for k, n in (("inc_full_minus_G", "AUC(R1-full) − AUC(G)"), ("inc_GBTfull_minus_G", "AUC(R1-GBT full) − AUC(G)"),
                 ("R1cues_minus_C1", "AUC(R1-cues) − AUC(C1)")):
        L.append(f"| {n} | " + " | ".join(fmt(V[sl][k], "diff") for sl in ("all", "H", "E", "all_excl_flagged")) + " |")
    L += ["", "**Oracle cue as a score (univariate AUC on val):**", "",
          "| Cue | all | H | E |", "|---|---|---|---|"]
    for c in ["walking", "looking", "intersection", "control"]:
        L.append(f"| {c} | " + " | ".join(f"{R['cue_auc_by_slice'][s][c]:.3f}" for s in ("all", "H", "E")) + " |")
    f = R["fit"]
    L += ["", "**Fits (train, clip-grouped 5-fold CV):** "
          f"R1-cues C = {f['R1_cues']['C']:.3g} (CV AUC {f['R1_cues']['cv_auc']:.3f}); "
          f"R1-full C = {f['R1_full']['C']:.3g} (CV AUC {f['R1_full']['cv_auc']:.3f}); "
          f"GBT cues {f['R1_GBT_cues']['params']} (CV {f['R1_GBT_cues']['cv_auc']:.3f}); "
          f"GBT full {f['R1_GBT_full']['params']} (CV {f['R1_GBT_full']['cv_auc']:.3f}).", "",
          "**Cue directions (D18: read from GBT, not LR coefficients).** GBT cues-only, train, mean predicted "
          "P(cross) when setting the cue for every train track (partial dependence): " +
          "; ".join(f"{k} {v:+.3f}" if "control" not in k else f"{k}: {v:.3f}"
                    for k, v in R["gbt_cue_effects_train_pd"].items()) + ". "
          "Standardised LR coefficients (descriptive only): " +
          ", ".join(f"{k} {v:+.2f}" for k, v in f["R1_cues"]["coef_std"].items()) + ".", ""]
    open(os.path.join(study, "stageB_report.md"), "w", encoding="utf-8").write("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
