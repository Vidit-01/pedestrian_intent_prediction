"""Phase 2b Step 1: geometry audit (prereg_2b.md §2). Local CPU. Diagnostic: bounds only the claim "the VLM adds
nothing over geometry"; P1 is not touched.

  python phase2b/src/audit_geometry.py --study . --pie <PIE repo>/annotations --samples outputs/samples_all
        [--splits train val test] [--tag dryrun]

G = the pilot's B-LR (10 features; stageB.fit_G). Train: 5-fold cross-fitting with Phase 2a's folds_train.csv
(grouped by clip). Val / test: G fitted on all of train S1, applied once (for the full feature set this is the frozen
stageB_models.pkl G; the refit is checked to give identical predictions).
Data-validity gate: S1 is rebuilt from the PIE annotations with the pilot's build_s1 and must equal the existing
samples (ped, f0, f1, label, tte) exactly; otherwise the script stops.
"""
import argparse, json, os, pickle, random, sys
from collections import Counter
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ST = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ST, "src"))
sys.path.insert(0, os.path.join(ST, "..", "src"))
from sor_stats import SEED, auc, auc_ci, fmt  # noqa: E402
from stageB import G_COLS, fit_G  # noqa: E402
import pidvlm  # noqa: E402
from pidvlm import OBS, SPLITS, _row, _video_index, build_s1, load_db_local  # noqa: E402


def blr_features(r):
    """Copy of the pilot's src/analysis.py blr_features (same 10 features, same order as G_COLS)."""
    b0, b1 = r["boxes"][0], r["boxes"][-1]
    cx = lambda b: (b[0] + b[2]) / 2
    h = lambda b: b[3] - b[1]
    return [r["v0"], r["v1"], r["v1"] - r["v0"], r["v_mean"],
            cx(b1), (b1[1] + b1[3]) / 2, b1[2] - b1[0], h(b1),
            cx(b1) - cx(b0), h(b1) - h(b0)]

GROUPS = {"position": ["G_cx", "G_cy"], "scale": ["G_w", "G_h"], "motion": ["G_dcx", "G_dh"],
          "speed": ["G_v0", "G_v1", "G_dv", "G_v_mean"]}
assert sorted(sum(GROUPS.values(), [])) == sorted(G_COLS)
TTE_BINS = [(30, 40), (40, 50), (50, 61)]          # 30–40 / 40–50 / 50–60 frames (tte ∈ {30, 36, ..., 60})
NBINS_PM = 10


def feats_df(rows):
    X = np.array([blr_features(r) for r in rows], float)
    return pd.DataFrame(X, columns=G_COLS)


def rel_pos(r):
    """Relative track position of the window end, as the pilot's S2: (f1 − track start) / (track end − start + 1)."""
    return (r["f1"] - r["track_start"]) / (r["track_end"] - r["track_start"] + 1)


def check_s1(db, split, samples_dir):
    rows, _ = build_s1(db, SPLITS[split])
    ours = {r["ped"]: (r["f0"], r["f1"], r["label"], r["tte"]) for r in rows}
    ref = {}
    for l in open(os.path.join(samples_dir, f"samples_{split}_S1.jsonl")):
        r = json.loads(l)
        ref[r["ped"]] = (r["f0"], r["f1"], r["label"], r["tte"])
    mism = sum(ours.get(p) != v for p, v in ref.items())
    return dict(n_rebuilt=len(ours), n_existing=len(ref), mismatches=int(mism),
                only_rebuilt=len(set(ours) - set(ref)), only_existing=len(set(ref) - set(ours))), rows


def phase_matched(db, split, s1_rows, seed=SEED):
    """Positives keep their S1 window (30–60 frames before the event). Each non-crossing S1 track gets a new window:
    all 16-frame windows of the track truncated at crossing_point (as S1), binned by relative position (10 equal
    bins); a bin is drawn from the positives' histogram (seed 0); if the track has no window in it, the bin is redrawn
    among the track's bins weighted by the positives' histogram (the pilot S2 rule); dropped if none has mass."""
    pos = [r for r in s1_rows if r["label"] == 1]
    hist = np.histogram([rel_pos(r) for r in pos], bins=NBINS_PM, range=(0, 1))[0].astype(float)
    binof = lambda x: min(int(x * NBINS_PM), NBINS_PM - 1)
    rng, log, out = random.Random(seed), Counter(), list(pos)
    idx = {}
    for s in SPLITS[split]:
        for v, vid in db[s].items():
            idx[(s, v)] = _video_index(vid)
    for r in s1_rows:
        if r["label"] == 1:
            continue
        p = db[r["set"]][r["video"]]["ped_annotations"][r["ped"]]
        frames = p["frames"]
        L = frames.index(r["event"]) + 1
        T = frames[-1] - frames[0] + 1
        cands = [(i, (frames[i + OBS - 1] - frames[0]) / T) for i in range(0, L - OBS + 1)]
        b = rng.choices(range(NBINS_PM), weights=hist)[0]
        inb = [c for c in cands if binof(c[1]) == b]
        if not inb:
            avail = sorted({binof(c[1]) for c in cands})
            w = [hist[k] for k in avail]
            if not cands or sum(w) == 0:
                log["neg_dropped_no_bin_mass"] += 1
                continue
            b = rng.choices(avail, weights=w)[0]
            inb = [c for c in cands if binof(c[1]) == b]
            log["neg_bin_redrawn"] += 1
        i, _ = rng.choice(inb)
        speed, by_frame = idx[(r["set"], r["video"])]
        nr = _row(r["set"], r["video"], r["ped"], p, i, by_frame, speed, event=r["event"],
                  tte=r["event"] - frames[i + OBS - 1], n_cands=len(cands))
        log["neg_noncontiguous"] += 1 - nr["contiguous"]
        out.append(nr)
    log["pos_r_hist"] = hist.astype(int).tolist()
    return out, dict(log)


def slice_stats(y, clips):
    return dict(n=int(len(y)), pos=int(np.sum(y)), clips=int(len(np.unique(clips))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--study", default=ST)
    ap.add_argument("--pie", required=True)
    ap.add_argument("--samples", required=True)
    ap.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    st = a.study
    out_dir = os.path.join(st, "phase2b")
    db = load_db_local(a.pie, sum((SPLITS[s] for s in set(a.splits) | {"train"}), []))
    R = {"validity": {}, "splits": {}}

    # ---- data-validity gate + samples
    S1 = {}
    for sp in set(a.splits) | {"train"}:
        R["validity"][sp], S1[sp] = check_s1(db, sp, a.samples)
        v = R["validity"][sp]
        if v["mismatches"] or v["only_rebuilt"] or v["only_existing"]:
            json.dump(R, open(os.path.join(out_dir, f"audit_geometry{a.tag}_STOPPED.json"), "w"), indent=1)
            raise SystemExit(f"DATA-VALIDITY FAIL on {sp}: {v}")
    cues = {sp: pd.read_csv(os.path.join(st, f"cues_{sp}.csv"), keep_default_na=False).set_index("track_id")
            for sp in S1}
    for sp, rows in S1.items():                      # features from samples == cues csv (exact)
        F = feats_df(rows).set_index(pd.Index([r["ped"] for r in rows]))
        d = np.abs(F[G_COLS].values - cues[sp].loc[F.index, G_COLS].values.astype(float)).max()
        R["validity"][sp]["max_abs_feature_diff_vs_cues_csv"] = float(d)
        if d > 1e-6:
            raise SystemExit(f"DATA-VALIDITY FAIL: G features differ from cues_{sp}.csv by {d}")

    folds = pd.read_csv(os.path.join(st, "folds_train.csv")).set_index("track_id")
    tr = cues["train"]
    Xtr_all, ytr = tr[G_COLS], tr.label.values
    fold_tr = folds.loc[tr.index, "fold"].values
    sets = {"full": G_COLS}
    for g, cols in GROUPS.items():
        sets[f"only_{g}"] = cols
        sets[f"drop_{g}"] = [c for c in G_COLS if c not in cols]

    # ---- fit: per feature set, all-train model + per-fold models
    models = {}
    for name, cols in sets.items():
        models[name] = {"all": fit_G(Xtr_all[cols].values, ytr)}
        for k in sorted(np.unique(fold_tr)):
            m = fold_tr != k
            models[name][k] = fit_G(Xtr_all[cols].values[m], ytr[m])
    M = pickle.load(open(os.path.join(st, "stageB_models.pkl"), "rb"))
    R["frozen_G_identical"] = bool(np.allclose(M["G"].predict_proba(Xtr_all.values)[:, 1],
                                               models["full"]["all"].predict_proba(Xtr_all.values)[:, 1]))

    def predict(name, X, fold=None):
        cols = sets[name]
        if fold is None:
            return models[name]["all"].predict_proba(X[cols].values)[:, 1]
        p = np.full(len(X), np.nan)
        for k in np.unique(fold):
            m = fold == k
            p[m] = models[name][k].predict_proba(X[cols].values[m])[:, 1]
        return p

    for sp in a.splits:
        rows = S1[sp]
        C = cues[sp].loc[[r["ped"] for r in rows]]
        y, cl = C.label.values, C["clip"].values
        fold = folds.loc[C.index, "fold"].values if sp == "train" else None
        res = {"n": slice_stats(y, cl), "ablation": {}, "tte": {}, "relpos": {}}
        P = {name: predict(name, C, fold) for name in sets}
        for name in sets:
            res["ablation"][name] = auc_ci(y, P[name], cl)
        tte = C.tte.values.astype(int)
        for lo, hi in TTE_BINS:
            m = (tte >= lo) & (tte < hi)
            res["tte"][f"{lo}-{min(hi, 60)}"] = auc_ci(y[m], P["full"][m], cl[m])
        rp = np.array([rel_pos(r) for r in rows])
        q = np.quantile(rp, [0.2, 0.4, 0.6, 0.8])
        qi = np.digitize(rp, q)
        res["relpos_edges"] = [float(x) for x in q]
        for k in range(5):
            m = qi == k
            res["relpos"][f"Q{k + 1}"] = {**auc_ci(y[m], P["full"][m], cl[m]),
                                          "relpos_range": [float(rp[m].min()), float(rp[m].max())]}
        res["relpos_pos_vs_neg_mean"] = dict(pos=float(rp[y == 1].mean()), neg=float(rp[y == 0].mean()))
        # ---- phase-matched sample
        pm, log = phase_matched(db, sp, rows)
        pmF = feats_df(pm)
        pmF.index = [r["ped"] for r in pm]
        ypm = np.array([r["label"] for r in pm]); clpm = cues[sp].loc[pmF.index, "clip"].values
        fpm = folds.loc[pmF.index, "fold"].values if sp == "train" else None
        ppm = predict("full", pmF, fpm)
        rp_pm = np.array([rel_pos(r) for r in pm])
        res["phase_matched"] = dict(log=log, **{"auc": auc_ci(ypm, ppm, clpm)},
                                    relpos_mean=dict(pos=float(rp_pm[ypm == 1].mean()), neg=float(rp_pm[ypm == 0].mean())),
                                    tte_neg_mean=float(np.mean([r["tte"] for r in pm if r["label"] == 0])))
        # drop S1 -> PM, paired on the tracks present in both (clip-cluster CI)
        s1p = pd.Series(P["full"], index=C.index)
        common = [p for p in pmF.index]
        ys, a1, a2 = C.loc[common, "label"].values, s1p.loc[common].values, ppm
        clc = C.loc[common, "clip"].values
        from sor_stats import _boot_idx, _pct
        rng = np.random.default_rng(SEED)
        bs = [auc(ys[i], a1[i]) - auc(ys[i], a2[i]) for i in _boot_idx(clc, "clip", rng)]
        res["phase_matched"]["drop_S1_minus_PM"] = dict(diff=float(auc(ys, a1) - auc(ys, a2)), ci_clip=_pct(bs),
                                                        **slice_stats(ys, clc))
        R["splits"][sp] = res
    json.dump(R, open(os.path.join(out_dir, f"audit_geometry{a.tag}.json"), "w"), indent=1, default=float)
    write_md(R, os.path.join(out_dir, f"audit_geometry{a.tag}.md"), a.tag)
    print("wrote", os.path.join(out_dir, f"audit_geometry{a.tag}.md"))


def nstr(r):
    return f"{r['n']} / {r['pos']} / {r['clips']}"


def write_md(R, path, tag):
    L = [f"# Phase 2b Step 1: geometry audit{' (' + tag.strip('_') + ')' if tag else ''}", "",
         "**Tag: diagnostic on frozen test scores.** Bounds only the claim \"the VLM adds nothing over geometry\". "
         "Does not touch P1. Brackets: 95% clip-cluster CIs (2,000 resamples). Train = 5-fold cross-fitted (Phase 2a "
         "folds); val / test = G fitted on all of train S1.", "",
         "## Data validity", "", "| Split | S1 rebuilt from annotations vs existing samples | max feature diff |", "|---|---|---|"]
    for sp, v in R["validity"].items():
        L.append(f"| {sp} | {v['n_rebuilt']} vs {v['n_existing']}, {v['mismatches']} mismatches | "
                 f"{v.get('max_abs_feature_diff_vs_cues_csv', float('nan')):.1e} |")
    L += ["", f"Refit full G on all train equals the frozen `stageB_models.pkl` G: {R['frozen_G_identical']}.", ""]
    sps = list(R["splits"])
    L += ["## G feature-group ablation (AUC)", "", "| Features | " + " | ".join(sps) + " |", "|---|" + "---|" * len(sps)]
    for name in R["splits"][sps[0]]["ablation"]:
        L.append(f"| {name} | " + " | ".join(fmt(R["splits"][s]["ablation"][name]) for s in sps) + " |")
    L.append("| n / crossers / clips | " + " | ".join(nstr(R["splits"][s]["n"]) for s in sps) + " |")
    L += ["", "## G AUC by time-to-event bin (frames)", "", "| TTE | " + " | ".join(sps) + " |", "|---|" + "---|" * len(sps)]
    for b in R["splits"][sps[0]]["tte"]:
        L.append(f"| {b} | " + " | ".join(f"{fmt(R['splits'][s]['tte'][b])} ({nstr(R['splits'][s]['tte'][b])})"
                                           for s in sps) + " |")
    L += ["", "## G AUC by relative track position of the window end (quintiles within split)", "",
          "| Quintile | " + " | ".join(sps) + " |", "|---|" + "---|" * len(sps)]
    for q in R["splits"][sps[0]]["relpos"]:
        L.append(f"| {q} | " + " | ".join(
            f"{fmt(R['splits'][s]['relpos'][q])} ({nstr(R['splits'][s]['relpos'][q])}; "
            f"r {R['splits'][s]['relpos'][q]['relpos_range'][0]:.2f}–{R['splits'][s]['relpos'][q]['relpos_range'][1]:.2f})"
            for s in sps) + " |")
    L.append("| mean r, crossers / non-crossers | " + " | ".join(
        f"{R['splits'][s]['relpos_pos_vs_neg_mean']['pos']:.2f} / {R['splits'][s]['relpos_pos_vs_neg_mean']['neg']:.2f}"
        for s in sps) + " |")
    L += ["", "## Phase-matched sample (positives keep S1 windows; non-crossing windows matched on relative position)", "",
          "| | " + " | ".join(sps) + " |", "|---|" + "---|" * len(sps)]
    L.append("| G AUC, S1 | " + " | ".join(fmt(R["splits"][s]["ablation"]["full"]) for s in sps) + " |")
    L.append("| G AUC, phase-matched | " + " | ".join(fmt(R["splits"][s]["phase_matched"]["auc"]) for s in sps) + " |")
    L.append("| Drop, S1 − phase-matched | " + " | ".join(fmt(R["splits"][s]["phase_matched"]["drop_S1_minus_PM"], "diff")
                                                        for s in sps) + " |")
    L.append("| n / crossers / clips (PM) | " + " | ".join(nstr(R["splits"][s]["phase_matched"]["auc"]) for s in sps) + " |")
    L.append("| mean r crossers / non-crossers (PM) | " + " | ".join(
        f"{R['splits'][s]['phase_matched']['relpos_mean']['pos']:.2f} / {R['splits'][s]['phase_matched']['relpos_mean']['neg']:.2f}"
        for s in sps) + " |")
    L.append("| sampling log | " + " | ".join(str({k: v for k, v in R["splits"][s]["phase_matched"]["log"].items()
                                                   if k != "pos_r_hist"}) for s in sps) + " |")
    open(path, "w", encoding="utf-8").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
