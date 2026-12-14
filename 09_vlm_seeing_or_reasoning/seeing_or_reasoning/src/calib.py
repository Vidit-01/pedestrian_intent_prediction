"""Phase 2a: calibration run, cross-fitted PIE-train replication (Qwen2.5-VL-3B). Pre-registered in prereg_calib.md.

  python src/calib.py folds --study .                       -> folds_train.csv (5 clip-grouped folds, seed 0)
  python src/calib.py fit   --study . --d3 <val D3 parquet> -> frozen_calib.json (t_c, alpha_c, beta_c; PIE val only)
  python src/calib.py jobs  --study . --stage perception|r2 --samples <dir>      -> jobs/jobs_<stage>_train.jsonl
  python src/calib.py jobs  --study . --stage r4 --samples <dir> --d3 <train D3 parquet> [...] -> jobs/jobs_R4_train.jsonl
  python src/calib.py final --study . --split train --d3 ... --r2 ... --r4 ...  -> calib_<split>.json / .md / predictions
        (--split val = the pre-commit dry run on existing val outputs; R4 under (b)/(c) do not exist on val -> NaN)

Nothing in this file reads PIE test. frozen_calib.json is fitted once on val and never refit.
"""
import argparse, json, os, pickle, sys, hashlib
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from analysis import G_COLS, TRUTH, order_mean, sig  # noqa: E402
from prompts import stage_c_jobs, stage_d_jobs, text_prompt  # noqa: E402
from sor_stats import B, SEED, auc  # noqa: E402

CUES = ["walking", "looking", "crosswalk", "signal", "intersection"]
METHODS = ["a", "b", "c"]
N_FOLDS = 5


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


# --------------------------------------------------------------------------------------------- folds
def make_folds(cues, seed=SEED, k=N_FOLDS):
    """Clip-grouped folds balanced on crossers AND tracks (so fold crossing rates are similar; D30): clips shuffled (seed),
    sorted by track count (desc, stable); each clip goes to the fold that minimises the resulting
    (tracks_f / (N/k))^2 + (crossers_f / (P/k))^2 (ties: lowest fold id). Then 2,000 seeded single-clip moves/swaps are
    tried and kept only if they lower sum_f [(tracks_f/(N/k) - 1)^2 + (crossers_f/(P/k) - 1)^2]."""
    g = cues.groupby("clip").agg(n=("label", "size"), pos=("label", "sum")).reset_index()
    rng = np.random.default_rng(seed)
    g = g.iloc[rng.permutation(len(g))].sort_values("n", ascending=False, kind="stable").reset_index(drop=True)
    Nt, Pt = g.n.sum() / k, g.pos.sum() / k
    load = np.zeros((k, 2))
    fold = np.zeros(len(g), int)
    for i, r in g.iterrows():
        cost = [((load[f, 0] + r.n) / Nt) ** 2 + ((load[f, 1] + r.pos) / Pt) ** 2 for f in range(k)]
        f = int(np.argmin(cost)); fold[i] = f; load[f] += (r.n, r.pos)

    def total(fd):
        L = np.zeros((k, 2))
        for i, f in enumerate(fd):
            L[f] += (g.n[i], g.pos[i])
        return float((((L[:, 0] / Nt) - 1) ** 2 + ((L[:, 1] / Pt) - 1) ** 2).sum()) if (np.bincount(fd, minlength=k) > 0).all() else np.inf
    best = total(fold)
    for _ in range(2000):
        cand = fold.copy()
        i = rng.integers(len(g))
        if rng.random() < 0.5:
            cand[i] = rng.integers(k)
        else:
            j = rng.integers(len(g)); cand[i], cand[j] = fold[j], fold[i]
        c = total(cand)
        if c < best:
            best, fold = c, cand
    return cues["clip"].map(dict(zip(g["clip"], fold))).astype(int)


def cmd_folds(a):
    c = pd.read_csv(os.path.join(a.study, "cues_train.csv"), keep_default_na=False)
    c["fold"] = make_folds(c)
    out = c[["track_id", "clip", "label", "fold"]]
    out.to_csv(os.path.join(a.study, "folds_train.csv"), index=False)
    print(out.groupby("fold").agg(tracks=("label", "size"), crossers=("label", "sum"), clips=("clip", "nunique")))


# --------------------------------------------------------------------------------------------- calibration (val only)
def best_scores(d3, best):
    _, P = order_mean(d3, ["ped", "cue", "view"])
    return pd.DataFrame({c: P[(P.cue == c) & (P.view == v)].set_index("ped").s for c, v in best.items()})


def cmd_fit(a):
    from sklearn.linear_model import LogisticRegression
    st = a.study
    fr = json.load(open(os.path.join(st, "frozen.json")))
    val = pd.read_csv(os.path.join(st, "cues_val.csv"), keep_default_na=False).set_index("track_id")
    S = best_scores(a.d3, fr["best_view"]).reindex(val.index)
    assert not S.isna().any().any(), "missing val perception scores"
    out = {"cues": {}}
    for c in CUES:
        s, y = S[c].values, val[TRUTH[c]].values.astype(int)
        n, k = len(s), int(round(y.mean() * len(s)))           # k = number of val tracks that are truly yes
        ss = np.sort(s)
        t = float((ss[n - k - 1] + ss[n - k]) / 2)               # midpoint -> val yes-rate == val prevalence exactly
        lr = LogisticRegression(C=1e6, max_iter=10000).fit(s.reshape(-1, 1), y)
        al, be = float(lr.coef_[0, 0]), float(lr.intercept_[0])
        p = sig(al * s + be)
        out["cues"][c] = dict(view=fr["best_view"][c], t=t, alpha=al, beta=be, val_n=n, val_prevalence=float(y.mean()),
                              val_yes_rate_a=float((s > 0).mean()), val_yes_rate_b=float((s > t).mean()),
                              val_yes_rate_c=float((p > 0.5).mean()), val_brier_c=float(np.mean((p - y) ** 2)),
                              val_brier_sigmoid_s=float(np.mean((sig(s) - y) ** 2)))
    out.update(control_rule="2 if signal yes else (1 if crosswalk yes else 0); 'yes' = s > 0 (a), s > t_c (b), "
                            "sigmoid(alpha_c*s+beta_c) > 0.5 (c)",
               fitted_on="PIE val only (239 tracks), existing D3 perception scores, frozen views, order-mean s",
               d3_sha256=[sha(p) for p in a.d3], note="Never refit after the Phase 2a commit.")
    json.dump(out, open(os.path.join(st, "frozen_calib.json"), "w"), indent=1)
    print(json.dumps(out["cues"], indent=1))


# --------------------------------------------------------------------------------------------- perceived cues a/b/c
def perceived_abc(S, cal):
    """S: DataFrame (index ped) of frozen-view scores per cue. Returns dict m -> DataFrame of binary cues, control level,
    and the continuous inputs used by the R3 routes."""
    K = cal["cues"]
    out = {}
    for m in METHODS:
        if m == "a":
            yes = {c: S[c] > 0 for c in CUES}
        elif m == "b":
            yes = {c: S[c] > K[c]["t"] for c in CUES}
        else:
            yes = {c: sig(K[c]["alpha"] * S[c] + K[c]["beta"]) > 0.5 for c in CUES}
        d = pd.DataFrame({c: pd.Series(yes[c], index=S.index).astype(int) for c in CUES})
        d["control"] = np.where(d.signal == 1, 2, np.where(d.crosswalk == 1, 1, 0))
        out[m] = d
    out["sig"] = pd.DataFrame({c: sig(S[c]) for c in CUES}, index=S.index)                         # route (a) inputs
    out["platt"] = pd.DataFrame({c: sig(K[c]["alpha"] * S[c] + K[c]["beta"]) for c in CUES}, index=S.index)  # (c)
    return out


def cmd_jobs(a):
    st = a.study
    cues_csv = os.path.join(st, "cues_train.csv")
    smp = os.path.join(a.samples, "samples_train_S1.jsonl")
    if a.stage == "perception":
        best = json.load(open(os.path.join(st, "frozen.json")))["best_view"]
        jobs = [j for j in stage_d_jobs(cues_csv, smp) if j["view"] == best[j["cue"]]]
    elif a.stage == "r2":
        jobs = [j for j in stage_c_jobs(cues_csv, smp) if j["variant"] == "oracle"]
    else:
        cal = json.load(open(os.path.join(st, "frozen_calib.json")))
        best = json.load(open(os.path.join(st, "frozen.json")))["best_view"]
        rows = {json.loads(l)["ped"]: json.loads(l) for l in open(smp)}
        S = best_scores(a.d3, best).reindex(list(rows))
        assert not S.isna().any().any(), "missing train perception scores"
        PC = perceived_abc(S, cal)
        jobs = []
        for m in METHODS:
            for pid, r in PC[m].iterrows():
                cc = dict(walking=int(r.walking), looking=int(r.looking), intersection=int(r.intersection),
                          control=int(r.control))
                for speed in (True, False):
                    for order in ("YN", "NY"):
                        jobs.append(dict(key=f"{pid}|R4|{m}|sp{int(speed)}|{order}", ped=pid, cond="R4", variant=m,
                                         speed=speed, order=order, kind="text", view=None, cues=cc,
                                         text=text_prompt(cc, speed, order, rows[pid]["v0"], rows[pid]["v1"])))
    name = {"perception": "jobs_P_train.jsonl", "r2": "jobs_R2_train.jsonl", "r4": "jobs_R4_train.jsonl"}[a.stage]
    out = os.path.join(st, "jobs", name)
    with open(out, "w", encoding="utf-8") as f:
        for j in jobs:
            f.write(json.dumps(j) + "\n")
    print(len(jobs), "jobs ->", out)


# --------------------------------------------------------------------------------------------- cross-fitting
def crossfit(T, PC):
    """Out-of-fold predictions. For each fold k: fit G, R1, R1-full and R3-learned on the other folds, predict fold k.
    Fixed-R1 routes (R3_a/b/c) push each track's perceived inputs through that track's out-of-fold R1."""
    from stageB import fit_G, fit_lr_grouped
    T = T.copy()
    Xo = np.column_stack([T.walking, T.looking, T.intersection, T.control == 1, T.control == 2]).astype(float)
    def ctrl(d): return [(d.control == 1).astype(float).values, (d.control == 2).astype(float).values]
    pa, pb, pc_, pp = PC["a"].loc[T.track_id], PC["b"].loc[T.track_id], PC["c"].loc[T.track_id], PC["platt"].loc[T.track_id]
    sg = PC["sig"].loc[T.track_id]
    X_a = np.column_stack([sg.walking, sg.looking, sg.intersection, *ctrl(pa)])
    X_b = np.column_stack([pb.walking, pb.looking, pb.intersection, *ctrl(pb)]).astype(float)
    X_c = np.column_stack([pp.walking, pp.looking, pp.intersection, *ctrl(pc_)])
    X_d = np.column_stack([pp[c] for c in CUES] + ctrl(pc_))
    Xg = T[G_COLS].values.astype(float)
    y, grp = T.label.values, T["clip"].values
    cols = ["G", "R1", "R1_full", "R3_a", "R3_b", "R3_c", "R3_learned"]
    P = {c: np.full(len(T), np.nan) for c in cols}
    info = {}
    for k in sorted(T.fold.unique()):
        tr, te = T.fold.values != k, T.fold.values == k
        g = fit_G(Xg[tr], y[tr])
        r1, i1 = fit_lr_grouped(Xo[tr], y[tr], grp[tr])
        rf, i2 = fit_lr_grouped(np.column_stack([Xo, Xg])[tr], y[tr], grp[tr])
        rd, i3 = fit_lr_grouped(X_d[tr], y[tr], grp[tr])
        P["G"][te] = g.predict_proba(Xg[te])[:, 1]
        P["R1"][te] = r1.predict_proba(Xo[te])[:, 1]
        P["R1_full"][te] = rf.predict_proba(np.column_stack([Xo, Xg])[te])[:, 1]
        for m, X in (("a", X_a), ("b", X_b), ("c", X_c)):
            P[f"R3_{m}"][te] = r1.predict_proba(X[te])[:, 1]
        P["R3_learned"][te] = rd.predict_proba(X_d[te])[:, 1]
        info[int(k)] = dict(n_train=int(tr.sum()), n_test=int(te.sum()), R1=i1, R1_full=i2, R3_learned=i3)
    for c in cols:
        T[c] = P[c]
    return T, info


# --------------------------------------------------------------------------------------------- statistics
def boot_indices(clips, n=B, seed=SEED):
    """One set of clip-cluster resamples, shared by every estimand."""
    clips = np.asarray(clips)
    uc = np.unique(clips); mem = {c: np.flatnonzero(clips == c) for c in uc}
    rng = np.random.default_rng(seed)
    return [np.concatenate([mem[c] for c in rng.choice(uc, len(uc))]) for _ in range(n)]


def boot_auc_matrix(y, preds, idx):
    """AUC of every predictor on the full sample and on each resample (rows = resamples)."""
    full = {k: auc(y, v) for k, v in preds.items()}
    M = {k: np.array([auc(y[i], v[i]) for i in idx]) for k, v in preds.items()}
    return full, M


def pct(v):
    v = np.asarray(v, float); v = v[~np.isnan(v)]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if len(v) > 20 else [np.nan, np.nan]


def pboot(v):
    """Two-sided bootstrap p-value for H0: estimand = 0."""
    v = np.asarray(v, float); v = v[~np.isnan(v)]
    if len(v) == 0:
        return np.nan
    return float(min(1.0, 2 * min((v <= 0).mean(), (v >= 0).mean())))


def holm(ps):
    keys = [k for k, p in ps.items() if not np.isnan(p)]
    order = sorted(keys, key=lambda k: ps[k])
    adj, run = {}, 0.0
    for i, k in enumerate(order):
        run = max(run, min(1.0, (len(order) - i) * ps[k]))
        adj[k] = run
    return {k: adj.get(k, np.nan) for k in ps}


def classify(E):
    """Mechanical interpretation table (prereg_calib.md §5). First matching row wins, in the listed order."""
    p1a = E["E1_P1_a"]
    if not (p1a["ci"][0] > 0):
        return "NO GAP TO CLOSE (P1_a CI includes 0; closure undefined)", None
    cl = {m: E[f"E2_closure_{m}"] for m in ("b", "c") if not np.isnan(E[f"E2_closure_{m}"]["est"])}
    if not cl:
        return "UNCLASSIFIED (no closure estimate)", None
    m = max(cl, key=lambda m: cl[m]["est"])
    c, d = cl[m], E["E4_gap_d"]
    c_excl0 = c["ci"][0] > 0
    d_pos, d_incl0 = d["ci"][0] > 0, d["ci"][0] <= 0 <= d["ci"][1]
    if c["est"] >= 0.5 and c_excl0 and d_incl0:
        return "CALIBRATION-DOMINANT", m
    if 0.2 <= c["est"] < 0.5 and d_pos:
        return "MIXED", m
    if (c["est"] < 0.2 or not c_excl0) and d_pos:
        return "PERCEPTION-DOMINANT (extracted cue representations are less useful under this protocol)", m
    if d["est"] <= 0:
        return "REPRESENTATION/MISMATCH (R3-learned >= R1)", m
    return "UNCLASSIFIED (no row of the pre-registered table matches)", m


def estimands(T):
    y, cl = T.label.values, T["clip"].values
    idx = boot_indices(cl)
    names = ["R2", "R2_sp0", "R4_a", "R4_b", "R4_c", "R4_a_sp0", "R4_b_sp0", "R4_c_sp0", "R1", "R3_a", "R3_b", "R3_c",
             "R3_learned", "G", "R1_full"]
    preds = {k: T[k].values.astype(float) for k in names if k in T}
    full, M = boot_auc_matrix(y, preds, idx)
    E = {}

    def diff(name, a, b):
        est = full[a] - full[b] if not (np.isnan(full[a]) or np.isnan(full[b])) else np.nan
        v = M[a] - M[b]
        E[name] = dict(est=float(est), ci=pct(v) if not np.isnan(est) else [np.nan, np.nan],
                       p=pboot(v) if not np.isnan(est) else np.nan)
    for m in METHODS:
        diff(f"E1_P1_{m}", "R2", f"R4_{m}")
    for m in ("b", "c"):
        num, den = M[f"R4_{m}"] - M["R4_a"], M["R2"] - M["R4_a"]
        est = (full[f"R4_{m}"] - full["R4_a"]) / (full["R2"] - full["R4_a"])
        ok = den > 0
        r = np.where(ok, num / np.where(ok, den, 1), np.nan)
        E[f"E2_closure_{m}"] = dict(est=float(est), ci=pct(r), p=pboot(num) if not np.isnan(est) else np.nan,
                                    resamples_denominator_le0=int((~ok).sum()))
    for m in METHODS:
        diff(f"E3_S1_{m}", "R1", f"R3_{m}")
    diff("E4_gap_d", "R1", "R3_learned")
    H = holm({k: v["p"] for k, v in E.items()})
    for k in E:
        E[k]["p_holm"] = H[k]
    E_desc = {}
    for nm, a_, b_ in (("oracle_to_VLM_gap_R1_minus_R2_sp0", "R1", "R2_sp0"), ("P1_a_speed_off", "R2_sp0", "R4_a_sp0"),
                       ("P1_b_speed_off", "R2_sp0", "R4_b_sp0"), ("P1_c_speed_off", "R2_sp0", "R4_c_sp0"),
                       ("R1_full_minus_G", "R1_full", "G")):
        est = full[a_] - full[b_]
        v = M[a_] - M[b_]
        E_desc[nm] = dict(est=float(est), ci=pct(v) if not np.isnan(est) else [np.nan, np.nan])
    A = {k: dict(auc=float(full[k]), ci=pct(M[k])) for k in preds}
    return A, E, E_desc


def cue_table(T, PC, cal):
    rows = {}
    for c in CUES:
        y = T[TRUTH[c]].values.astype(float)
        r = dict(prevalence=float(y.mean()))
        for m in METHODS:
            r[f"yes_rate_{m}"] = float(PC[m].loc[T.track_id, c].mean())
        p = PC["platt"].loc[T.track_id, c].values
        r["brier_c"] = float(np.mean((p - y) ** 2)); r["brier_prevalence_only"] = float(np.mean((y.mean() - y) ** 2))
        r["brier_sigmoid_s"] = float(np.mean((PC["sig"].loc[T.track_id, c].values - y) ** 2))
        rows[c] = r
    ctl = {}
    for m in METHODS:
        ctl[m] = dict(yes_rate=dict(PC[m].loc[T.track_id, "control"].value_counts(normalize=True).sort_index().round(4)),
                      accuracy=float((PC[m].loc[T.track_id, "control"].values == T.control.values).mean()))
    ctl["true"] = dict(T.control.value_counts(normalize=True).sort_index().round(4))
    return rows, ctl


def cmd_final(a):
    st, sp = a.study, a.split
    cal = json.load(open(os.path.join(st, "frozen_calib.json")))
    best = json.load(open(os.path.join(st, "frozen.json")))["best_view"]
    T = pd.read_csv(os.path.join(st, f"cues_{sp}.csv"), keep_default_na=False)
    if sp == "train":
        F = pd.read_csv(os.path.join(st, "folds_train.csv"), keep_default_na=False)
        T = T.merge(F[["track_id", "fold"]], on="track_id")
    else:                                   # dry run only: same fold procedure on the val clips
        T["fold"] = make_folds(T)
    S = best_scores(a.d3, best).reindex(T.track_id)
    checks = dict(n=len(T), crossers=int(T.label.sum()), clips=int(T["clip"].nunique()),
                  missing_perception=int(S.isna().any(axis=1).sum()))
    PC = perceived_abc(S, cal)
    T, info = crossfit(T, PC)
    _, R2 = order_mean(a.r2, ["ped", "variant", "speed"])
    R2 = R2[R2.variant == "oracle"]
    for spd, suf in ((True, ""), (False, "_sp0")):
        T[f"R2{suf}"] = T.track_id.map(R2[R2.speed == spd].set_index("ped").s)
    _, R4 = order_mean(a.r4, ["ped", "variant", "speed"])
    for m in METHODS:
        for spd, suf in ((True, ""), (False, "_sp0")):
            src = "perceived" if (sp == "val" and m == "a") else m      # val dry run: R4 (a) = existing D5 'perceived'
            T[f"R4_{m}{suf}"] = T.track_id.map(R4[(R4.variant == src) & (R4.speed == spd)].set_index("ped").s)
    checks["missing_R2"] = int(T.R2.isna().sum())
    checks.update({f"missing_R4_{m}": int(T[f"R4_{m}"].isna().sum()) for m in METHODS})
    A, E, D = estimands(T)
    for k in A:                             # descriptive guard against pooling artefacts: mean of within-fold AUCs
        A[k]["fold_mean_auc"] = float(np.nanmean([auc(g.label.values, g[k].values) for _, g in T.groupby("fold")]))
    row, m = classify(E)
    cues, ctl = cue_table(T, PC, cal)
    R = dict(split=sp, dry_run=sp == "val", checks=checks, folds=info, auc=A, estimands=E, descriptive=D,
             interpretation=dict(row=row, closure_method_used=m), cue_calibration=cues, control=ctl,
             frozen_calib_sha256=sha(os.path.join(st, "frozen_calib.json")))
    tag = f"calib_{sp}"
    json.dump(R, open(os.path.join(st, f"{tag}.json"), "w"), indent=1, default=float)
    T.to_csv(os.path.join(st, f"{tag}_predictions.csv"), index=False)
    write_md(st, tag, R)
    print("interpretation:", row)


def f3(x):
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:+.3f}"


def ci(c):
    return "—" if np.isnan(c[0]) else f"[{c[0]:+.2f}, {c[1]:+.2f}]"


def write_md(st, tag, R):
    L = [f"# Phase 2a calibration, cross-fitted {R['split']} {'(DRY RUN on val: in-sample calibration, R4 b/c absent)' if R['dry_run'] else 'replication'}",
         "", f"Checks: {json.dumps(R['checks'])}", "", "## AUC", "", "| Predictor | AUC (pooled) | 95% clip CI | mean within-fold AUC |", "|---|---|---|---|"]
    for k, v in R["auc"].items():
        L.append(f"| {k} | {v['auc']:.3f} | {ci(v['ci'])} | {v.get('fold_mean_auc', float('nan')):.3f} |")
    L += ["", "## Estimands (Holm over E1–E4)", "", "| Estimand | Estimate | 95% clip CI | p (boot) | p (Holm) |",
          "|---|---|---|---|---|"]
    for k, v in R["estimands"].items():
        L.append(f"| {k} | {f3(v['est'])} | {ci(v['ci'])} | {v['p']:.4f} | {v['p_holm']:.4f} |" if not np.isnan(v['est'])
                 else f"| {k} | — | — | — | — |")
    L += ["", "## Descriptive", "", "| Quantity | Estimate | 95% clip CI |", "|---|---|---|"]
    for k, v in R["descriptive"].items():
        L.append(f"| {k} | {f3(v['est'])} | {ci(v['ci'])} |")
    L += ["", "## Per-cue calibration", "", "| Cue | prevalence | yes (a) | yes (b) | yes (c) | Brier (c) | Brier sigmoid(s) | Brier prevalence-only |",
          "|---|---|---|---|---|---|---|---|"]
    for c, v in R["cue_calibration"].items():
        L.append(f"| {c} | {v['prevalence']:.0%} | {v['yes_rate_a']:.0%} | {v['yes_rate_b']:.0%} | {v['yes_rate_c']:.0%} | "
                 f"{v['brier_c']:.3f} | {v['brier_sigmoid_s']:.3f} | {v['brier_prevalence_only']:.3f} |")
    L += ["", f"Control level distribution: {json.dumps(R['control'])}", "",
          f"## Interpretation (mechanical): **{R['interpretation']['row']}** (closure method: {R['interpretation']['closure_method_used']})"]
    open(os.path.join(st, f"{tag}.md"), "w", encoding="utf-8").write("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["folds", "fit", "jobs", "final"])
    ap.add_argument("--study", default=".")
    ap.add_argument("--split", default="train", choices=["train", "val"])
    ap.add_argument("--stage", choices=["perception", "r2", "r4"])
    ap.add_argument("--samples")
    ap.add_argument("--d3", nargs="*"); ap.add_argument("--r2", nargs="*"); ap.add_argument("--r4", nargs="*")
    a = ap.parse_args()
    dict(folds=cmd_folds, fit=cmd_fit, jobs=cmd_jobs, final=cmd_final)[a.cmd](a)
