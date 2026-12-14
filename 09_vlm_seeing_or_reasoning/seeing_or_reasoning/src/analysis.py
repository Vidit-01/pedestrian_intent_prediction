"""Frozen analysis for "Seeing or Reasoning?" (Stage F). One script, run unchanged on val and on PIE test.

  python src/analysis.py freeze     --study . --samples <pie_val dir> --r0 <scores_R0V_qwen.parquet>
        val only: writes frozen.json (best views, apparent-scale edges, G threshold, combiners for incremental AUC).
  python src/analysis.py perception --study . --split test --samples <dir> --d3 <parquet> [<parquet> ...]
        perceived cues (frozen best views, frozen rule) -> perceived_cues_<split>.csv and jobs/jobs_D5_<split>.jsonl
  python src/analysis.py final      --study . --split test --samples <dir> --c <parquet> --d3 <parquet> [...]
                                    --d5 <parquet> --r0 <parquet> [--summaries <summary.json> ...]
        every frozen estimand -> analysis_<split>.json, analysis_<split>.md, analysis_predictions_<split>.csv

Frozen inputs (never refit on test): stageB_models.pkl (G, R1-cues, R1-full, R1-GBT; fitted on train), frozen.json.
R1-text is refit on train by its frozen deterministic procedure (r1_text.py). Labels of the split are used only to
score predictions; no choice in this file depends on them. Anything not computed here is exploratory.
"""
import argparse, json, os, pickle, sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from prompts import VIEWS, perceived_control, text_prompt  # noqa: E402
from sor_stats import B, SEED, auc, auc_ci, diff_ci, fmt  # noqa: E402

TRUTH = {"walking": "walking", "looking": "looking", "crosswalk": "crosswalk_C", "signal": "signal_S",
         "intersection": "intersection"}
G_COLS = [f"G_{n}" for n in ["v0", "v1", "dv", "v_mean", "cx", "cy", "w", "h", "dcx", "dh"]]
U_FRAC = 0.30                       # U30: outcome-free geometry-uncertain subset (fraction of tracks nearest the G threshold)


def sig(x):
    return 1 / (1 + np.exp(-np.asarray(x, float)))


def logit(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def order_mean(parquets, index):
    df = pd.concat([pd.read_parquet(p) for p in parquets], ignore_index=True)
    df = df.drop_duplicates("key")
    p = df.pivot_table(index=index, columns="order", values="s")
    p["s"] = (p.YN + p.NY) / 2
    p["order_effect"] = p.YN - p.NY
    return df, p.reset_index()


def clip_boot(stat, clips, n=B):
    """Percentile CI of stat(idx) under clip-cluster resampling; stat takes an index array."""
    clips = np.asarray(clips)
    uc = np.unique(clips); mem = {c: np.flatnonzero(clips == c) for c in uc}
    rng = np.random.default_rng(SEED)
    v = [stat(np.concatenate([mem[c] for c in rng.choice(uc, len(uc))])) for _ in range(n)]
    v = np.asarray(v, float); v = v[~np.isnan(v)]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


# ------------------------------------------------------------------------------------------------ base table
def base_table(st, split, frozen=None):
    cues = pd.read_csv(os.path.join(st, f"cues_{split}.csv"), keep_default_na=False)
    cues["ctrl1"] = (cues.control == 1).astype(int)
    cues["ctrl2"] = (cues.control == 2).astype(int)
    M = pickle.load(open(os.path.join(st, "stageB_models.pkl"), "rb"))
    if split == "val":              # Stage B: G cross-fitted leave-one-clip-out over train + val
        gs = pd.read_csv(os.path.join(st, "geometry_split.csv"), keep_default_na=False)
        cues = cues.merge(gs[gs.split == "val"][["track_id", "p_G_loco"]], on="track_id").rename(columns={"p_G_loco": "G"})
    else:                           # test: G fitted on train (frozen), applied once
        cues["G"] = M["G"].predict_proba(cues[G_COLS].values)[:, 1]
    Xc = cues[["walking", "looking", "intersection", "ctrl1", "ctrl2"]].values.astype(float)
    cues["R1_cues"] = M["R1_cues"].predict_proba(Xc)[:, 1]
    cues["R1_full"] = M["R1_full"].predict_proba(np.column_stack([Xc, cues[G_COLS].values]))[:, 1]
    cues["R1_GBT_cues"] = M["R1_GBT_cues"].predict_proba(Xc)[:, 1]
    t = json.load(open(os.path.join(st, "stageB_results.json")))["H_threshold"]["t_balacc"]
    d = np.abs(logit(cues.G) - logit(t))
    cues["U30"] = (d <= np.quantile(d, U_FRAC)).astype(int)                      # outcome-free (primary hard subset)
    cues["H"] = (((cues.G - 0.5).abs() < 0.25) | ((cues.G >= t).astype(int) != cues.label)).astype(int)  # retrospective
    ll = np.where(cues.label == 1, np.log(np.clip(cues.G, 1e-9, 1)), np.log(np.clip(1 - cues.G, 1e-9, 1)))
    cues["H30"] = (ll <= np.quantile(ll, 0.30)).astype(int)                     # retrospective
    if frozen:
        e = frozen["tercile_edges_px"]
        cues["tercile"] = np.digitize(cues.box_h_last, e)
    return cues


def r1_text(st, split, samples_dir, cues):
    os.environ.setdefault("USE_TF", "0")
    from sentence_transformers import SentenceTransformer
    from r1_text import EMB, EMB_REV, texts
    from stageB import fit_lr_grouped
    m = SentenceTransformer(EMB, revision=EMB_REV, device="cpu")
    for speed in (True, False):
        tr, ttr = texts(os.path.join(st, "cues_train.csv"), os.path.join(samples_dir, "samples_train_S1.jsonl"), speed)
        sp, tsp = texts(os.path.join(st, f"cues_{split}.csv"), os.path.join(samples_dir, f"samples_{split}_S1.jsonl"), speed)
        lr, _ = fit_lr_grouped(m.encode(ttr, batch_size=64, normalize_embeddings=True), tr.label.values, tr["clip"].values)
        p = pd.Series(lr.predict_proba(m.encode(tsp, batch_size=64, normalize_embeddings=True))[:, 1], index=sp.track_id)
        cues[f"R1_text_sp{int(speed)}"] = cues.track_id.map(p)
    return cues


# ------------------------------------------------------------------------------------------------ perception
def perceived(cues, d3, best):
    _, P = order_mean(d3, ["ped", "cue", "view"])
    W = cues.set_index("track_id")
    pc = pd.DataFrame(index=W.index)
    for c, v in best.items():
        pc[f"s_{c}"] = P[(P.cue == c) & (P.view == v)].set_index("ped").s.reindex(W.index)
        pc[f"p_{c}"] = sig(pc[f"s_{c}"])
    pc["control_hat"] = [perceived_control(a, b) for a, b in zip(pc.p_signal, pc.p_crosswalk)]
    for c in ("walking", "looking", "intersection"):
        pc[f"{c}_hat"] = (pc[f"s_{c}"] > 0).astype(int)
    return P, pc


def perception_table(cues, P):
    W = cues.set_index("track_id")
    per = {}
    for (c, v), g in P.groupby(["cue", "view"]):
        s = g.set_index("ped").s.reindex(W.index).values
        y, cl = W[TRUTH[c]].values, W["clip"].values
        r = {"all": auc_ci(y, s, cl), "U30": auc_ci(y[W.U30 == 1], s[W.U30 == 1], cl[W.U30 == 1]),
             "sd": float(np.nanstd(s)), "yes_rate": float(np.nanmean(s > 0)), "prevalence": float(y.mean())}
        if "tercile" in W:
            for t in (0, 1, 2):
                m = W.tercile.values == t
                r[f"tercile{t}"] = auc_ci(y[m], s[m], cl[m])
        per[f"{c}/{v}"] = r
    return per


def calibration(cues, pc):
    """Brier score and ECE (10 equal-width bins) of the perceived probability vs the oracle cue (descriptive)."""
    W = cues.set_index("track_id")
    out = {}
    for c in TRUTH:
        y, p = W[TRUTH[c]].values.astype(float), pc[f"p_{c}"].reindex(W.index).values
        bins = np.clip((p * 10).astype(int), 0, 9)
        ece = sum(abs(p[bins == b].mean() - y[bins == b].mean()) * (bins == b).mean() for b in range(10) if (bins == b).any())
        out[c] = dict(brier=float(np.mean((p - y) ** 2)), brier_prevalence_only=float(np.mean((y.mean() - y) ** 2)),
                      ece=float(ece), mean_p=float(p.mean()), prevalence=float(y.mean()), yes_rate=float((p > 0.5).mean()),
                      reliability=[dict(bin=b, n=int((bins == b).sum()), mean_p=float(p[bins == b].mean()),
                                        frac_pos=float(y[bins == b].mean())) for b in range(10) if (bins == b).any()])
    ct = pd.crosstab(W.control.values, pc.control_hat.reindex(W.index).values, rownames=["true"], colnames=["perceived"])
    out["control"] = dict(confusion_rows_true={int(i): {int(j): int(ct.loc[i, j]) for j in ct.columns} for i in ct.index},
                          accuracy=float((W.control.values == pc.control_hat.reindex(W.index).values).mean()))
    return out


def r3(st, cues, pc):
    M = pickle.load(open(os.path.join(st, "stageB_models.pkl"), "rb"))
    W = cues.set_index("track_id")
    X = np.column_stack([pc.p_walking, pc.p_looking, pc.p_intersection, (pc.control_hat == 1).astype(float),
                         (pc.control_hat == 2).astype(float)])
    pc["R3"] = M["R1_cues"].predict_proba(X)[:, 1]
    pc["R3_full"] = M["R1_full"].predict_proba(np.column_stack([X, W.loc[pc.index, G_COLS].values]))[:, 1]
    return pc


def swap_ablation(st, cues, pc):
    """Diagnostic: R1 on perceived cues with one cue swapped to its oracle value, and the reverse."""
    m = pickle.load(open(os.path.join(st, "stageB_models.pkl"), "rb"))["R1_cues"]
    W = cues.set_index("track_id").loc[pc.index]
    P_ = dict(w=pc.p_walking.values, l=pc.p_looking.values, i=pc.p_intersection.values, c=pc.control_hat.values)
    O_ = dict(w=W.walking.values.astype(float), l=W.looking.values.astype(float), i=W.intersection.values.astype(float),
              c=W.control.values.astype(int))
    y, cl = W.label.values, W["clip"].values

    def run(d):
        X = np.column_stack([d["w"], d["l"], d["i"], (d["c"] == 1).astype(float), (d["c"] == 2).astype(float)])
        return auc_ci(y, m.predict_proba(X)[:, 1], cl)
    names = dict(w="walking", l="looking", i="intersection", c="control")
    out = {"all_perceived": run(P_), "all_oracle": run(O_)}
    for k, n in names.items():
        out[f"perceived_but_oracle_{n}"] = run({**P_, k: O_[k]})
        out[f"oracle_but_perceived_{n}"] = run({**O_, k: P_[k]})
    return out


# ------------------------------------------------------------------------------------------------ commands
def cmd_freeze(a):
    st = a.study
    assert a.split == "val", "freeze runs on val only"
    R = json.load(open(os.path.join(st, "stageD_perception_results.json")))
    cues = base_table(st, "val")
    _, R0 = order_mean([a.r0], ["ped", "variant"])
    for v in ("C1", "C2"):
        cues[v] = cues.track_id.map(R0[R0.variant == v].set_index("ped").s)
    C = pd.read_csv(os.path.join(st, "stageD_val_predictions_qwen.csv"), keep_default_na=False)
    cues = cues.merge(C[["track_id", "R2_sp1", "R2_sp0", "R4_sp1", "R4_sp0"]], on="track_id")
    from sklearn.linear_model import LogisticRegression
    comb = {}
    for k in ("R2_sp1", "R4_sp1", "C1"):          # combiner for incremental AUC of a VLM score over G, fit on val
        X = np.column_stack([logit(cues.G), cues[k]])
        lr = LogisticRegression(C=1e6, max_iter=5000).fit(X, cues.label)
        comb[k] = dict(coef=[float(x) for x in lr.coef_.ravel()], intercept=float(lr.intercept_[0]))
    edges = [float(e) for e in cues.box_h_last.quantile([1 / 3, 2 / 3]).values]
    fr = dict(best_view=R["best_view"], tercile_edges_px=edges,
              t_balacc=json.load(open(os.path.join(st, "stageB_results.json")))["H_threshold"]["t_balacc"],
              U_frac=U_FRAC, combiners=comb, perceived_control_rule="2 if p_signal > 0.5 else (1 if p_crosswalk > 0.5 else 0)",
              note="Frozen on val (Stage F). Never refit on test.")
    json.dump(fr, open(os.path.join(st, "frozen.json"), "w"), indent=1)
    print(json.dumps(fr, indent=1))


def cmd_perception(a):
    st = a.study
    fr = json.load(open(os.path.join(st, "frozen.json")))
    cues = base_table(st, a.split, fr)
    _, pc = perceived(cues, a.d3, fr["best_view"])
    rows = {json.loads(l)["ped"]: json.loads(l) for l in open(os.path.join(a.samples, f"samples_{a.split}_S1.jsonl"))}
    jobs = []
    for pid, r in pc.iterrows():
        cc = dict(walking=int(r.walking_hat), looking=int(r.looking_hat), intersection=int(r.intersection_hat),
                  control=int(r.control_hat))
        for speed in (True, False):
            for order in ("YN", "NY"):
                jobs.append(dict(key=f"{pid}|R4|perceived|sp{int(speed)}|{order}", ped=pid, cond="R4", variant="perceived",
                                 speed=speed, order=order, kind="text", view=None, cues=cc,
                                 text=text_prompt(cc, speed, order, rows[pid]["v0"], rows[pid]["v1"])))
    out = os.path.join(st, "jobs", f"jobs_D5_{a.split}.jsonl")
    with open(out, "w", encoding="utf-8") as f:
        for j in jobs:
            f.write(json.dumps(j) + "\n")
    print(len(jobs), "R4 jobs ->", out)


def estimands(d):
    """All frozen AUCs and paired differences on one slice (d = rows of the base table)."""
    y, c = d.label.values, d["clip"].values
    A = {k: auc_ci(y, d[k], c) for k in ("G", "C1", "C2", "R1_cues", "R1_full", "R1_GBT_cues", "R1_text_sp0",
                                         "R1_text_sp1", "R2_sp1", "R2_sp0", "R3", "R3_full", "R4_sp1", "R4_sp0",
                                         "inc_R2_sp1", "inc_R4_sp1", "inc_C1")}
    D = {"P1_R2_minus_R4_sp1": diff_ci(y, d.R2_sp1, d.R4_sp1, c),               # PRIMARY (all tracks)
         "S1_R1_minus_R3": diff_ci(y, d.R1_cues, d.R3, c),                       # supporting
         "R2_minus_R4_sp0": diff_ci(y, d.R2_sp0, d.R4_sp0, c),
         "oracle_to_VLM_gap_R1_minus_R2_sp0": diff_ci(y, d.R1_cues, d.R2_sp0, c),
         "cue_mediated_gain_R4_minus_R0": diff_ci(y, d.R4_sp1, d.C1, c),
         "R2_minus_R0": diff_ci(y, d.R2_sp1, d.C1, c),
         "inc_oracle_cues_R1full_minus_G": diff_ci(y, d.R1_full, d.G, c),
         "inc_perceived_cues_R3full_minus_G": diff_ci(y, d.R3_full, d.G, c),
         "inc_VLM_R2_over_G": diff_ci(y, d.inc_R2_sp1, d.G, c),
         "inc_VLM_R4_over_G": diff_ci(y, d.inc_R4_sp1, d.G, c),
         "inc_VLM_R0_over_G": diff_ci(y, d.inc_C1, d.G, c),
         "R3_minus_R0": diff_ci(y, d.R3, d.C1, c)}
    return A, D


def interaction(base, a_, b_):
    """(AUC(a) − AUC(b)) on U30 minus the same on the complement; clip-cluster CI."""
    y, A_, B_, u, cl = (base[k].values for k in ("label", a_, b_, "U30", "clip"))

    def stat(i):
        m1, m0 = u[i] == 1, u[i] == 0
        return (auc(y[i][m1], A_[i][m1]) - auc(y[i][m1], B_[i][m1])) - (auc(y[i][m0], A_[i][m0]) - auc(y[i][m0], B_[i][m0]))
    return dict(diff=float(stat(np.arange(len(y)))), ci_clip=clip_boot(stat, cl))


def loco(base, a_, b_):
    """Leave-one-clip-out range of AUC(a) − AUC(b) (per-clip influence)."""
    vals = {}
    for c in sorted(base["clip"].unique()):
        d = base[base["clip"] != c]
        vals[c] = float(auc(d.label, d[a_]) - auc(d.label, d[b_]))
    return dict(min=min(vals.values()), max=max(vals.values()), by_left_out_clip=vals)


def cue_flip(st, base, Cs):
    """Stage C4 on this split: Δs = s(cue stated present) − s(cue stated absent), same track; control level contrasts.
    Compared with the train data direction (GBT partial dependence, D18)."""
    clip_of = base.set_index("track_id")["clip"].to_dict()
    W = base.set_index("track_id")
    gbt = json.load(open(os.path.join(st, "stageB_results.json")))["gbt_cue_effects_train_pd"]
    out = {}
    for sp in (True, False):
        S = Cs[Cs.speed == sp].set_index(["ped", "variant"])["s"]
        res = {}
        for cue in ("walking", "looking", "intersection"):
            d, dc = [], []
            for pid, c in W.iterrows():
                so, sf = S.get((pid, "oracle")), S.get((pid, f"flip_{cue}"))
                if so is not None and sf is not None:
                    d.append((so - sf) if c[cue] == 1 else (sf - so)); dc.append(clip_of[pid])
            d = np.asarray(d)
            res[cue] = dict(delta=float(d.mean()), ci_clip=clip_boot(lambda i: d[i].mean(), dc), data_dir=gbt[cue])
        lv = {}
        for pid, c in W.iterrows():
            row = {int(c.control): S.get((pid, "oracle"))}
            for l in (0, 1, 2):
                if l != int(c.control):
                    row[l] = S.get((pid, f"control_to_{l}"))
            lv[pid] = row
        L = pd.DataFrame(lv).T.astype(float)
        for a_, b_ in ((1, 0), (2, 0), (2, 1)):
            d = (L[a_] - L[b_]).values
            res[f"control_{a_}_minus_{b_}"] = dict(delta=float(d.mean()), ci_clip=clip_boot(lambda i: d[i].mean(), [clip_of[p] for p in L.index]),
                                                   data_dir=gbt[f"control={a_}"] - gbt[f"control={b_}"])
        for k, v in res.items():
            v["sign_agrees"] = bool(np.sign(v["delta"]) == np.sign(v["data_dir"]))
        out[f"sp{int(sp)}"] = res
    return out


def reproducibility(base, pc, checks, p1):
    """D24 policy: worst-case change of P1 when every R2/R4 track score moves by up to ±δ (δ = largest max |Δs| of
    the runs); and the number of perceived binary decisions within δ of the threshold (could flip R4's input)."""
    dets = [c.get("determinism_max_abs_ds") for c in checks if c.get("determinism_max_abs_ds") is not None]
    if not dets:
        return dict(note="no run summaries given")
    delta = float(max(dets))
    y = base.label.values
    rng = np.random.default_rng(SEED)
    p0 = p1["diff"]
    ch = [abs(auc(y, base.R2_sp1.values + rng.uniform(-delta, delta, len(y)))
              - auc(y, base.R4_sp1.values + rng.uniform(-delta, delta, len(y))) - p0) for _ in range(200)]
    lo = p1.get("ci_clip", [np.nan])[0]
    near = {c: int((pc[f"s_{c}"].abs() < delta).sum()) for c in TRUTH}
    return dict(delta=delta, P1_worst_change=float(max(ch)), P1_ci_lower=lo,
                fragile=bool(max(ch) > lo) if lo == lo else None, perceived_scores_within_delta_of_0=near)


def outcome_row(T):
    """Frozen classification into outcome_proof_paper_plan.md §3 (Qwen only; row E needs a second model)."""
    al = T["all"]
    lo = lambda k: al["diff"][k].get("ci_clip", [np.nan, np.nan])[0]
    perc, pred = lo("P1_R2_minus_R4_sp1") > 0, lo("oracle_to_VLM_gap_R1_minus_R2_sp0") > 0
    rows = []
    if perc and not pred: rows.append("A")
    if pred and not perc: rows.append("B")
    if perc and pred: rows.append("C")
    if not perc and not pred and lo("cue_mediated_gain_R4_minus_R0") > 0: rows.append("D")
    if al["auc"]["R1_cues"]["auc"] < 0.60: rows.append("F")
    if all(al["auc"][k]["ci_clip"][0] <= 0.5 for k in ("C1", "R2_sp1", "R4_sp1")): rows.append("G")
    return dict(rows=rows or ["none"], perception_loss=bool(perc), prediction_loss=bool(pred),
                rules="perception loss: P1 clip-CI lower > 0; prediction loss: R1-cues − R2 (speed off) clip-CI lower > 0; "
                      "A = perception only; B = prediction only; C = both; D = neither and R4 − R0 lower > 0; "
                      "F = AUC(R1-cues) < 0.60; G = C1, R2, R4 all with clip-CI lower ≤ 0.5; E needs a second VLM")


def cmd_final(a):
    st, sp = a.study, a.split
    fr = json.load(open(os.path.join(st, "frozen.json")))
    base = base_table(st, sp, fr)
    base = r1_text(st, sp, a.samples, base)
    P, pc = perceived(base, a.d3, fr["best_view"])
    pc = r3(st, base, pc)
    base = base.merge(pc[["R3", "R3_full"]], left_on="track_id", right_index=True)
    _, Cs = order_mean(a.c, ["ped", "variant", "speed"])
    for s_ in (1, 0):
        base[f"R2_sp{s_}"] = base.track_id.map(Cs[(Cs.variant == "oracle") & (Cs.speed == bool(s_))].set_index("ped").s)
    _, D5 = order_mean(a.d5, ["ped", "speed"])
    for s_ in (1, 0):
        base[f"R4_sp{s_}"] = base.track_id.map(D5[D5.speed == bool(s_)].set_index("ped").s)
    _, R0 = order_mean(a.r0, ["ped", "variant"])
    for v in ("C1", "C2"):
        base[v] = base.track_id.map(R0[R0.variant == v].set_index("ped").s)
    for k, cm in fr["combiners"].items():
        base[f"inc_{k}"] = cm["intercept"] + cm["coef"][0] * logit(base.G) + cm["coef"][1] * base[k]
    missing = {k: int(base[k].isna().sum()) for k in ("R2_sp1", "R4_sp1", "C1", "R3")}
    assert not any(missing.values()), f"missing predictions {missing}"
    slices = {"all": np.ones(len(base), bool), "U30": base.U30.values == 1, "U70": base.U30.values == 0,
              "H_retro": base.H.values == 1, "E_retro": base.H.values == 0, "H30_retro": base.H30.values == 1}
    T = {}
    for sl, m in slices.items():
        A_, D_ = estimands(base[m])
        T[sl] = dict(auc=A_, diff=D_)
    R = dict(split=sp, n=len(base), pos=int(base.label.sum()), clips=int(base["clip"].nunique()), frozen=fr, slices=T)
    R["perception"] = perception_table(base, P)
    R["perception_best_view"] = {c: R["perception"][f"{c}/{v}"] for c, v in fr["best_view"].items()}
    R["calibration"] = calibration(base, pc)
    R["swap_ablation_diagnostic"] = swap_ablation(st, base, pc)
    R["interaction_U30_vs_U70"] = {"P1_R2_minus_R4_sp1": interaction(base, "R2_sp1", "R4_sp1"),
                                   "oracle_to_VLM_gap_R1_minus_R2_sp0": interaction(base, "R1_cues", "R2_sp0"),
                                   "S1_R1_minus_R3": interaction(base, "R1_cues", "R3")}
    R["per_clip_loco"] = {"P1_R2_minus_R4_sp1": loco(base, "R2_sp1", "R4_sp1"), "S1_R1_minus_R3": loco(base, "R1_cues", "R3")}
    R["P1_by_apparent_scale"] = {f"tercile{t}": diff_ci(base.label[base.tercile == t], base.R2_sp1[base.tercile == t],
                                                         base.R4_sp1[base.tercile == t], base["clip"][base.tercile == t])
                                 for t in (0, 1, 2)}
    R["outcome"] = outcome_row(T)
    R["run_checks"] = [json.load(open(s)) for s in (a.summaries or [])]
    R["cue_flip"] = cue_flip(st, base, Cs)
    R["reproducibility"] = reproducibility(base, pc, R["run_checks"], T["all"]["diff"]["P1_R2_minus_R4_sp1"])
    base.merge(pc.drop(columns=["R3", "R3_full"]), left_on="track_id", right_index=True).to_csv(
        os.path.join(st, f"analysis_predictions_{sp}.csv"), index=False)
    json.dump(R, open(os.path.join(st, f"analysis_{sp}.json"), "w"), indent=1, default=float)
    write_md(st, R)
    print("wrote", os.path.join(st, f"analysis_{sp}.md"))


def write_md(st, R):
    T, sp = R["slices"], R["split"]
    L = [f"# Frozen analysis, PIE {sp} (Qwen2.5-VL-3B)", "",
         f"{R['n']} tracks, {R['pos']} crossing, {R['clips']} clips. AUC with clip-cluster 95% CI (2,000 resamples). "
         "U30 = outcome-free geometry-uncertain subset (primary hard subset); H/E/H30 = retrospective, error-conditioned.", "",
         "## Primary and supporting estimands", "", "| Estimand | all | U30 | U70 |", "|---|---|---|---|"]
    for k, n in (("P1_R2_minus_R4_sp1", "**P1 (primary)**: R2 − R4, speed on"), ("S1_R1_minus_R3", "**S1 (supporting)**: R1-cues − R3"),
                 ("R2_minus_R4_sp0", "R2 − R4, speed off"), ("oracle_to_VLM_gap_R1_minus_R2_sp0", "Oracle-to-VLM gap: R1-cues − R2 (speed off)"),
                 ("cue_mediated_gain_R4_minus_R0", "Cue-mediated gain: R4 − R0"), ("R2_minus_R0", "R2 − R0"),
                 ("inc_oracle_cues_R1full_minus_G", "Incremental AUC over G: oracle cues (R1-full − G)"),
                 ("inc_perceived_cues_R3full_minus_G", "… perceived cues (R3-full − G)"),
                 ("inc_VLM_R2_over_G", "… VLM score R2 (G + R2 combiner − G)"), ("inc_VLM_R4_over_G", "… VLM score R4"),
                 ("inc_VLM_R0_over_G", "… VLM score R0"), ("R3_minus_R0", "R3 − R0")):
        L.append(f"| {n} | " + " | ".join(fmt(T[s]["diff"][k], "diff") for s in ("all", "U30", "U70")) + " |")
    L += ["", "## AUC by condition", "", "| Condition | all | U30 | U70 | H (retro) | E (retro) |", "|---|---|---|---|---|---|"]
    for k, n in (("C1", "R0 end-to-end (C1, video + speed)"), ("C2", "C2 (video, no speed)"), ("R1_cues", "R1 supervised oracle-cue reference"),
                 ("R1_full", "R1-full (cues + geometry)"), ("R1_GBT_cues", "R1-GBT cues"), ("R1_text_sp0", "R1-text speed off"),
                 ("R1_text_sp1", "R1-text speed on"), ("R2_sp1", "R2 oracle-cue VLM, speed on"), ("R2_sp0", "R2 speed off"),
                 ("R3", "R3 perceived-cue supervised"), ("R3_full", "R3-full"), ("R4_sp1", "R4 cue-mediated VLM, speed on"),
                 ("R4_sp0", "R4 speed off"), ("G", "G geometry")):
        L.append(f"| {n} | " + " | ".join(fmt(T[s]["auc"][k]) for s in ("all", "U30", "U70", "H_retro", "E_retro")) + " |")
    L += ["", "## Per-cue perception AUC (frozen best view)", "", "| Cue | view | all | U30 | small | mid | large | yes-rate | prevalence |",
          "|---|---|---|---|---|---|---|---|---|"]
    for c, v in R["frozen"]["best_view"].items():
        r = R["perception"][f"{c}/{v}"]
        L.append(f"| {c} | {v} | {fmt(r['all'])} | {fmt(r['U30'])} | {fmt(r['tercile0'])} | {fmt(r['tercile1'])} | "
                 f"{fmt(r['tercile2'])} | {r['yes_rate']:.0%} | {r['prevalence']:.0%} |")
    L += ["", "## Explanatory (prespecified, descriptive)", "", "| Cue | Brier | Brier (prevalence only) | ECE | yes-rate | prevalence |",
          "|---|---|---|---|---|---|"]
    for c in TRUTH:
        k = R["calibration"][c]
        L.append(f"| {c} | {k['brier']:.3f} | {k['brier_prevalence_only']:.3f} | {k['ece']:.3f} | {k['yes_rate']:.0%} | {k['prevalence']:.0%} |")
    cc = R["calibration"]["control"]
    L += ["", f"Perceived control: accuracy {cc['accuracy']:.2f}; confusion (rows true, columns perceived) {cc['confusion_rows_true']}.", ""]
    for k, v in R["interaction_U30_vs_U70"].items():
        L.append(f"- Interaction (U30 − U70) for {k}: {v['diff']:+.3f} [{v['ci_clip'][0]:+.2f}, {v['ci_clip'][1]:+.2f}]")
    for k, v in R["per_clip_loco"].items():
        L.append(f"- Leave-one-clip-out range of {k}: {v['min']:+.3f} to {v['max']:+.3f}")
    L.append("- P1 by apparent-scale tercile: " + "; ".join(f"{t}: {fmt(v, 'diff')}" for t, v in R["P1_by_apparent_scale"].items()))
    L += ["", "**Cue-flip (Δs, speed on / off) vs train data direction (GBT PD):**", "",
          "| Cue | Δs speed on | Δs speed off | data | sign agrees (on / off) |", "|---|---|---|---|---|"]
    for k in R["cue_flip"]["sp1"]:
        a1, a0 = R["cue_flip"]["sp1"][k], R["cue_flip"]["sp0"][k]
        L.append(f"| {k} | {a1['delta']:+.3f} [{a1['ci_clip'][0]:+.2f}, {a1['ci_clip'][1]:+.2f}] | "
                 f"{a0['delta']:+.3f} [{a0['ci_clip'][0]:+.2f}, {a0['ci_clip'][1]:+.2f}] | {a1['data_dir']:+.3f} | "
                 f"{'yes' if a1['sign_agrees'] else 'NO'} / {'yes' if a0['sign_agrees'] else 'NO'} |")
    rp = R["reproducibility"]
    if "delta" in rp:
        L += ["", f"**Reproducibility (D24 policy):** δ = {rp['delta']:.2e}; worst-case P1 change {rp['P1_worst_change']:.4f} "
              f"vs P1 CI lower bound {rp['P1_ci_lower']:+.3f} → {'FRAGILE' if rp['fragile'] else 'robust'}; perceived scores within δ "
              f"of 0: {rp['perceived_scores_within_delta_of_0']}."]
    L += ["", "**Swap ablation (diagnostic):** " + "; ".join(f"{k} {v['auc']:.3f}" for k, v in R["swap_ablation_diagnostic"].items()), "",
          f"## Outcome (frozen rules)", "", f"Row(s): **{', '.join(R['outcome']['rows'])}**. {R['outcome']['rules']}.", ""]
    open(os.path.join(st, f"analysis_{sp}.md"), "w", encoding="utf-8").write("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["freeze", "perception", "final"])
    ap.add_argument("--study", required=True)
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--samples", required=True)
    ap.add_argument("--c", nargs="*"); ap.add_argument("--d3", nargs="*"); ap.add_argument("--d5", nargs="*")
    ap.add_argument("--r0"); ap.add_argument("--summaries", nargs="*")
    a = ap.parse_args()
    if a.r0 and a.cmd == "final":
        a.r0 = [a.r0]
    {"freeze": cmd_freeze, "perception": cmd_perception, "final": cmd_final}[a.cmd](a)
