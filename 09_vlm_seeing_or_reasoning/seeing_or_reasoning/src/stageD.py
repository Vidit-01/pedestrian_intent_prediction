"""Stage D analysis (val).
  perception : python stageD.py perception --study <dir> --scores <scores_D3_qwen.parquet> --summary <summary.json>
               -> per-cue AUC vs oracle (view x all/H/E x box-height tercile), D2 checks on the 80-track subset,
                  best view per cue (highest all-track AUC on val; frozen), R3, and jobs/jobs_D5.jsonl (R4 text jobs)
  final      : python stageD.py final --study <dir> --r4_scores <scores_D5_qwen.parquet> --r4_summary <summary.json>
               -> R0–R4 table (all / H / E) -> stageD_report.md
"""
import argparse, json, os, pickle, sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from prompts import VIEWS, perceived_control, text_prompt  # noqa: E402
from sor_stats import auc, auc_ci, diff_ci, fmt  # noqa: E402

TRUTH = {"walking": "walking", "looking": "looking", "crosswalk": "crosswalk_C", "signal": "signal_S",
         "intersection": "intersection"}
CUE_COLS = ["walking", "looking", "intersection", "ctrl1", "ctrl2"]


def sig(x):
    return 1 / (1 + np.exp(-np.asarray(x, float)))


def perceived_table(scores):
    df = pd.read_parquet(scores)
    p = df.pivot_table(index=["ped", "cue", "view"], columns="order", values="s")
    p["s"] = (p.YN + p.NY) / 2
    p["order_effect"] = p.YN - p.NY
    return df, p.reset_index()


def perception(a):
    st = a.study
    df, P = perceived_table(a.scores)
    summ = json.load(open(a.summary))
    cues = pd.read_csv(os.path.join(st, "cues_val.csv"), keep_default_na=False)
    gs = pd.read_csv(os.path.join(st, "geometry_split.csv"), keep_default_na=False)
    cues = cues.merge(gs[gs.split == "val"][["track_id", "H"]], on="track_id")
    edges = cues.box_h_last.quantile([1 / 3, 2 / 3]).values
    cues["tercile"] = np.digitize(cues.box_h_last, edges)               # 0 small, 1 mid, 2 large
    flagged = set(pd.read_csv(os.path.join(st, "flagged_tracks.csv")).track_id)
    d2 = set(json.load(open(os.path.join(st, "jobs", "d2_subset.json"))))
    R = dict(n_passes=len(df), expected=summ.get("expected"), n_nan=summ.get("n_nan"), n_retry=summ.get("n_retry"),
             determinism_max_abs_ds=summ.get("determinism_max_abs_ds"), secs_mean=summ.get("secs_mean"),
             mass_median=summ.get("mass_median"), top_tokens=summ.get("top_tokens"),
             tercile_edges_px=[float(e) for e in edges])
    # ---- D2 checks on the 80-track subset (walking, looking x full, person)
    sub = P[P.ped.isin(d2) & P.cue.isin(["walking", "looking"])]
    R["D2"] = {f"{c}/{v}": dict(sd=float(g.s.std()), yes_rate=float((g.s > 0).mean()), n=len(g),
                                auc=auc(cues.set_index("track_id").loc[g.ped, TRUTH[c]].values, g.s.values),
                                sd_ok=bool(g.s.std() > 0.3))
               for (c, v), g in sub.groupby(["cue", "view"])}
    R["D2"]["nan_passes_subset"] = int(df[df.ped.isin(d2) & df.cue.isin(["walking", "looking"])].nan.sum())
    # ---- D3 per-cue perception AUC
    W = cues.set_index("track_id")
    per = {}
    for (c, v), g in P.groupby(["cue", "view"]):
        g = g.set_index("ped").reindex(W.index)
        y, s, cl = W[TRUTH[c]].values, g.s.values, W["clip"].values
        r = dict(all=auc_ci(y, s, cl), H=auc_ci(y[W.H == 1], s[W.H == 1], cl[W.H == 1]),
                 E=auc_ci(y[W.H == 0], s[W.H == 0], cl[W.H == 0]),
                 excl_flagged=auc_ci(y[~W.index.isin(flagged)], s[~W.index.isin(flagged)], cl[~W.index.isin(flagged)]),
                 sd=float(np.nanstd(s)), yes_rate=float(np.nanmean(s > 0)), prevalence=float(y.mean()),
                 order_effect_mean_abs=float(g.order_effect.abs().mean()))
        for t in (0, 1, 2):
            m = W.tercile.values == t
            r[f"tercile{t}"] = auc_ci(y[m], s[m], cl[m])
        per[f"{c}/{v}"] = r
    R["perception"] = per
    # crop − full differences (paired)
    diffs = {}
    for c, views in VIEWS.items():
        alt = views[1]
        a_ = P[(P.cue == c) & (P.view == alt)].set_index("ped").s.reindex(W.index)
        f_ = P[(P.cue == c) & (P.view == "full")].set_index("ped").s.reindex(W.index)
        y, cl = W[TRUTH[c]].values, W["clip"].values
        diffs[c] = {"all": diff_ci(y, a_, f_, cl)}
        for t in (0, 1, 2):
            m = W.tercile.values == t
            diffs[c][f"tercile{t}"] = diff_ci(y[m], a_[m], f_[m], cl[m])
        diffs[c]["H"] = diff_ci(y[W.H == 1], a_[W.H == 1], f_[W.H == 1], cl[W.H == 1])
    R["crop_minus_full"] = diffs
    # ---- best view per cue (all-track AUC on val), frozen
    best = {c: max(views, key=lambda v: per[f"{c}/{v}"]["all"]["auc"]) for c, views in VIEWS.items()}
    R["best_view"] = best
    # ---- perceived cue table (best view): s, p = sigmoid(s), binary (s > 0), control level by the fixed rule
    pc = pd.DataFrame(index=W.index)
    for c, v in best.items():
        pc[f"s_{c}"] = P[(P.cue == c) & (P.view == v)].set_index("ped").s.reindex(W.index)
        pc[f"p_{c}"] = sig(pc[f"s_{c}"])
    pc["control_hat"] = [perceived_control(ps, pcw) for ps, pcw in zip(pc.p_signal, pc.p_crosswalk)]
    for c in ("walking", "looking", "intersection"):
        pc[f"{c}_hat"] = (pc[f"s_{c}"] > 0).astype(int)
    pc["control_true"] = W.control
    R["perceived_control_confusion"] = pd.crosstab(pc.control_true, pc.control_hat).to_dict()
    R["perceived_binary_agreement"] = {c: float((pc[f"{c}_hat"] == W[c]).mean()) for c in ("walking", "looking", "intersection")}
    # ---- R3: Stage-B R1-cues LR applied to perceived probabilities (control indicators from the rule)
    models = pickle.load(open(os.path.join(st, "stageB_models.pkl"), "rb"))
    X = np.column_stack([pc.p_walking, pc.p_looking, pc.p_intersection, (pc.control_hat == 1).astype(float),
                         (pc.control_hat == 2).astype(float)])
    pc["R3"] = models["R1_cues"].predict_proba(X)[:, 1]
    Xf = np.column_stack([X, W[[f"G_{n}" for n in ["v0", "v1", "dv", "v_mean", "cx", "cy", "w", "h", "dcx", "dh"]]].values])
    pc["R3_full"] = models["R1_full"].predict_proba(Xf)[:, 1]
    pc.reset_index().rename(columns={"index": "track_id"}).to_csv(os.path.join(st, "perceived_cues_val.csv"), index=False)
    json.dump(R, open(os.path.join(st, "stageD_perception_results.json"), "w"), indent=1, default=float)
    # ---- R4 jobs (D5): R2 template filled with perceived cues
    rows = {json.loads(l)["ped"]: json.loads(l) for l in open(a.samples)}
    jobs = []
    for pid, r in pc.iterrows():
        cc = dict(walking=int(r.walking_hat), looking=int(r.looking_hat), intersection=int(r.intersection_hat),
                  control=int(r.control_hat))
        for speed in (True, False):
            for order in ("YN", "NY"):
                jobs.append(dict(key=f"{pid}|R4|perceived|sp{int(speed)}|{order}", ped=pid, cond="R4", variant="perceived",
                                 speed=speed, order=order, kind="text", view=None, cues=cc,
                                 text=text_prompt(cc, speed, order, rows[pid]["v0"], rows[pid]["v1"])))
    with open(os.path.join(st, "jobs", "jobs_D5.jsonl"), "w", encoding="utf-8") as f:
        for j in jobs:
            f.write(json.dumps(j) + "\n")
    print("best views", best, "| R4 jobs", len(jobs))
    print(json.dumps({k: (round(v["all"]["auc"], 3), round(v["sd"], 3)) for k, v in per.items()}))


def final(a):
    st = a.study
    R = json.load(open(os.path.join(st, "stageD_perception_results.json")))
    C = pd.read_csv(os.path.join(st, f"stageC_val_predictions_{a.tag}.csv"), keep_default_na=False)
    pc = pd.read_csv(os.path.join(st, "perceived_cues_val.csv"), keep_default_na=False)
    base = C.merge(pc[["track_id", "R3", "R3_full"]], on="track_id")
    has_r4 = bool(a.r4_scores)
    if has_r4:
        df = pd.read_parquet(a.r4_scores)
        p = df.pivot_table(index=["ped", "speed"], columns="order", values="s")
        p["s"] = (p.YN + p.NY) / 2
        p = p.reset_index()
        for sp in (1, 0):
            base[f"R4_sp{sp}"] = base.track_id.map(p[p.speed == bool(sp)].set_index("ped").s)
        R["R4_desc"] = {f"sp{sp}": dict(sd=float(base[f"R4_sp{sp}"].std()), yes_rate=float((base[f"R4_sp{sp}"] > 0).mean()))
                        for sp in (1, 0)}
        R["R4_summary"] = json.load(open(a.r4_summary))
    R["has_R4"] = has_r4
    flagged = set(pd.read_csv(os.path.join(st, "flagged_tracks.csv")).track_id)
    slices = {"all": np.ones(len(base), bool), "H": base.H.values == 1, "E": base.H.values == 0,
              "H30": base.H30.values == 1, "all_excl_flagged": ~base.track_id.isin(flagged).values}
    T = {}
    for sl, m in slices.items():
        d = base[m]; y, c = d.label, d["clip"]
        T[sl] = {k: auc_ci(y, d[k], c) for k in ("C1", "R1_cues", "R1_full", "R1_GBT_cues", "R1_text_sp0", "R1_text_sp1",
                                                 "R2_sp1", "R2_sp0", "R3", "R3_full", "G") + (("R4_sp1", "R4_sp0") if has_r4 else ())}
        if has_r4:
            T[sl]["perception_cost_language_sp1"] = diff_ci(y, d.R2_sp1, d.R4_sp1, c)      # R2 − R4
            T[sl]["perception_cost_language_sp0"] = diff_ci(y, d.R2_sp0, d.R4_sp0, c)
            T[sl]["cue_mediated_gain"] = diff_ci(y, d.R4_sp1, d.C1, c)                      # R4 − R0
        T[sl]["oracle_to_VLM_gap"] = diff_ci(y, d.R1_cues, d.R2_sp0, c)                 # R1 − R2
        T[sl]["perception_cost_fixed_predictor"] = diff_ci(y, d.R1_cues, d.R3, c)       # R1 − R3
        T[sl]["R3_minus_R0"] = diff_ci(y, d.R3, d.C1, c)
    R["R_table"] = T
    base.to_csv(os.path.join(st, f"stageD_val_predictions_{a.tag}.csv"), index=False)
    json.dump(R, open(os.path.join(st, f"stageD_results_{a.tag}.json"), "w"), indent=1, default=float)
    write_report(st, R, a.tag)


def write_report(st, R, tag):
    P, T = R["perception"], R["R_table"]
    L = ["# Stage D report: perception and R0–R4 (Qwen2.5-VL-3B, PIE val)", "",
         "*Code: `src/crops_main.py` (D1 crops, D20), `src/prompts.py`, `src/sor_score.py` (D14), `src/stageD.py`. "
         f"Numbers: `stageD_perception_results.json`, `stageD_results_{tag}.json`; per-track: `perceived_cues_val.csv`, "
         f"`stageD_val_predictions_{tag}.csv`. AUC with clip-cluster 95% CI (2,000 resamples).*", "",
         "## Pipeline checks", "",
         f"- Perception passes {R['n_passes']} / {R['expected']}; NaN {R['n_nan']} (fp32-vision retries {R['n_retry']}); "
         f"{R['secs_mean']:.2f} s/pass; Yes/No mass median {R['mass_median']:.3f}; determinism max |Δs| "
         f"{R['determinism_max_abs_ds']:.2e} ({'PASS' if R['determinism_max_abs_ds'] < 1e-3 else 'FAIL'} < 1e-3).",
         "- **D2 (80-track stratified subset, D19):** " + "; ".join(
             f"{k}: SD {v['sd']:.3f} ({'ok' if v['sd_ok'] else 'SD < 0.3, logged'}), AUC {v['auc']:.3f}"
             for k, v in R["D2"].items() if isinstance(v, dict)) + f"; NaN passes in subset: {R['D2']['nan_passes_subset']}.",
         "", "## RQ1: per-cue perception AUC against the PIE annotation", "",
         f"Box-height terciles (last frame, val): < {R['tercile_edges_px'][0]:.0f} px, "
         f"{R['tercile_edges_px'][0]:.0f}–{R['tercile_edges_px'][1]:.0f} px, > {R['tercile_edges_px'][1]:.0f} px "
         "(\"apparent scale\").", "",
         "| Cue / view | prevalence | all | H | E | small | mid | large | SD(s) | yes-rate |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for k, v in P.items():
        L.append(f"| {k} | {v['prevalence']:.2f} | {fmt(v['all'])} | {fmt(v['H'])} | {fmt(v['E'])} | "
                 f"{fmt(v['tercile0'])} | {fmt(v['tercile1'])} | {fmt(v['tercile2'])} | {v['sd']:.3f} | {v['yes_rate']:.1%} |")
    L += ["", "**Crop − full (paired AUC difference):**", "", "| Cue | crop view | all | H | small | mid | large |",
          "|---|---|---|---|---|---|---|"]
    for c, d in R["crop_minus_full"].items():
        L.append(f"| {c} | {VIEWS[c][1]} | {fmt(d['all'], 'diff')} | {fmt(d['H'], 'diff')} | {fmt(d['tercile0'], 'diff')} | "
                 f"{fmt(d['tercile1'], 'diff')} | {fmt(d['tercile2'], 'diff')} |")
    L += ["", f"**Best view per cue (frozen on val):** {R['best_view']}. Perceived binary agreement with the oracle "
          f"(s > 0): {', '.join(f'{k} {v:.2f}' for k, v in R['perceived_binary_agreement'].items())}. Perceived control "
          f"level vs oracle (columns = perceived): {R['perceived_control_confusion']}.", "",
          "## R0–R4 on val", "", "| ID | Condition | all | H | E | H30 | all excl. flagged |", "|---|---|---|---|---|---|---|"]
    rows = [("R0", "End-to-end (pilot C1)", "C1"), ("R1", "Supervised oracle-cue reference (cues only)", "R1_cues"),
            ("R1", "… + geometry (R1-full)", "R1_full"), ("R1-GBT", "GBT, cues only", "R1_GBT_cues"),
            ("R1-text", "LR on MiniLM embedding of R2 text, speed off / on", "R1_text_sp0"), ("", "", "R1_text_sp1"),
            ("R2", "Oracle-cue VLM prediction, speed on", "R2_sp1"), ("R2", "… speed off", "R2_sp0"),
            ("R3", "Perceived-cue supervised prediction (R1 LR on σ(s))", "R3"), ("R3", "… R1-full on perceived cues + geometry", "R3_full"),
            ("R4", "Cue-mediated VLM prediction, speed on", "R4_sp1"), ("R4", "… speed off", "R4_sp0"),
            ("G", "Geometry alone (H: chance by construction)", "G")]
    sls = ("all", "H", "E", "H30", "all_excl_flagged")
    if not R.get("has_R4"):
        L.insert(L.index("## R0–R4 on val") + 1, "*R4 pending (D5 run); R4 rows and R4-based gaps omitted.*")
    for i, n, k in rows:
        if k not in T["all"]:
            continue
        L.append(f"| {i} | {n} | " + " | ".join(fmt(T[s][k]) for s in sls) + " |")
    L += ["", "| Gap (operational name) | all | H | E | H30 | all excl. flagged |", "|---|---|---|---|---|---|"]
    for k, n in (("oracle_to_VLM_gap", "Oracle-to-VLM gap: R1-cues − R2 (speed off)"),
                 ("perception_cost_language_sp1", "Perception cost within the language pipeline: R2 − R4 (speed on)"),
                 ("perception_cost_language_sp0", "… (speed off)"),
                 ("perception_cost_fixed_predictor", "Perception cost under a fixed supervised predictor: R1 − R3"),
                 ("cue_mediated_gain", "Cue-mediated gain: R4 (speed on) − R0"),
                 ("R3_minus_R0", "R3 − R0")):
        if k not in T["all"]:
            continue
        L.append(f"| {n} | " + " | ".join(fmt(T[s][k], "diff") for s in sls) + " |")
    L.append("")
    open(os.path.join(st, "stageD_report.md"), "w", encoding="utf-8").write("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["perception", "final"])
    ap.add_argument("--study", required=True)
    ap.add_argument("--scores"); ap.add_argument("--summary")
    ap.add_argument("--samples", default=os.path.join(HERE, "..", "..", "outputs", "data", "pie_val", "samples_val_S1.jsonl"))
    ap.add_argument("--r4_scores"); ap.add_argument("--r4_summary")
    ap.add_argument("--tag", default="qwen")
    a = ap.parse_args()
    perception(a) if a.mode == "perception" else final(a)
