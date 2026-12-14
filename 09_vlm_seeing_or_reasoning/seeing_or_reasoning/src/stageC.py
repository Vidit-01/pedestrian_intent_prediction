"""Stage C analysis: R2 (oracle-cue VLM prediction), R1-text, cue-flip sensitivity. Val only.
Usage: python stageC.py --study <dir> --scores <scores_C_qwen.parquet> --summary <summary.json> --label "Qwen2.5-VL-3B"
"""
import argparse, json, os, sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from sor_stats import B, SEED, auc_ci, diff_ci, fmt  # noqa: E402


def clip_boot_mean(v, clips):
    v, clips = np.asarray(v, float), np.asarray(clips)
    uc = np.unique(clips); mem = {c: np.flatnonzero(clips == c) for c in uc}
    rng = np.random.default_rng(SEED)
    bs = [v[np.concatenate([mem[c] for c in rng.choice(uc, len(uc))])].mean() for _ in range(B)]
    return float(v.mean()), [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--study", required=True)
    ap.add_argument("--scores", required=True)
    ap.add_argument("--summary", required=True)
    ap.add_argument("--label", default="Qwen2.5-VL-3B")
    ap.add_argument("--tag", default="qwen")
    ap.add_argument("--jobs", default=None, help="jobs_C.jsonl (prompt text, for the tie check)")
    a = ap.parse_args()
    df = pd.read_parquet(a.scores)
    summ = json.load(open(a.summary))
    det = summ.get("determinism_max_abs_ds")
    piv = df.pivot_table(index=["ped", "variant", "speed"], columns="order", values="s")
    piv["s"] = (piv.YN + piv.NY) / 2
    piv["order_effect"] = piv.YN - piv.NY
    S = piv.reset_index()
    Bv = pd.read_csv(os.path.join(a.study, "stageB_val_predictions.csv"), keep_default_na=False)
    T = pd.read_csv(os.path.join(a.study, "r1_text_val_predictions.csv"), keep_default_na=False)
    base = Bv.merge(T[["track_id", "R1_text_sp1", "R1_text_sp0"]], on="track_id")
    R = dict(model=a.label, n_passes=len(df), expected=summ.get("expected"), determinism_max_abs_ds=det,
             n_nan=summ.get("n_nan"), mass_median=summ.get("mass_median"), top_tokens=summ.get("top_tokens"))
    R["head_checks"] = head_checks(df, a, S)
    for sp in (1, 0):
        o = S[(S.variant == "oracle") & (S.speed == bool(sp))].set_index("ped")["s"]
        base[f"R2_sp{sp}"] = base.track_id.map(o)
        R[f"R2_sp{sp}_desc"] = dict(sd=float(o.std()), yes_rate=float((o > 0).mean()),
                                    order_effect_mean_abs=float(S[(S.variant == "oracle") & (S.speed == bool(sp))]
                                                                .order_effect.abs().mean()),
                                    n_unique_s=int(o.nunique()))
    flagged = set(pd.read_csv(os.path.join(a.study, "flagged_tracks.csv")).track_id)
    slices = {"all": np.ones(len(base), bool), "H": base.H.values == 1, "E": base.H.values == 0,
              "H30": base.H30.values == 1, "all_excl_flagged": ~base.track_id.isin(flagged).values}
    out = {}
    for sl, m in slices.items():
        d = base[m]
        y, c = d.label, d["clip"]
        out[sl] = {k: auc_ci(y, d[k], c) for k in ("R2_sp1", "R2_sp0", "R1_cues", "R1_full", "R1_text_sp1",
                                                     "R1_text_sp0", "C1", "C2")}
        out[sl]["oracle_to_VLM_gap_cues"] = diff_ci(y, d.R1_cues, d.R2_sp0, c)          # R1-cues − R2 (no speed)
        out[sl]["oracle_to_VLM_gap_full"] = diff_ci(y, d.R1_full, d.R2_sp1, c)          # R1-full − R2 (+speed)
        out[sl]["R1text_minus_R2_sp0"] = diff_ci(y, d.R1_text_sp0, d.R2_sp0, c)
        out[sl]["R1text_minus_R2_sp1"] = diff_ci(y, d.R1_text_sp1, d.R2_sp1, c)
        out[sl]["R2_sp1_minus_C1"] = diff_ci(y, d.R2_sp1, d.C1, c)                    # oracle text vs video (+speed)
        out[sl]["R2_sp0_minus_C2"] = diff_ci(y, d.R2_sp0, d.C2, c)
    R["val"] = out

    # ---------------- cue-flip (C4): s(cue on) − s(cue off) per track, both speed settings
    cues = pd.read_csv(os.path.join(a.study, "cues_val.csv"), keep_default_na=False).set_index("track_id")
    clip_of = cues["clip"].to_dict()
    fl = {}
    for sp in (True, False):
        Ssp = S[S.speed == sp].set_index(["ped", "variant"])["s"]
        res = {}
        for cue in ("walking", "looking", "intersection"):
            d, dc = [], []
            for pid, c in cues.iterrows():
                so, sf = Ssp.get((pid, "oracle")), Ssp.get((pid, f"flip_{cue}"))
                if so is None or sf is None:
                    continue
                d.append((so - sf) if c[cue] == 1 else (sf - so)); dc.append(clip_of[pid])
            m, ci = clip_boot_mean(d, dc)
            res[cue] = dict(delta_on_minus_off=m, ci_clip=ci, n=len(d), frac_positive=float(np.mean(np.array(d) > 0)))
        lv = {}
        for pid, c in cues.iterrows():
            row = {int(c.control): Ssp.get((pid, "oracle"))}
            for l in (0, 1, 2):
                if l != int(c.control):
                    row[l] = Ssp.get((pid, f"control_to_{l}"))
            lv[pid] = row
        L = pd.DataFrame(lv).T.astype(float)
        for a_, b_ in ((1, 0), (2, 0), (2, 1)):
            m, ci = clip_boot_mean((L[a_] - L[b_]).values, [clip_of[p] for p in L.index])
            res[f"control_{a_}_minus_{b_}"] = dict(delta=m, ci_clip=ci, n=len(L))
        res["control_mean_s_by_level"] = {int(l): float(L[l].mean()) for l in (0, 1, 2)}
        fl[f"sp{int(sp)}"] = res
    # data directions (train): crossing-rate difference, GBT partial dependence, LR coef (descriptive)
    sB = json.load(open(os.path.join(a.study, "stageB_results.json")))
    tr = pd.read_csv(os.path.join(a.study, "cues_train.csv"), keep_default_na=False)
    data_dir = {c: float(tr[tr[c] == 1].label.mean() - tr[tr[c] == 0].label.mean())
                for c in ("walking", "looking", "intersection")}
    for a_, b_ in ((1, 0), (2, 0), (2, 1)):
        data_dir[f"control_{a_}_minus_{b_}"] = float(tr[tr.control == a_].label.mean() - tr[tr.control == b_].label.mean())
    gbt = sB["gbt_cue_effects_train_pd"]
    gbt_dir = {c: gbt[c] for c in ("walking", "looking", "intersection")}
    for a_, b_ in ((1, 0), (2, 0), (2, 1)):
        gbt_dir[f"control_{a_}_minus_{b_}"] = gbt[f"control={a_}"] - gbt[f"control={b_}"]
    coef = sB["fit"]["R1_cues"]["coef_std"]
    lr_dir = {"walking": coef["walking"], "looking": coef["looking"], "intersection": coef["intersection"],
              "control_1_minus_0": coef["ctrl1"], "control_2_minus_0": coef["ctrl2"],
              "control_2_minus_1": coef["ctrl2"] - coef["ctrl1"]}
    table = []
    for k in ("walking", "looking", "intersection", "control_1_minus_0", "control_2_minus_0", "control_2_minus_1"):
        v = fl["sp1"][k]
        dv = v.get("delta_on_minus_off", v.get("delta"))
        v0 = fl["sp0"][k]
        dv0 = v0.get("delta_on_minus_off", v0.get("delta"))
        table.append(dict(cue=k, vlm_delta_sp1=dv, vlm_ci_sp1=v["ci_clip"], vlm_delta_sp0=dv0, vlm_ci_sp0=v0["ci_clip"],
                          data_rate_diff=data_dir[k], gbt_pd=gbt_dir[k], lr_coef=lr_dir[k],
                          sign_agree_gbt=bool(np.sign(dv) == np.sign(gbt_dir[k])),
                          sign_agree_lr=bool(np.sign(dv) == np.sign(lr_dir[k])),
                          sign_agree_data=bool(np.sign(dv) == np.sign(data_dir[k]))))
    R["cue_flip"] = fl
    R["cue_flip_table"] = table
    base.to_csv(os.path.join(a.study, f"stageC_val_predictions_{a.tag}.csv"), index=False)
    json.dump(R, open(os.path.join(a.study, f"stageC_results_{a.tag}.json"), "w"), indent=1, default=float)
    write_report(a.study, R, a.tag)


def head_checks(df, a, S):
    """D14 / D23 checks: fp32 head used in every pass (by order x speed x variant), fp16-grid share, tie counts."""
    hc = {}
    df = df.copy()
    df["cell"] = df.order + "|sp" + df.speed.astype(int).astype(str)
    hc["logits_dtype_by_order_speed"] = {c: {k: int(v) for k, v in g.logits_dtype.value_counts().items()} for c, g in df.groupby("cell")}
    hc["logits_dtype_by_variant"] = {v: {k: int(v) for k, v in g.logits_dtype.value_counts().items()} for v, g in df.groupby("variant")}
    hc["all_passes_fp32"] = bool((df.logits_dtype == "torch.float32").all())
    # fp16 logits put s on a 1/64 grid at |s| < 1 (the pilot's scores); fp32 logits should almost never land on it
    hc["share_s_on_fp16_grid"] = float(np.isclose(df.s * 64, np.round(df.s * 64), atol=1e-6).mean())
    jobs = a.jobs or os.path.join(a.study, "jobs", "jobs_C.jsonl")
    text = {}
    for l in open(jobs, encoding="utf-8"):
        j = json.loads(l)
        if j["variant"] == "oracle" and j["order"] == "YN":
            text[(j["ped"], bool(j["speed"]))] = j["text"]
    for sp in (1, 0):
        o = S[(S.variant == "oracle") & (S.speed == bool(sp))][["ped", "s"]].copy()
        o["prompt"] = [text[(p_, bool(sp))] for p_ in o.ped]
        n = len(o)
        tied = o.s.duplicated(keep=False)
        # ties between tracks whose prompts differ: identical prompts must give identical s at any precision
        g = o.groupby("s").prompt.nunique()
        o["tie_diff_prompt"] = o.s.map(g) > 1
        hc[f"ties_R2_sp{sp}"] = dict(n=n, n_minus_distinct=int(n - o.s.nunique()), tracks_tied=int(tied.sum()),
                                     distinct_prompts=int(o.prompt.nunique()),
                                     tracks_tied_across_different_prompts=int(o.tie_diff_prompt.sum()))
    hc["pilot_C1_reference"] = dict(n=239, n_minus_distinct=144, tracks_tied=191, head="fp16")
    return hc


def head_lines(hc):
    L = ["## fp32 output layer (D14) and score resolution", "",
         f"- **fp32 head in every pass:** {'YES' if hc['all_passes_fp32'] else 'NO'}. logits dtype by answer order x speed: "
         + "; ".join(f"{c}: {d}" for c, d in sorted(hc["logits_dtype_by_order_speed"].items()))
         + ". By variant: " + "; ".join(f"{v}: {d}" for v, d in sorted(hc["logits_dtype_by_variant"].items())) + ".",
         f"- Share of pass scores on the fp16 1/64 grid: {hc['share_s_on_fp16_grid']:.1%} (the pilot's fp16 head: 100%).", "",
         "| Track scores (R2, oracle, mean of orders) | n | n − distinct values | tracks sharing a score | distinct prompts | tracks tied with a *different* prompt |",
         "|---|---|---|---|---|---|"]
    for sp in (1, 0):
        t = hc[f"ties_R2_sp{sp}"]
        L.append(f"| R2, speed {'on' if sp else 'off'} | {t['n']} | {t['n_minus_distinct']} | {t['tracks_tied']} | "
                 f"{t['distinct_prompts']} | {t['tracks_tied_across_different_prompts']} |")
    p = hc["pilot_C1_reference"]
    L += [f"| Pilot C1 (fp16 head, video) | {p['n']} | {p['n_minus_distinct']} | {p['tracks_tied']} | — | — |", "",
          "Identical prompts give identical scores at any precision, so ties among tracks with the same cue text "
          "(and speed) are expected; the head-resolution test is the last column.", ""]
    return L


def write_report(study, R, tag):
    V = R["val"]
    L = [f"# Stage C report: prediction from oracle cue text ({R['model']}, PIE val)", "",
         "*Code: `src/prompts.py` (template, D21), `src/sor_score.py` (Kaggle scorer, D14), `src/r1_text.py` (D22), "
         f"`src/stageC.py`. Numbers: `stageC_results_{tag}.json`. AUC with clip-cluster 95% CI (2,000 resamples); "
         "track-bootstrap and DeLong CIs in the JSON. R2 = mean of both answer orders.*", "",
         "## Pipeline checks", "",
         f"- Passes: {R['n_passes']} / {R['expected']}; NaN: {R['n_nan']}; Yes/No probability mass median "
         f"{R['mass_median']:.3f}; top tokens {R['top_tokens']}.",
         f"- **Determinism with fp32 final norm + lm_head (D14):** max |Δs| = {R['determinism_max_abs_ds']:.2e} "
         f"over 10 rescored passes + 1 pass repeated 10× (criterion < 1e-3: "
         f"**{'PASS' if R['determinism_max_abs_ds'] < 1e-3 else 'FAIL'}**).",
         f"- R2 score spread: SD(s) {R['R2_sp1_desc']['sd']:.3f} (speed on), {R['R2_sp0_desc']['sd']:.3f} (off); "
         f"yes-rate {R['R2_sp1_desc']['yes_rate']:.1%} / {R['R2_sp0_desc']['yes_rate']:.1%}; mean |order effect| "
         f"{R['R2_sp1_desc']['order_effect_mean_abs']:.3f} / {R['R2_sp0_desc']['order_effect_mean_abs']:.3f}; "
         f"distinct track scores {R['R2_sp1_desc']['n_unique_s']} / {R['R2_sp0_desc']['n_unique_s']} "
         "(the oracle text takes at most 2·2·2·3 = 24 cue patterns, plus speed).", "",
         *head_lines(R["head_checks"]),
         "## AUC on val", "",
         "| Predictor | all | H | E | H30 (sens.) | all excl. flagged |", "|---|---|---|---|---|---|"]
    names = {"R2_sp1": "R2 oracle-cue VLM prediction, speed on", "R2_sp0": "R2 oracle-cue VLM prediction, speed off",
             "R1_cues": "R1-cues supervised oracle-cue reference", "R1_full": "R1-full (cues + geometry)",
             "R1_text_sp1": "R1-text, speed on", "R1_text_sp0": "R1-text, speed off",
             "C1": "R0 end-to-end (pilot C1, video + speed)", "C2": "pilot C2 (video, no speed)"}
    sls = ("all", "H", "E", "H30", "all_excl_flagged")
    for k, n in names.items():
        L.append(f"| {n} | " + " | ".join(fmt(V[s][k]) for s in sls) + " |")
    L += ["", "**Gaps (paired, same tracks; clip-cluster CI):**", "", "| Gap | all | H | E | H30 | all excl. flagged |",
          "|---|---|---|---|---|---|"]
    gaps = {"oracle_to_VLM_gap_cues": "Oracle-to-VLM gap, cues only: R1-cues − R2 (speed off)",
            "oracle_to_VLM_gap_full": "Oracle-to-VLM gap, with context: R1-full − R2 (speed on)",
            "R1text_minus_R2_sp0": "Same text, supervised vs zero-shot: R1-text − R2 (speed off)",
            "R1text_minus_R2_sp1": "Same text, supervised vs zero-shot: R1-text − R2 (speed on)",
            "R2_sp1_minus_C1": "R2 (speed on) − R0 (oracle cue text vs video)",
            "R2_sp0_minus_C2": "R2 (speed off) − pilot C2"}
    for k, n in gaps.items():
        L.append(f"| {n} | " + " | ".join(fmt(V[s][k], "diff") for s in sls) + " |")
    L += ["", "## C4: cue-flip sensitivity", "",
          "Δs = s(cue stated present) − s(cue stated absent), same track, everything else in the text unchanged; mean "
          "over the 239 val tracks with a clip-cluster CI. Control: s at one level − s at another (both sentences "
          "edited together, D18). Data direction from train: crossing-rate difference, GBT partial dependence (the "
          "direction D18 says to use), standardised LR coefficient (descriptive only).", "",
          "| Cue | VLM Δs, speed on | VLM Δs, speed off | train crossing-rate diff | GBT PD | LR coef | sign agrees (GBT / data / LR) |",
          "|---|---|---|---|---|---|---|"]
    for t in R["cue_flip_table"]:
        L.append(f"| {t['cue']} | {t['vlm_delta_sp1']:+.3f} [{t['vlm_ci_sp1'][0]:+.2f}, {t['vlm_ci_sp1'][1]:+.2f}] | "
                 f"{t['vlm_delta_sp0']:+.3f} [{t['vlm_ci_sp0'][0]:+.2f}, {t['vlm_ci_sp0'][1]:+.2f}] | "
                 f"{t['data_rate_diff']:+.3f} | {t['gbt_pd']:+.3f} | {t['lr_coef']:+.2f} | "
                 f"{'yes' if t['sign_agree_gbt'] else 'NO'} / {'yes' if t['sign_agree_data'] else 'NO'} / "
                 f"{'yes' if t['sign_agree_lr'] else 'NO'} |")
    L.append("")
    open(os.path.join(study, f"stageC_report_{tag}.md"), "w", encoding="utf-8").write("\n".join(L))


if __name__ == "__main__":
    main()
