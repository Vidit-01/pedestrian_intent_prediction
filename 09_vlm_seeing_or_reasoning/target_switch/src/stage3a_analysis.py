"""Stage 3a analysis (prereg_target_switch.md §2). Scores: frozen cached text scores + the 70 new TS3A passes.
Usage: python target_switch/src/stage3a_analysis.py --scores target_switch/outputs/ts3a/scores_TTS3A_qwen.parquet"""
import argparse, json, os, sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
TS = os.path.dirname(HERE)
ST = os.path.join(os.path.dirname(TS), "seeing_or_reasoning")
sys.path.insert(0, os.path.join(ST, "src"))
from calib import holm, pboot  # noqa: E402
from sor_stats import SEED, _boot_idx, _pct, auc, auc_ci  # noqa: E402

VARS = ["R4", "R4walk", "R4walkFP", "R4walkFN", "R2walkwrong"]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--scores", required=True); a = ap.parse_args()
    M = pd.read_csv(os.path.join(TS, "jobs", "map_TS3A.csv"))
    cached = json.load(open(os.path.join(TS, "jobs", "cached_text_scores.json")))
    new = pd.read_parquet(a.scores)
    assert new.s.notna().all(), "NaN in new scores"
    newmap = {k.split("|")[0].replace("ts3a_", ""): s for k, s in zip(new.key, new.s)}
    allsc = {**cached, **newmap}
    M["s"] = M.text_hash.map(allsc)
    miss = int(M.s.isna().sum())
    assert miss == 0, f"{miss} prompt slots without a score"
    W = M.pivot_table(index=["ped", "calib", "variant", "speed"], columns="order", values="s").reset_index()
    W["s"] = (W.YN + W.NY) / 2
    pred = pd.read_csv(os.path.join(ST, "analysis_predictions_test.csv")).set_index("track_id")
    peds = list(pred.index)
    y, cl = pred.label.values, pred["clip"].values
    get = lambda m, v, sp: W[(W.calib == m) & (W.variant == v) & (W.speed == sp)].set_index("ped").s.reindex(peds).values
    R2 = {True: pred.R2_sp1.values, False: pred.R2_sp0.values}
    checks = dict(new_passes=len(new), new_expected=70, nan=int(new.s.isna().sum()),
                  R4a_auc=auc(y, get("a", "R4", True)), R4a_frozen=auc(y, pred.R4_sp1.values),
                  R4a_identical_scores=bool(np.allclose(get("a", "R4", True), pred.R4_sp1.values, atol=0)),
                  R2_frozen=auc(y, R2[True]))
    idx = _boot_idx(cl, "clip", np.random.default_rng(SEED))
    out = dict(checks=checks, auc={}, contrasts={}, p1_share={})
    for sp in (True, False):
        for m in "abc":
            S = {v: get(m, v, sp) for v in VARS}
            for v in VARS:
                out["auc"][f"{m}/{v}/sp{int(sp)}"] = auc_ci(y, S[v], cl)
            con = {"R4walk-R4": (S["R4walk"], S["R4"]), "R4walkFP-R4": (S["R4walkFP"], S["R4"]),
                   "R4walkFN-R4": (S["R4walkFN"], S["R4"]), "R2-R2walkwrong": (R2[sp], S["R2walkwrong"])}
            res = {}
            for k, (x1, x0) in con.items():
                d = auc(y, x1) - auc(y, x0)
                bs = [auc(y[i], x1[i]) - auc(y[i], x0[i]) for i in idx]
                res[k] = dict(diff=d, ci_clip=_pct(bs), p=pboot(bs))
            ph = holm({k: r["p"] for k, r in res.items()})
            for k in res:
                res[k]["p_holm"] = ph[k]
            out["contrasts"][f"{m}/sp{int(sp)}"] = res
            p1 = auc(y, R2[sp]) - auc(y, S["R4"])
            out["p1_share"][f"{m}/sp{int(sp)}"] = dict(P1=p1, walk_gain=res["R4walk-R4"]["diff"],
                                                       share=res["R4walk-R4"]["diff"] / p1 if p1 else np.nan)
    os.makedirs(os.path.join(TS, "results"), exist_ok=True)
    json.dump(out, open(os.path.join(TS, "results", "stage3a.json"), "w"), indent=1, default=float)
    # ---- markdown
    c = lambda v: f"[{v[0]:+.3f}, {v[1]:+.3f}]"
    L = ["# Stage 3a: walking correction through Qwen's reader (PIE test, 694 tracks)", "",
         "Pre-registered in `prereg_target_switch.md` §2 (commit a4d03e0). Text-only prompts on the frozen R4 template (3-level control). "
         "AUC CIs and contrast CIs: 95% clip-cluster bootstrap (2,000, seed 0). p: two-sided bootstrap; Holm within each calibration × speed family of 4.", "",
         f"Checks: {checks['new_passes']}/70 new passes, NaN {checks['nan']}; R4(a) {checks['R4a_auc']:.3f} vs frozen {checks['R4a_frozen']:.3f} "
         f"(scores identical: {checks['R4a_identical_scores']}); R2 frozen {checks['R2_frozen']:.3f}.", "",
         "## AUC per variant", "", "| Calibration | Speed | R4 | R4walk | R4walkFP | R4walkFN | R2walkwrong | R2 (frozen) |", "|---|---|---|---|---|---|---|---|"]
    for sp in (1, 0):
        for m in "abc":
            L.append(f"| {m} | {'on' if sp else 'off'} | " + " | ".join(f"{out['auc'][f'{m}/{v}/sp{sp}']['auc']:.3f}" for v in VARS)
                     + f" | {auc(y, R2[bool(sp)]):.3f} |")
    L += ["", "## Contrasts (primary family: calibration a, speed on)", "", "| Family | Contrast | Δ AUC | 95% CI | p | p (Holm) |", "|---|---|---|---|---|---|"]
    for fam, res in out["contrasts"].items():
        for k, r in res.items():
            star = " **(primary)**" if fam == "a/sp1" and k == "R4walk-R4" else ""
            L.append(f"| {fam} | {k}{star} | {r['diff']:+.3f} | {c(r['ci_clip'])} | {r['p']:.3f} | {r['p_holm']:.3f} |")
    L += ["", "## Share of P1 recovered by correcting walking (descriptive)", "", "| Family | P1 = R2 − R4 | R4walk − R4 | share |", "|---|---|---|---|"]
    for fam, r in out["p1_share"].items():
        L.append(f"| {fam} | {r['P1']:+.3f} | {r['walk_gain']:+.3f} | {r['share']:.2f} |")
    open(os.path.join(TS, "results", "stage3a.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
