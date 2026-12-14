"""Gate analyses for the ICE-PRISM computational pilot. python ice_analyze.py --out DIR --cfg pilot_config.json"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def ci(d):
    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    return (float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))) if len(d) else (np.nan, np.nan)


def boot_groups(groups, n, seed=0):
    u, inv = np.unique(groups, return_inverse=True)
    mem = [np.where(inv == i)[0] for i in range(len(u))]
    rng = np.random.default_rng(seed)
    return [np.concatenate([mem[i] for i in rng.integers(0, len(u), len(u))]) for _ in range(n)]


def gate1(a, cfg, ds):
    D = np.load(os.path.join(a.data, f"{ds}.npz"))
    te = D["split"] == "test"
    y, vid = D["y"][te], D["video"][te]
    G = cfg["gate1"]
    runs = {k: [json.load(open(os.path.join(a.out, "gate1", f"{ds}_{k}_seed{s}.json"))) for s in G["seeds"]] for k in G["baselines"]}
    rows = []
    for k, rr in runs.items():
        r = dict(dataset=ds, model=k, val_auroc=np.mean([x["val_auroc"] for x in rr]))
        for m in ("auroc", "auprc", "brier", "log_loss", "ece", "f1"):
            r[m] = float(np.mean([x["crossing"][m] for x in rr]))
        r["auroc_per_seed"] = str([round(x["crossing"]["auroc"], 3) for x in rr])
        if "event" in rr[0]:
            r.update(event_nll=float(np.mean([x["event"]["nll"] for x in rr])), macro_f1=float(np.mean([x["event"]["macro_f1"] for x in rr])), ade_px=float(np.mean([x["physical"]["ade_px"] for x in rr])), fde_px=float(np.mean([x["physical"]["fde_px"] for x in rr])))
            if "onset_detected_frac" in rr[0]["event"]:
                r["onset_detected"] = float(np.mean([x["event"]["onset_detected_frac"] for x in rr]))
                vals = [x["event"]["onset_mae_frames"] for x in rr if x["event"]["onset_mae_frames"] is not None]
                r["onset_mae_frames"] = float(np.mean(vals)) if vals else np.nan
            for cn, i in (("waiting", 0), ("assessing", 1), ("preparing", 2), ("initiating", 3), ("crossing", 4)):
                if k != "B2c":
                    r[f"recall_{cn}"] = float(np.mean([x["event"]["recall"][i] for x in rr]))
        rows.append(r)
    df = pd.DataFrame(rows)
    groups = boot_groups(vid, G["n_boot"])
    P = {k: np.mean([x["p_test"] for x in rr], 0) for k, rr in runs.items()}
    def AUC(k, ix):
        return roc_auc_score(y[ix], P[k][ix]) if len(np.unique(y[ix])) == 2 else np.nan
    comps = []
    for a_, b_ in (("B1", "B0"), ("B2", "B0"), ("B2", "B1"), ("B2", "B2c"), ("B3", "B2")):
        d = np.array([AUC(a_, ix) - AUC(b_, ix) for ix in groups])
        comps.append(dict(dataset=ds, comparison=f"{a_} - {b_}", diff_auroc=float(AUC(a_, np.arange(len(y))) - AUC(b_, np.arange(len(y)))), ci_lo=ci(d)[0], ci_hi=ci(d)[1]))
    comp = pd.DataFrame(comps)
    m = json.load(open(os.path.join(a.out, "gate1", f"{ds}_markov.json")))
    b2 = runs["B2"]
    beat = all(x["event"]["nll"] < m["markov_nll"] and x["event"]["nll"] < m["marginal_nll"] for x in b2)
    gain = comp[comp.comparison == "B2 - B1"].iloc[0]
    return df, comp, dict(events_beat_baseline=bool(beat), b2_nll_mean=float(np.mean([x["event"]["nll"] for x in b2])), markov_nll=m["markov_nll"], marginal_nll=m["marginal_nll"], event_signal=bool(gain.diff_auroc >= G["criteria"]["event_signal_auroc_gain_min"] and gain.ci_lo > 0), b2_minus_b1=float(gain.diff_auroc), b2_minus_b1_ci=(float(gain.ci_lo), float(gain.ci_hi)))


def gate1b(a, cfg):
    G = cfg["gate1b"]
    reps = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(a.out, "gate1b", "rep_*.json")))]
    rows = []
    for r in reps:
        pid, lev = np.array(r["pid"]), np.array(r["level"])
        ho = np.isin(lev, (2, 5))
        for model, v in r["models"].items():
            row = dict(n_part=r["n_part"], rep=r["rep"], model=model)
            for g in ("train_levels", "interp", "extrap", "heldout"):
                row[f"nll_{g}"] = v.get("nll", {}).get(g, np.nan)
                row[f"auroc_{g}"] = v["crossing"][g]["auroc"]
                row[f"brier_{g}"] = v["crossing"][g]["brier"]
                row[f"pearson_{g}"] = v.get("contrast", {}).get(g, {}).get("pearson", np.nan)
                row[f"contrast_mae_{g}"] = v.get("contrast", {}).get(g, {}).get("mae", np.nan)
            rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(a.out, "gate1b_by_replicate.csv"), index=False)
    full = table[table.n_part == G["n_full_models_at"]]
    summary = full.groupby("model").mean(numeric_only=True).drop(columns=["n_part", "rep"]).reset_index()
    # primary: held-out profiles on held-out participants, relative NLL reduction vs M2-all, participant-clustered bootstrap
    prim = []
    for r in reps:
        pid, lev = np.array(r["pid"]), np.array(r["level"])
        ho = np.where(np.isin(lev, (2, 5)))[0]
        groups = boot_groups(pid[ho], G["n_boot"], r["rep"])
        base = np.array(r["models"]["M2a"]["_nll_all"])[ho]
        for k in ("M3", "M4", "M3s"):
            if k not in r["models"]:
                continue
            x = np.array(r["models"][k]["_nll_all"])[ho]
            rel = 1 - x.mean() / base.mean()
            d = np.array([1 - x[ix].mean() / base[ix].mean() for ix in groups])
            lo, hi = ci(d)
            prim.append(dict(n_part=r["n_part"], rep=r["rep"], model=k, rel_nll_reduction=float(rel), ci_lo=lo, ci_hi=hi, detect=bool(rel >= G["criteria"]["go_threshold_rel_reduction"] and lo > 0), within_margin=bool(abs(rel) <= G["criteria"]["equivalence_margin_rel"] and lo >= -G["criteria"]["equivalence_margin_rel"] and hi <= G["criteria"]["equivalence_margin_rel"])))
    prim = pd.DataFrame(prim)
    prim.to_csv(os.path.join(a.out, "gate1b_primary_by_replicate.csv"), index=False)
    pow_ = prim.groupby(["n_part", "model"]).agg(mean_rel_reduction=("rel_nll_reduction", "mean"), sd=("rel_nll_reduction", "std"), detection_rate=("detect", "mean"), share_ci_within_margin=("within_margin", "mean"), n_replicates=("detect", "size")).reset_index()
    pow_.to_csv(os.path.join(a.out, "gate1b_power.csv"), index=False)
    sm = full[full.model == "M2a"].mean(numeric_only=True)
    rec_ok = bool(sm["pearson_train_levels"] >= 0.70 and sm["pearson_interp"] >= 0.50 and sm["pearson_extrap"] >= 0.50)
    summary.to_csv(os.path.join(a.out, "gate1b_summary_N30.csv"), index=False)
    return dict(contrast_recovery_ok=rec_ok, m2a_pearson=dict(train=float(sm["pearson_train_levels"]), interp=float(sm["pearson_interp"]), extrap=float(sm["pearson_extrap"]))), summary, pow_


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--cfg", required=True)
    a = ap.parse_args()
    cfg = json.load(open(a.cfg))
    G = {}
    for ds in ("pie", "jaad"):
        df, comp, res = gate1(a, cfg, ds)
        df.to_csv(os.path.join(a.out, f"gate1_{ds}_models.csv"), index=False)
        comp.to_csv(os.path.join(a.out, f"gate1_{ds}_comparisons.csv"), index=False)
        G[f"gate1_{ds}"] = res
    res, summ, pow_ = gate1b(a, cfg)
    G["gate1b"] = res
    json.dump(G, open(os.path.join(a.out, "gates_summary.json"), "w"), indent=1, default=float)
    print(json.dumps(G, indent=1, default=float))


if __name__ == "__main__":
    main()
