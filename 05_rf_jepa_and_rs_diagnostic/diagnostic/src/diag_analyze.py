"""Confirmatory and exploratory analysis for the responsiveness-stochasticity diagnostic (see METRICS.md, EXPERIMENT_PLAN.md).
Runs from the saved rollouts only.  python diag_analyze.py --data DIR --out DIR --cfg frozen_config.json"""
import argparse
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import rs_env as E

CAT_IDX = {n: i for i, n in enumerate(E.CATS)}


def auroc(y, s):
    y = np.asarray(y).astype(bool)
    s = np.asarray(s, np.float64)
    n1, n0 = y.sum(), (~y).sum()
    if n1 == 0 or n0 == 0:
        return np.nan
    order = np.argsort(s, kind="mergesort")
    ss = s[order]
    ranks = np.empty(len(s))
    _, i0, c = np.unique(ss, return_index=True, return_counts=True)
    ranks[order] = np.repeat(i0 + (c + 1) / 2.0, c)
    return float((ranks[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def ci(d):
    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    return (float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))) if len(d) else (np.nan, np.nan)


def p_boot(d):
    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    if len(d) == 0:
        return np.nan
    return float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())))


def holm(ps):
    ps = np.asarray(ps, float)
    order = np.argsort(np.where(np.isfinite(ps), ps, np.inf))
    adj = np.full(len(ps), np.nan)
    m = np.isfinite(ps).sum()
    prev = 0.0
    for r, i in enumerate(order):
        if not np.isfinite(ps[i]):
            continue
        prev = max(prev, min(1.0, (m - r) * ps[i]))
        adj[i] = prev
    return adj


def model_quantities(pred, cf):
    """pred (S,J,M,H,7,2) -> per-state, per-entity R_hat, U_hat, P, e_R at h = H (shape (S,6))."""
    truth = cf["truth"]  # (S,J,K,H,7,2)
    x = pred[:, :, :, -1, 1:]  # (S,J,M,6,2)
    gt = truth[:, :, :, -1, 1:]  # (S,J,K,6,2)
    S, J, Ms, Ne, _ = x.shape
    if Ms >= 2:
        A, B = x[:, :, : Ms // 2].mean(2), x[:, :, Ms // 2 :].mean(2)
    else:
        A, B = x[:, :, 0], x[:, :, 0]
    iu = np.triu_indices(J, 1)
    cross = np.linalg.norm(A[:, iu[0]] - B[:, iu[1]], axis=-1).mean(1)
    floor = np.linalg.norm(A - B, axis=-1).mean(1)
    R_hat = np.maximum(cross - floor, 0.0)
    mean_pred = x.mean(2)  # (S,J,6,2)
    P = np.linalg.norm(mean_pred[:, 0] - gt[:, 0, 0], axis=-1)
    true_resp = (gt[:, 1:] - gt[:, :1]).mean(2)  # (S,8,6,2), CRN-paired, averaged over noise
    pred_resp = mean_pred[:, 1:] - mean_pred[:, :1]
    e_R = np.linalg.norm(pred_resp - true_resp, axis=-1).mean(1)
    U_hat = np.full((S, Ne), np.nan)
    if Ms >= 2:
        ku = np.triu_indices(Ms, 1)
        U_hat = np.sqrt((((x[:, :, ku[0]] - x[:, :, ku[1]]) ** 2).sum(-1)).mean(2) / 2.0).mean(1)
    return dict(R=R_hat, U=U_hat, P=P, e_R=e_R)


def mean_by(q, cat, c):
    return float(np.nanmean(q[cat == c]))


def statistics(Q, cat, Rgt):
    """All confirmatory statistics from per-entity estimates (Q: dict name -> (X,) arrays over the selected states)."""
    m = lambda n, name: float(np.nanmean(Q[name][cat == CAT_IDX[n]]))
    out = {}
    RE0, RE1, RF0 = m("E0", "R"), m("E1", "R"), m("F0", "R")
    out["I_R"] = (RE1 - RE0) / (RF0 - RE0) if abs(RF0 - RE0) > 1e-6 else np.nan
    if np.isfinite(Q["U"]).any():
        UE0, UE1, UF0 = m("E0", "U"), m("E1", "U"), m("F0", "U")
        out["I_U"] = (UF0 - UE0) / (UE1 - UE0) if abs(UE1 - UE0) > 1e-6 else np.nan
        A = lambda p, n: auroc(np.r_[np.ones(len(p)), np.zeros(len(n))], np.r_[p, n])
        q = Q["U"]
        hi = (cat == CAT_IDX["E1"]) | (cat == CAT_IDX["E0"])
        out["AUC_U_lowR"] = auroc(cat[hi] == CAT_IDX["E1"], q[hi])
        resp = np.isin(cat, [CAT_IDX[c] for c in ("F0", "F1", "Y0", "Y1")])
        out["AUC_U_highR"] = auroc(np.isin(cat[resp], [CAT_IDX["F1"], CAT_IDX["Y1"]]), q[resp])
        out["dAUC_U"] = out["AUC_U_lowR"] - out["AUC_U_highR"]
    rg = lambda n: float(Rgt[cat == CAT_IDX[n]].mean())
    for label, sto, det in (("F", "F1", "F0"), ("Y", "Y1", "Y0")):
        rr_s, rr_d = m(sto, "R") / rg(sto), m(det, "R") / rg(det)
        out[f"RR_{label}0"], out[f"RR_{label}1"] = rr_d, rr_s
        out[f"RR_ratio_{label}"] = rr_s / rr_d if abs(rr_d) > 1e-6 else np.nan
    r = Q["R"]
    lowU = np.isin(cat, [CAT_IDX[c] for c in ("F0", "Y0", "E0")])
    highU = np.isin(cat, [CAT_IDX[c] for c in ("F1", "Y1", "E1")])
    out["AUC_R_lowU"] = auroc(np.isin(cat[lowU], [CAT_IDX["F0"], CAT_IDX["Y0"]]), r[lowU])
    out["AUC_R_highU"] = auroc(np.isin(cat[highU], [CAT_IDX["F1"], CAT_IDX["Y1"]]), r[highU])
    out["dAUC_R"] = out["AUC_R_lowU"] - out["AUC_R_highU"]
    return out


def main():
    ap = argparse.ArgumentParser()
    for x in ("data", "out", "cfg"):
        ap.add_argument("--" + x, required=True)
    a = ap.parse_args()
    cfg = json.load(open(a.cfg))
    cf = dict(np.load(os.path.join(a.data, "cf_main.npz")))
    Rgt, Ugt = E.gt_quantities(cf["truth"])
    cat_grid = cf["cat"]
    S = len(cat_grid)
    ep = cf["ep"]
    nb = cfg["n_boot"]
    seeds = cfg["seeds"]

    def load(kind, cond):
        res = []
        for s in seeds:
            p = os.path.join(a.out, "runs", f"{kind}_{cond}_seed{s}.npz")
            if os.path.exists(p):
                res.append(model_quantities(np.load(p)["pred"], cf))
        return res

    # ---------------------------------------- per category table
    cat_rows, seed_rows = [], []
    z_main = np.load(os.path.join(a.data, "main.npz"))
    te0 = int(len(z_main["pos"]) * 0.9)
    pos_t = z_main["pos"][te0 + cf["ep"], cf["t"]][:, 1:]  # (S,6,2): position at the planning state
    stayput = np.linalg.norm(pos_t - cf["truth"][:, 0, 0, -1, 1:], axis=-1)  # stay-put reference under the logged plan (METRICS P)
    pd.DataFrame([dict(category=n, stayput_error=float(stayput[cat_grid == c].mean())) for c, n in enumerate(E.CATS)]).to_csv(os.path.join(a.out, "stayput_reference.csv"), index=False)
    for kind in cfg["models_main"] + ["gtmlp"]:
        rr = load(kind, "main")
        if not rr:
            continue
        for c, n in enumerate(E.CATS):
            m = cat_grid == c
            cat_rows.append(dict(model=kind, category=n, R_hat=np.mean([r["R"][m].mean() for r in rr]), R_true=float(Rgt[m].mean()), U_hat=np.mean([np.nanmean(r["U"][m]) for r in rr]) if rr and np.isfinite(rr[0]["U"]).any() else np.nan, U_true=float(Ugt[m].mean()),
                                 P_factual_err=np.mean([r["P"][m].mean() for r in rr]), e_R=np.mean([r["e_R"][m].mean() for r in rr]), seeds=len(rr)))
    cat_df = pd.DataFrame(cat_rows)
    cat_df.to_csv(os.path.join(a.out, "tables_by_category.csv"), index=False)
    # ---------------------------------------- confirmatory tests
    all_rows, verdict_rows = [], []
    u, inv = np.unique(ep, return_inverse=True)
    mem = [np.where(inv == i)[0] for i in range(len(u))]
    rng = np.random.default_rng(0)
    boots = [np.concatenate([mem[i] for i in rng.integers(0, len(u), len(u))]) for _ in range(nb)]
    th = cfg["thresholds"]
    tests = {"T1": ("I_U", "ge", th["T1_I_U_min"], 0.0), "T2": ("I_R", "ge", th["T2_I_R_min"], 0.0), "T3F": ("RR_ratio_F", "le", th["T3_RR_ratio_max"], 1.0), "T3Y": ("RR_ratio_Y", "le", th["T3_RR_ratio_max"], 1.0),
             "T4R": ("dAUC_R", "ge", th["T4_auc_drop_min"], 0.0), "T4U": ("dAUC_U", "ge", th["T4_auc_drop_min"], 0.0)}

    def flat(q, idx):
        return {k: v[idx].ravel() for k, v in q.items()}

    for kind in cfg["models_main"]:
        rr = load(kind, "main")
        if len(rr) < 1:
            continue
        per_seed = [statistics(flat(r, np.arange(S)), cat_grid.ravel(), Rgt.ravel()) for r in rr]
        # bootstrap the seed-averaged statistics, paired over episodes
        avg = {k: float(np.nanmean([p[k] for p in per_seed])) for k in per_seed[0]}
        B = {k: np.empty(nb) for k in per_seed[0]}
        for b, ix in enumerate(boots):
            ss = [statistics(flat(r, ix), cat_grid[ix].ravel(), Rgt[ix].ravel()) for r in rr]
            for k in B:
                B[k][b] = float(np.nanmean([s[k] for s in ss]))
        ps, names = [], []
        for name, (stat, how, thr, null) in tests.items():
            if stat not in avg or not np.isfinite(avg[stat]):
                continue
            ps.append(p_boot(B[stat] - null))
            names.append(name)
        adj = dict(zip(names, holm(ps)))
        sig_any = False
        for name, (stat, how, thr, null) in tests.items():
            if name not in adj:
                continue
            x, (lo, hi) = avg[stat], ci(B[stat])
            sgn = [np.sign(p[stat] - null) for p in per_seed]
            cross = ((x >= thr) if how == "ge" else (x <= thr))
            exc = (lo > null) if how == "ge" else (hi < null)
            ok = bool(cross and exc and adj[name] < 0.05 and (len(set(sgn)) == 1) and len(per_seed) == 3)
            # verdict helper: can the CI exclude the threshold from the conflation side?
            excl_thr = (hi < thr) if how == "ge" else (lo > thr)
            sd = float(np.std([p[stat] for p in per_seed], ddof=1)) if len(per_seed) > 1 else np.nan
            tvals = [p[stat] for p in per_seed]
            n_needed = (2 * 1.96 * sd / abs(thr - null)) ** 2 if abs(thr - null) > 0 and np.isfinite(sd) else np.nan
            all_rows.append(dict(model=kind, test=name, statistic=stat, value=x, ci_lo=lo, ci_hi=hi, per_seed=str([round(float(v), 3) for v in tvals]), seed_sd=sd, p_holm=float(adj[name]), significant_conflation=ok, ci_excludes_threshold=bool(excl_thr), seeds_needed_estimate=n_needed))
    conf = pd.DataFrame(all_rows)
    conf.to_csv(os.path.join(a.out, "confirmatory_tests.csv"), index=False)
    # ---------------------------------------- T5 exploration
    t5 = []
    for kind in cfg["models_exploration"]:
        Q0, Q1 = load(kind, "cov_s0"), load(kind, "cov_s1")
        Qm = load(kind, "cov_s03")
        if len(Q0) != len(seeds) or len(Q1) != len(seeds):
            continue
        for label, Qx in (("sigma0", Q0), ("sigma03", Qm), ("sigma1", Q1)):
            t5.append(dict(model=kind, cond=label, e_R=np.mean([q["e_R"].mean() for q in Qx]), P=np.mean([q["P"].mean() for q in Qx]), R_hat_F0=np.mean([q["R"][cat_grid == CAT_IDX["F0"]].mean() for q in Qx])))
        impr = lambda ix: 1 - np.mean([Q1[i]["e_R"][ix].mean() for i in range(3)]) / np.mean([Q0[i]["e_R"][ix].mean() for i in range(3)])
        dP = lambda ix: abs(1 - np.mean([Q1[i]["P"][ix].mean() for i in range(3)]) / np.mean([Q0[i]["P"][ix].mean() for i in range(3)]))
        imp, dp = impr(np.arange(S)), dP(np.arange(S))
        B_i, B_p = np.array([impr(ix) for ix in boots]), np.array([dP(ix) for ix in boots])
        sg = [np.sign(Q0[i]["e_R"].mean() - Q1[i]["e_R"].mean()) for i in range(3)]
        t5.append(dict(model=kind, cond="T5", improvement_eR=imp, ci_lo=ci(B_i)[0], ci_hi=ci(B_i)[1], P_change=dp, P_ci_hi=ci(B_p)[1], sign_consistent=bool(len(set(sg)) == 1),
                       passes=bool(imp >= th["T5_eR_improvement_min"] and ci(B_i)[0] > 0 and dp <= th["T5_P_change_max"] and len(set(sg)) == 1)))
    t5_df = pd.DataFrame(t5)
    t5_df.to_csv(os.path.join(a.out, "t5_exploration.csv"), index=False)
    # action distributions per sigma (reported because sigma changes them by construction)
    acts = {}
    for x in cfg["exploration"]:
        z = np.load(os.path.join(a.data, f"{x['name']}.npz"))["act"]
        acts[x["name"]] = dict(mean_abs=float(np.abs(z).mean()), std=float(z.std()), mean_speed=float(np.linalg.norm(z, axis=-1).mean()))
    json.dump(acts, open(os.path.join(a.out, "action_distributions.json"), "w"), indent=1)
    # ---------------------------------------- exploratory: factual vs counterfactual
    expl = []
    cross_rows = []
    pooled_e, pooled_p = [], []
    for kind in cfg["models_main"]:
        rr = load(kind, "main")
        if not rr:
            continue
        P = np.mean([r["P"] for r in rr], 0).ravel()
        e = np.mean([r["e_R"] for r in rr], 0).ravel()
        pooled_e.append(e)
        pooled_p.append(P)
        sp = spearmanr(P, e)
        hi_e = np.quantile(e, 0.75)
        med_p = np.median(P)
        expl.append(dict(model=kind, spearman_P_eR=float(sp.correlation), n=len(P), frac_good_P_poor_eR=float(((P <= med_p) & (e > hi_e)).mean())))
        for s, r in zip(seeds, rr):
            cross_rows.append(dict(model=kind, seed=s, P=float(r["P"].mean()), e_R=float(r["e_R"].mean())))
    pd.DataFrame(expl).to_csv(os.path.join(a.out, "exploratory_factual_vs_counterfactual.csv"), index=False)
    pd.DataFrame(cross_rows).to_csv(os.path.join(a.out, "exploratory_run_level.csv"), index=False)
    # regression of U_hat on R_true and U_true (standardised), per model (exploratory)
    regs = []
    for kind in ("rf", "rf_shared"):
        rr = load(kind, "main")
        if not rr:
            continue
        for s, r in zip(seeds, rr):
            uh = r["U"].ravel()
            X = np.c_[np.ones(len(uh)), Rgt.ravel(), Ugt.ravel()]
            Xs = X.copy()
            Xs[:, 1:] = (X[:, 1:] - X[:, 1:].mean(0)) / X[:, 1:].std(0)
            beta = np.linalg.lstsq(Xs, (uh - uh.mean()) / uh.std(), rcond=None)[0]
            regs.append(dict(model=kind, seed=s, beta_R=float(beta[1]), beta_U=float(beta[2])))
    pd.DataFrame(regs).to_csv(os.path.join(a.out, "exploratory_U_regression.csv"), index=False)
    # downstream proxy: plan-selection regret (collision within 5 px of the agent at h = H)
    dn = []
    H = cfg["H"]
    ag_end = cf["truth"][:, 1:, 0, -1, 0]  # (S,8,2)
    true_col = (np.linalg.norm(cf["truth"][:, 1:, :, -1, 1:] - ag_end[:, :, None, None], axis=-1) < 5.0).any(-1).mean(2)  # (S,8)
    for kind in cfg["models_main"] + ["gtmlp"]:
        vals = []
        for s in seeds:
            p = os.path.join(a.out, "runs", f"{kind}_main_seed{s}.npz")
            if not os.path.exists(p):
                continue
            x = np.load(p)["pred"][:, 1:, :, -1, 1:]  # (S,8,M,6,2)
            col = (np.linalg.norm(x - ag_end[:, :, None, None], axis=-1) < 5.0).any(-1).mean(2)
            ch = col.argmin(1)
            vals.append(float((true_col[np.arange(S), ch] - true_col.min(1)).mean()))
        if vals:
            dn.append(dict(model=kind, regret=np.mean(vals), per_seed=str([round(v, 4) for v in vals])))
    rnd = (true_col.mean(1) - true_col.min(1)).mean()
    pd.DataFrame(dn + [dict(model="random plan", regret=float(rnd))]).to_csv(os.path.join(a.out, "exploratory_plan_selection.csv"), index=False)
    # r_i, gamma, gradient norm by category (exploratory)
    z = np.load(os.path.join(a.data, "main.npz"))
    te_c = z["cat"][int(len(z["cat"]) * 0.9) :]
    rows = []
    for kind, key in (("rf", "r"), ("rf", "gamma"), ("cfa", "gradnorm"), ("cf", "gradnorm"), ("lewm", "gradnorm")):
        vs = [np.load(os.path.join(a.out, "runs", f"{kind}_main_seed{s}.npz"))[key] for s in seeds if os.path.exists(os.path.join(a.out, "runs", f"{kind}_main_seed{s}.npz"))]
        if vs:
            v = np.mean(vs, 0)
            rows.append(dict(model=kind, score=key, **{n: float(v[te_c == i].mean()) for i, n in enumerate(E.CATS)}))
    pd.DataFrame(rows).to_csv(os.path.join(a.out, "exploratory_scores_by_category.csv"), index=False)
    print("analysis done")


if __name__ == "__main__":
    main()
