"""Pilot gates G1-G5 on ReactGrid (pilot.md §3), computed from the per-run evaluation files."""
import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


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


def ci(d, a=0.05):
    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    return (float(np.quantile(d, a / 2)), float(np.quantile(d, 1 - a / 2))) if len(d) else (np.nan, np.nan)


def cluster_boot(groups, fn, n, seed=0):
    """Episode-clustered bootstrap (pilot unit of resampling: the episode)."""
    u, inv = np.unique(groups, return_inverse=True)
    mem = [np.where(inv == i)[0] for i in range(len(u))]
    rng = np.random.default_rng(seed)
    out = np.empty(n)
    for b in range(n):
        idx = np.concatenate([mem[i] for i in rng.integers(0, len(u), len(u))])
        try:
            out[b] = fn(idx)
        except Exception:
            out[b] = np.nan
    return out


def energy_distance(x, y):
    """x (M,2), y (M',2) samples."""
    xy = np.linalg.norm(x[:, None] - y[None], axis=-1).mean()
    xx = np.linalg.norm(x[:, None] - x[None], axis=-1).mean()
    yy = np.linalg.norm(y[:, None] - y[None], axis=-1).mean()
    return 2 * xy - xx - yy


def cf_errors(run, cf):
    """Per-state, per-class counterfactual error at h = 8. Exo/followers/avoiders: position error of the mean
    prediction against the logged-noise truth. Yielders: energy distance over 16 rollouts. nan where a class is absent."""
    truth = cf["truth"]  # (S,8,16,H,7,2)
    types = cf["types"]  # (S,6)
    pred_mean = run["cf_mean"]  # (S,8,H,7,2)
    samp = run["cf_samples"]  # (S,8,M,7,2)
    err = np.linalg.norm(pred_mean[:, :, -1, 1:] - truth[:, :, 0, -1, 1:], axis=-1)  # (S,8,6)
    for s in range(len(types)):
        for k in np.where(types[s] == 3)[0]:
            for j in range(8):
                err[s, j, k] = energy_distance(samp[s, j, :, k + 1], truth[s, j, :, -1, k + 1])
    per_state = err.mean(1)  # (S,6)
    out = {}
    for name, cls in (("exo", [0]), ("reactive", [1, 2, 3]), ("follower", [1]), ("avoider", [2]), ("yielder", [3])):
        mask = np.isin(types, cls)
        n = mask.sum(1).astype(float)
        n[n == 0] = np.nan
        out[name] = (per_state * mask).sum(1) / n
    return out


def nanmean(x, idx=None):
    return float(np.nanmean(x if idx is None else x[idx]))


class Results:
    def __init__(self, out, data_dir, cfg):
        self.out, self.data, self.cfg = out, data_dir, cfg
        self.nb = cfg["n_boot"]
        self.cf, self.err = {}, {}

    def load_cf(self, name):
        if name not in self.cf:
            self.cf[name] = dict(np.load(os.path.join(self.data, f"cf_{name}.npz")))
        return self.cf[name]

    def runs(self, kind, cond):
        res = []
        for s in self.cfg["seeds"]:
            p = os.path.join(self.out, "runs", f"{kind}_{cond}_seed{s}.npz")
            if os.path.exists(p):
                res.append(dict(np.load(p)))
        return res

    def errors(self, kind, cond):
        """Seed-averaged per-state errors. Sigma runs are scored on the common mixed set."""
        key = (kind, cond)
        if key not in self.err:
            ev = "mixed" if cond.startswith("mixed") else cond
            rr = self.runs(kind, cond)
            if not rr:
                self.err[key] = None
            else:
                es = [cf_errors(r, self.load_cf(ev)) for r in rr]
                self.err[key] = dict(n_seeds=len(rr), per={k: np.nanmean(np.stack([e[k] for e in es]), 0) for k in es[0]})
        return self.err[key]

    def eps(self, cond):
        return self.load_cf("mixed" if cond.startswith("mixed") else cond)["ep"]


def ratio_row(R, kind, cond):
    e = R.errors(kind, cond)
    if e is None:
        return None
    re, ex = e["per"]["reactive"], e["per"]["exo"]
    if not np.isfinite(re).any() or not np.isfinite(ex).any():
        ratio, lo, hi = np.nan, np.nan, np.nan
    else:
        ratio = nanmean(re) / nanmean(ex)
        lo, hi = ci(cluster_boot(R.eps(cond), lambda i: nanmean(re, i) / nanmean(ex, i), R.nb))
    return dict(model=kind, cond=cond, seeds=e["n_seeds"], reactive_err=np.nanmean(re), exo_err=np.nanmean(ex), follower_err=np.nanmean(e["per"]["follower"]),
                avoider_err=np.nanmean(e["per"]["avoider"]), yielder_err=np.nanmean(e["per"]["yielder"]), ratio=ratio, ci_lo=lo, ci_hi=hi)


def gate_g1(R, out):
    th = R.cfg["thresholds"]["G1"]
    rows = []
    for kind, cond in [("lewm", "mixed"), ("cf", "mixed"), ("oracle", "mixed"), ("rf", "mixed"), ("cfa", "mixed"), ("rf_exo", "mixed"), ("rf_shared", "mixed"), ("lewmg", "mixed"), ("cfg", "mixed"),
                       ("lewm", "all_exo"), ("cf", "all_exo"), ("rf", "all_exo"), ("lewm", "all_reactive"), ("cf", "all_reactive"), ("rf", "all_reactive")]:
        r = ratio_row(R, kind, cond)
        if r is not None:
            rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, "g1_error_ratio.csv"), index=False)
    res, ok = {}, True
    for k in ("lewm", "cf"):
        x = df[(df.model == k) & (df.cond == "mixed")] if len(df) else df
        if x.empty:
            ok = False
            res[k] = "missing"
            continue
        r = x.iloc[0]
        res[k] = dict(ratio=float(r.ratio), ci=(float(r.ci_lo), float(r.ci_hi)))
        ok = ok and r.ratio >= th["min_ratio"] and r.ci_lo > 1.0
    o = df[(df.model == "oracle") & (df.cond == "mixed")] if len(df) else df
    res["oracle_ratio"] = float(o.iloc[0].ratio) if len(o) else None
    return dict(pass_=bool(ok), **res), df


def _compare(R, a, b, cond, cls="reactive"):
    ea, eb = R.errors(a, cond), R.errors(b, cond)
    if ea is None or eb is None:
        return None
    x, y = ea["per"][cls], eb["per"][cls]
    if not np.isfinite(x).any():
        return None
    diff = cluster_boot(R.eps(cond), lambda i: nanmean(y, i) - nanmean(x, i), R.nb, 1)
    return dict(a=a, b=b, cond=cond, cls=cls, seeds_a=ea["n_seeds"], seeds_b=eb["n_seeds"], err_a=nanmean(x), err_b=nanmean(y), ratio_a_over_b=nanmean(x) / nanmean(y), diff_b_minus_a=nanmean(y) - nanmean(x), ci_lo=ci(diff)[0], ci_hi=ci(diff)[1])


def gate_g2(R, out):
    th = R.cfg["thresholds"]["G2"]
    df = pd.DataFrame([c for c in (_compare(R, "rf", "cfa", "mixed", cl) for cl in ("reactive", "exo", "follower", "avoider", "yielder")) if c])
    df.to_csv(os.path.join(out, "g2_vs_cfjepa_a.csv"), index=False)
    if df.empty:
        return dict(pass_=False, missing=True), df
    re, ex = df[df.cls == "reactive"].iloc[0], df[df.cls == "exo"].iloc[0]
    c1 = re.ratio_a_over_b <= th["max_ratio"] and re.ci_lo > 0
    c2 = ex.err_a <= ex.err_b * (1 + th["exo_tolerance"])
    return dict(pass_=bool(c1 and c2), reactive_ratio=float(re.ratio_a_over_b), reactive_ci=(float(re.ci_lo), float(re.ci_hi)), reactive_ok=bool(c1), exo_ok=bool(c2), exo_ratio=float(ex.ratio_a_over_b)), df


def gate_g3(R, out):
    th = R.cfg["thresholds"]["G3"]
    df = pd.DataFrame([c for c in (_compare(R, "rf", "rf_shared", "lookalike"), _compare(R, "rf", "rf_shared", "mixed")) if c])
    df.to_csv(os.path.join(out, "g3_lookalike.csv"), index=False)
    x = df[df.cond == "lookalike"] if len(df) else df
    if x.empty:
        return dict(pass_=False, missing=True), df
    r = x.iloc[0]
    return dict(pass_=bool(r.ratio_a_over_b <= th["max_ratio"] and r.ci_lo > 0), lookalike_ratio=float(r.ratio_a_over_b), ci=(float(r.ci_lo), float(r.ci_hi))), df


def _entity_arrays(R, scores_by_seed):
    """Per-seed entity scores -> flat arrays, reactive labels and episode groups on the mixed test episodes."""
    data = np.load(os.path.join(R.data, "mixed.npz"))
    types = data["types"][int(len(data["types"]) * 0.9) :]
    return [s.ravel() for s in scores_by_seed], (types != 0).ravel(), np.repeat(np.arange(len(types)), 6)


def gate_g4(R, out):
    th = R.cfg["thresholds"]["G4"]
    rf, cfa = R.runs("rf", "mixed"), R.runs("cfa", "mixed")
    if not rf:
        return dict(pass_=False, missing=True), pd.DataFrame(), pd.DataFrame()
    r_s, y, ep = _entity_arrays(R, [x["r"] for x in rf])
    g_s = _entity_arrays(R, [x["gamma"] for x in rf])[0]
    A = lambda sc, i: float(np.nanmean([auroc(y[i], s[i]) for s in sc]))
    all_i = np.arange(len(y))
    auc_r, auc_g = A(r_s, all_i), A(g_s, all_i)
    bo = cluster_boot(ep, lambda i: A(r_s, i), R.nb, 2)
    bg = cluster_boot(ep, lambda i: A(g_s, i), R.nb, 2)
    rows = [dict(score="r_i (JS)", auroc=auc_r, ci_lo=ci(bo)[0], ci_hi=ci(bo)[1], per_seed=str([round(auroc(y, s), 3) for s in r_s])),
            dict(score="gamma_i", auroc=auc_g, ci_lo=ci(bg)[0], ci_hi=ci(bg)[1], per_seed=str([round(auroc(y, s), 3) for s in g_s]))]
    cond_grad, diff_ci = False, (np.nan, np.nan)
    if cfa:
        grad_s = _entity_arrays(R, [x["gradnorm"] for x in cfa])[0]
        auc_grad = A(grad_s, all_i)
        diff_ci = ci(cluster_boot(ep, lambda i: A(r_s, i) - A(grad_s, i), R.nb, 3))
        rows.append(dict(score="CF-JEPA+a gradient norm", auroc=auc_grad, diff_rf_minus=auc_r - auc_grad, diff_ci_lo=diff_ci[0], diff_ci_hi=diff_ci[1], per_seed=str([round(auroc(y, s), 3) for s in grad_s])))
        cond_grad = auc_r > auc_grad and diff_ci[0] > 0
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, "g4_reactivity_auroc.csv"), index=False)
    kap = np.load(os.path.join(R.data, "graded.npz"))["kap"]
    sp_rows = []
    for name, key in (("r_i", "r_graded"), ("gamma_i", "gamma_graded")):
        vals = [float(spearmanr(kap.ravel(), x[key].ravel())[0]) for x in rf]
        sp_rows.append(dict(score=name, spearman_mean=float(np.mean(vals)), per_seed=str([round(v, 3) for v in vals])))
    sp = pd.DataFrame(sp_rows)
    sp.to_csv(os.path.join(out, "g4_spearman.csv"), index=False)
    ok = auc_r >= th["min_auroc"] and ci(bo)[0] > th["ci_lo"] and cond_grad
    return dict(pass_=bool(ok), auroc_r=auc_r, ci=ci(bo), auroc_gamma=auc_g, beats_gradnorm=bool(cond_grad), diff_ci=diff_ci, spearman=sp_rows[0]["spearman_mean"]), df, sp


def gate_g5(R, out):
    from sklearn.linear_model import Ridge

    th = R.cfg["thresholds"]["G5"]
    scores, rows, y, ep = {}, [], None, None
    for sig, cond in (("0.0", "mixed_s0"), ("0.1", "mixed_s01"), ("0.3", "mixed"), ("1.0", "mixed_s1")):
        rr = R.runs("rf", cond)
        if rr:
            s, y, ep = _entity_arrays(R, [x["r"] for x in rr])
            scores[sig] = s
    if len(scores) < 4:
        return dict(pass_=False, missing=True, have=list(scores)), pd.DataFrame(), pd.DataFrame()
    A = lambda sc, i: float(np.nanmean([auroc(y[i], s[i]) for s in sc]))
    all_i = np.arange(len(y))
    for sig, s in scores.items():
        lo, hi = ci(cluster_boot(ep, lambda i: A(s, i), R.nb, 4))
        rows.append(dict(sigma=sig, auroc=A(s, all_i), ci_lo=lo, ci_hi=hi))
    d03 = cluster_boot(ep, lambda i: A(scores["0.3"], i) - A(scores["0.0"], i), R.nb, 5)
    gap = A(scores["0.3"], all_i) - A(scores["0.0"], all_i)
    order, mono = ["0.0", "0.1", "0.3", "1.0"], True
    for a, b in zip(order[:-1], order[1:]):
        lo, hi = ci(cluster_boot(ep, lambda i: A(scores[b], i) - A(scores[a], i), R.nb, 6))
        rows.append(dict(sigma=f"{b} minus {a}", auroc=A(scores[b], all_i) - A(scores[a], all_i), ci_lo=lo, ci_hi=hi))
        mono = mono and hi >= 0  # non-decreasing within CI
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, "g5_sigma_sweep.csv"), index=False)
    data = np.load(os.path.join(R.data, "mixed.npz"))
    types = data["types"][int(len(data["types"]) * 0.9) :]
    leak = []
    for i, x in enumerate(R.runs("rf", "mixed")):
        q, a_ = x["leak_q"], x["leak_a"]  # (t,E,14,6,3), (t,E,14,2)
        mask = np.broadcast_to((types == 0)[None, :, None, :], q.shape[:-1])
        Q = q[mask]
        Ac = np.broadcast_to(a_[:, :, :, None, :], q.shape[:-1] + (2,))[mask]
        eid = np.broadcast_to(np.arange(q.shape[1])[None, :, None, None], q.shape[:-1])[mask]
        tr = eid < int(q.shape[1] * 0.7)
        p = Ridge(1.0).fit(Q[tr], Ac[tr]).predict(Q[~tr])
        leak.append(dict(seed=i, r2_exo_codes_to_action=float(1 - ((Ac[~tr] - p) ** 2).sum() / ((Ac[~tr] - Ac[~tr].mean(0)) ** 2).sum()), n=int(len(Q))))
    lk = pd.DataFrame(leak)
    lk.to_csv(os.path.join(out, "g5_leakage_probe.csv"), index=False)
    ok = gap >= th["min_gap"] and ci(d03)[0] > 0 and mono
    return dict(pass_=bool(ok), gap=gap, gap_ci=ci(d03), monotone=bool(mono), aurocs={r["sigma"]: r["auroc"] for r in rows if "minus" not in r["sigma"]}, leakage_r2=float(lk.r2_exo_codes_to_action.mean())), df, lk


def p0_sanity(data_dir, cf, cfg, out, dev="cuda:0"):
    """Ground-truth-state MLP world model with entity types: counterfactual error per class (checks the task and metric)."""
    import torch
    import torch.nn as nn

    z = np.load(os.path.join(data_dir, "mixed.npz"))
    pos, act = torch.from_numpy(z["pos"]).to(dev), torch.from_numpy(z["act"]).to(dev)
    types = torch.from_numpy(z["types"]).long().to(dev)
    E, T = pos.shape[:2]
    n_tr = int(0.8 * E)

    def feats(p, q, a, ty):
        rel = p[:, 1:] - p[:, :1]
        v = p[:, 1:] - q[:, 1:]
        ag_v = (p[:, :1] - q[:, :1]).expand(-1, 6, -1)
        return torch.cat([p[:, 1:] / 64, rel / 32, v / 2, ag_v / 2, a[:, None].expand(-1, 6, -1), nn.functional.one_hot(ty, 4).float()], -1)

    net = nn.Sequential(nn.Linear(14, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, 2)).to(dev)
    opt = torch.optim.AdamW(net.parameters(), 1e-3)
    g = torch.Generator(device=dev).manual_seed(0)
    for _ in range(cfg["p0_steps"]):
        ep = torch.randint(0, n_tr, (4096,), device=dev, generator=g)
        t = torch.randint(1, T - 1, (4096,), device=dev, generator=g)
        loss = ((net(feats(pos[ep, t], pos[ep, t - 1], act[ep, t], types[ep])) - (pos[ep, t + 1, 1:] - pos[ep, t, 1:])) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    te = int(0.9 * E)
    plans = torch.as_tensor(cf["plans"], device=dev)
    ep, t = torch.as_tensor(cf["ep"] + te, device=dev), torch.as_tensor(cf["t"], device=dev)
    ty = torch.as_tensor(cf["types"], device=dev).long()
    H = plans.shape[2]
    pred = np.empty((len(ep), 8, H, 7, 2), np.float32)
    with torch.no_grad():
        for j in range(8):
            p, q = pos[ep, t].clone(), pos[ep, t - 1].clone()
            for h in range(H):
                a = plans[:, j, h]
                nxt = p.clone()
                nxt[:, 1:] = p[:, 1:] + net(feats(p, q, a, ty))
                nxt[:, 0] = (p[:, 0] + a.clamp(-1, 1) * 2.0).clamp(3, 61)
                q, p = p, nxt
                pred[:, j, h] = p.cpu().numpy()
    e = cf_errors(dict(cf_mean=pred, cf_samples=pred[:, :, -1, None]), cf)
    stay = np.broadcast_to(pos[ep, t].cpu().numpy()[:, None, None], pred.shape).copy()
    ec = cf_errors(dict(cf_mean=stay, cf_samples=stay[:, :, -1, None]), cf)
    df = pd.DataFrame([dict(model="P0 GT-state MLP", **{k: nanmean(v) for k, v in e.items()}), dict(model="stay-put reference", **{k: nanmean(v) for k, v in ec.items()})])
    df.to_csv(os.path.join(out, "p0_sanity.csv"), index=False)
    return df
