"""P3: metrics, pedestrian-clustered bootstrap, gates G1-G4."""
import numpy as np, pandas as pd, os, json, torch, itertools
from common import *

PRED = os.path.join(WORK, "preds"); OUT = os.path.join(ROOT, "results")
cfg = load_cfg(); B = 1000
rng = np.random.RandomState(123)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEEDS = [0, 1, 2]
T2S, T3S, T4S = 10, 15, 20


# ---------------------------------------------------------------- IPCW utilities
def pge(T, delta, c):
    """P(follow-up covers x bins) = prod_{v<x}(1-hc[v]); hc from weighted KM of censoring."""
    atr = np.bincount(T, weights=c, minlength=H + 2)[::-1].cumsum()[::-1]
    dc = np.bincount(T[delta == 0], weights=c[delta == 0], minlength=H + 2)
    hc = np.where(atr > 0, dc / np.maximum(atr, 1e-12), 0)
    return np.concatenate([[1.0], np.cumprod(1 - hc)])


def status(T, delta, c, t, both=True):
    P = pge(T, delta, c)
    case = (delta == 1) & (T <= t)
    free = (T > t) | ((delta == 0) & (T == t))
    comp = (delta == 2) & (T <= t)
    w = c * np.where(case, 1 / P[T], np.where(free, 1 / P[t], np.where(comp, 1 / P[T], 0.0)))
    ctrl = free | comp if both else free
    return case, ctrl, comp, free, w


def wauc(score, case, ctrl, w):
    m = case | ctrl
    s, cs, cc, ww = score[m], case[m], ctrl[m], w[m]
    if ww[cs].sum() <= 0 or ww[cc].sum() <= 0:
        return np.nan
    u, inv = np.unique(s, return_inverse=True)
    wc = np.bincount(inv, weights=ww * cc, minlength=len(u)); wk = np.bincount(inv, weights=ww * cs, minlength=len(u))
    below = np.cumsum(wc) - wc
    return float((wk * (below + 0.5 * wc)).sum() / (wk.sum() * wc.sum()))


def ipcw_auc(score, T, delta, c, t, both=True):
    case, ctrl, _, _, w = status(T, delta, c, t, both)
    return wauc(score, case, ctrl, w)


def brier(F, T, delta, c, t):
    case, _, comp, free, w = status(T, delta, c, t)
    return float((w * ((case.astype(float) - F) ** 2)).sum() / c.sum())


def phase_auc(sp, rp, cp, sn, rn, cn, edges, rmin):
    bp = np.digitize(rp, edges); bn = np.digitize(rn, edges)
    keep_n = rn >= rmin
    nb = len(edges) + 1
    Wp = np.bincount(bp, weights=cp, minlength=nb); Wn = np.bincount(bn[keep_n], weights=cn[keep_n], minlength=nb)
    ok = (Wp > 0) & (Wn > 0)
    pm = ok[bp]; nm = keep_n & ok[bn]
    wn = cn[nm] * (Wp[bn[nm]] / Wn[bn[nm]])
    s = np.concatenate([sp[pm], sn[nm]]); y = np.concatenate([np.ones(pm.sum(), bool), np.zeros(nm.sum(), bool)])
    w = np.concatenate([cp[pm], wn])
    return wauc(s, y, ~y, w), float(1 - cp[pm].sum() / max(cp.sum(), 1e-9))


# ---------------------------------------------------------------- load PIE test data
m = pd.read_parquet(os.path.join(ROOT, "pp_pie.parquet")); mw = pd.read_parquet(os.path.join(ROOT, "windows_pie.parquet"))
lm = m[m.split == "test"].reset_index(drop=True)
std = mw[(mw.split == "test") & (mw.kind == "std")].reset_index(drop=True); pool = mw[(mw.split == "test") & (mw.kind == "pool")].reset_index(drop=True)
trpos_r = mw[(mw.split == "train") & (mw.kind == "std") & (mw.y == 1)].r.values
edges = np.quantile(trpos_r, np.linspace(0.1, 0.9, 9)); rmin = trpos_r.min()
peds = sorted(set(lm.key) | set(std.key) | set(pool.key)); pidx = {k: i for i, k in enumerate(peds)}; P = len(peds)
Cmat = np.stack([np.bincount(rng.randint(0, P, P), minlength=P) for _ in range(B)]).astype(float)   # B x P
Cmat = np.vstack([np.ones((1, P)), Cmat])   # row 0 = point estimate
ilm = lm.key.map(pidx).values; istd = std.key.map(pidx).values; ipool = pool.key.map(pidx).values
T_lm, d_lm = lm["T"].values, lm.delta.values
y_std = std.y.values.astype(bool)
print("PIE test: landmarks", len(lm), "std windows", len(std), "pool", len(pool), "peds", P, flush=True)


def load(head, enc, fs, seed):
    return np.load(os.path.join(PRED, f"pie_{head}_{enc}_{fs}_s{seed}.npz"))


def score_of(z, head, key, t=None):
    if head in ("bstd", "blm", "blm2"):
        return z[key + "_p"]
    return z[key + "_F1"][:, (t or H) - 1]


def metrics_point(head, enc, fs, seed):
    z = load(head, enc, fs, seed); c = np.ones(len(lm)); r = {}
    r["auc_std"] = wauc(score_of(z, head, "std"), y_std, ~y_std, np.ones(len(std)))
    r["auc_phase"], r["phase_pos_dropped"] = phase_auc(score_of(z, head, "std")[y_std], std.r.values[y_std], np.ones(y_std.sum()),
                                                      score_of(z, head, "pool"), pool.r.values, np.ones(len(pool)), edges, rmin)
    t_ = T2S
    sc2 = score_of(z, head, "lm", T2S if head not in ("bstd", "blm", "blm2") else None)
    r["auc_lm2s"] = ipcw_auc(sc2, T_lm, d_lm, c, T2S)
    r["auc_lm2s_freectrl"] = ipcw_auc(sc2, T_lm, d_lm, c, T2S, both=False)
    sc4 = score_of(z, head, "lm", T4S if head not in ("bstd", "blm", "blm2") else None)
    r["auc_lm4s"] = ipcw_auc(sc4, T_lm, d_lm, c, T4S)
    r["brier_4s"] = brier(sc4, T_lm, d_lm, c, T4S)
    r["brier_2s"] = brier(sc2, T_lm, d_lm, c, T2S)
    if head not in ("bstd", "blm", "blm2"):
        F = z["lm_F1"]; r["ibs_3s"] = float(np.mean([brier(F[:, t - 1], T_lm, d_lm, c, t) for t in range(1, T3S + 1)]))
    return r


rows = []
for head in ["bstd", "blm", "blm2", "scens", "cr"]:
    for enc in ["LR", "GRU"]:
        for fs in ["F0", "F1", "F2"]:
            rs = [metrics_point(head, enc, fs, s) for s in SEEDS]
            row = dict(head=head, enc=enc, fs=fs)
            for k in rs[0]:
                row[k] = np.mean([x[k] for x in rs]); row[k + "_sd"] = np.std([x[k] for x in rs])
            rows.append(row)
allm = pd.DataFrame(rows); allm.to_csv(os.path.join(OUT, "pie_all_models.csv"), index=False)
print(allm[["head", "enc", "fs", "auc_std", "auc_phase", "auc_lm2s", "auc_lm4s", "brier_4s", "ibs_3s"]].round(4).to_string(), flush=True)


# ---------------------------------------------------------------- bootstrap helpers
def boot(fn):
    """fn(cl, cstd, cpool) -> value; evaluated on point estimate and B resamples. returns (est, lo, hi, arr)."""
    vals = []
    for b in range(B + 1):
        c = Cmat[b]; vals.append(fn(c[ilm], c[istd], c[ipool]))
    v = np.array(vals); return v[0], np.nanpercentile(v[1:], 2.5), np.nanpercentile(v[1:], 97.5), v[1:]


def seedmean(fn_seed):
    return lambda cl, cs, cp: np.nanmean([fn_seed(s, cl, cs, cp) for s in SEEDS])


def fmt(x):
    return f"{x[0]:.3f} [{x[1]:.3f}, {x[2]:.3f}]"


Z = {}
def Zget(head, enc, fs):
    if (head, enc, fs) not in Z:
        Z[(head, enc, fs)] = [load(head, enc, fs, s) for s in SEEDS]
    return Z[(head, enc, fs)]


def f_auc_std(head, enc, fs):
    zs = Zget(head, enc, fs)
    return lambda s, cl, cs, cp: wauc(score_of(zs[s], head, "std"), y_std, ~y_std, cs)


def f_auc_phase(head, enc, fs):
    zs = Zget(head, enc, fs)
    return lambda s, cl, cs, cp: phase_auc(score_of(zs[s], head, "std")[y_std], std.r.values[y_std], cs[y_std], score_of(zs[s], head, "pool"), pool.r.values, cp, edges, rmin)[0]


def f_auc_lm(head, enc, fs, t=T2S):
    zs = Zget(head, enc, fs); tt = None if head in ("bstd", "blm", "blm2") else t
    return lambda s, cl, cs, cp: ipcw_auc(score_of(zs[s], head, "lm", tt), T_lm, d_lm, cl, t)


def f_brier(head, enc, fs, t=T4S):
    zs = Zget(head, enc, fs); tt = None if head in ("bstd", "blm", "blm2") else t
    return lambda s, cl, cs, cp: brier(score_of(zs[s], head, "lm", tt), T_lm, d_lm, cl, t)


G = {}
# ======================= G1
prim = ("GRU", "F2")
res = {}
res["a_F0_Bstd_AUCstd_GRU"] = boot(seedmean(f_auc_std("bstd", "GRU", "F0")))
res["a_F0_Bstd_AUCstd_LR"] = boot(seedmean(f_auc_std("bstd", "LR", "F0")))
res["Bstd_F2_GRU_AUCstd"] = boot(seedmean(f_auc_std("bstd", *prim)))
res["Bstd_F2_GRU_AUCphase"] = boot(seedmean(lambda s, cl, cs, cp: phase_auc(score_of(Zget("bstd", *prim)[s], "bstd", "std")[y_std], std.r.values[y_std], cs[y_std],
                                                                          score_of(Zget("bstd", *prim)[s], "bstd", "pool"), pool.r.values, cp, edges, rmin)[0]))
res["Bstd_F2_GRU_AUClm2s"] = boot(seedmean(f_auc_lm("bstd", *prim)))
a = res["Bstd_F2_GRU_AUCstd"][3] - res["Bstd_F2_GRU_AUClm2s"][3]
G1_drop_lm = (res["Bstd_F2_GRU_AUCstd"][0] - res["Bstd_F2_GRU_AUClm2s"][0], np.percentile(a, 2.5), np.percentile(a, 97.5))
a = res["Bstd_F2_GRU_AUCstd"][3] - res["Bstd_F2_GRU_AUCphase"][3]
G1_drop_ph = (res["Bstd_F2_GRU_AUCstd"][0] - res["Bstd_F2_GRU_AUCphase"][0], np.percentile(a, 2.5), np.percentile(a, 97.5))
g1 = dict(a_pass=bool(res["a_F0_Bstd_AUCstd_GRU"][0] >= cfg["gates"]["G1"]["a_F0_Bstd_AUC_Pstd_min"]),
          b_pass=bool(G1_drop_lm[0] >= cfg["gates"]["G1"]["b_drop_Pstd_to_Plm_min"] and G1_drop_lm[1] > 0))
g1["G1"] = g1["a_pass"] or g1["b_pass"]
pd.DataFrame([dict(name=k, est=v[0], lo=v[1], hi=v[2]) for k, v in res.items()] + [dict(name="drop_Pstd_to_Plm2s", est=G1_drop_lm[0], lo=G1_drop_lm[1], hi=G1_drop_lm[2]),
                                                                                   dict(name="drop_Pstd_to_Pphase", est=G1_drop_ph[0], lo=G1_drop_ph[1], hi=G1_drop_ph[2])]).to_csv(os.path.join(OUT, "g1_exposure.csv"), index=False)
print("G1", g1, {k: fmt(v) for k, v in res.items()}, G1_drop_lm, G1_drop_ph, flush=True)

# ======================= G2
g2r = {}
cr_std = boot(seedmean(f_auc_std("cr", *prim))); bs_std = res["Bstd_F2_GRU_AUCstd"]
dd = cr_std[3] - bs_std[3]; g2r["CR_minus_Bstd_AUCstd"] = (cr_std[0] - bs_std[0], np.percentile(dd, 2.5), np.percentile(dd, 97.5))
cr_lm = boot(seedmean(f_auc_lm("cr", *prim))); bl_lm = boot(seedmean(f_auc_lm("blm", *prim))); bl2_lm = boot(seedmean(f_auc_lm("blm2", *prim)))
dd = cr_lm[3] - bl_lm[3]; g2r["CR_minus_Blm_AUClm2s"] = (cr_lm[0] - bl_lm[0], np.percentile(dd, 2.5), np.percentile(dd, 97.5))
dd = cr_lm[3] - bl2_lm[3]; g2r["CR_minus_Blm2s_AUClm2s"] = (cr_lm[0] - bl2_lm[0], np.percentile(dd, 2.5), np.percentile(dd, 97.5))
cr_b4 = boot(seedmean(f_brier("cr", *prim, t=T4S))); bl_b4 = boot(seedmean(f_brier("blm", *prim, t=T4S)))
dd = cr_b4[3] - bl_b4[3]; g2r["CR_minus_Blm_Brier4s"] = (cr_b4[0] - bl_b4[0], np.percentile(dd, 2.5), np.percentile(dd, 97.5))
cr_b2 = boot(seedmean(f_brier("cr", *prim, t=T2S))); bl2_b2 = boot(seedmean(f_brier("blm2", *prim, t=T2S)))
dd = cr_b2[3] - bl2_b2[3]; g2r["CR_minus_Blm2s_Brier2s"] = (cr_b2[0] - bl2_b2[0], np.percentile(dd, 2.5), np.percentile(dd, 97.5))
cr_ph = boot(seedmean(f_auc_phase("cr", *prim))); dd = cr_ph[3] - res["Bstd_F2_GRU_AUCphase"][3]
g2r["CR_minus_Bstd_AUCphase"] = (cr_ph[0] - res["Bstd_F2_GRU_AUCphase"][0], np.percentile(dd, 2.5), np.percentile(dd, 97.5))
g2 = dict(noninferior=bool(g2r["CR_minus_Bstd_AUCstd"][0] >= -cfg["gates"]["G2"]["noninferior_margin_vs_Bstd_Pstd"]),
          gain_auc=bool(g2r["CR_minus_Blm_AUClm2s"][0] >= cfg["gates"]["G2"]["gain_vs_Blm_Plm_auc2s_min"] and g2r["CR_minus_Blm_AUClm2s"][1] > 0),
          brier_lower=bool(g2r["CR_minus_Blm_Brier4s"][2] < 0))
g2["G2"] = g2["noninferior"] and (g2["gain_auc"] or g2["brier_lower"])
pd.DataFrame([dict(name=k, est=v[0], lo=v[1], hi=v[2]) for k, v in g2r.items()] + [dict(name="CR_AUCstd", est=cr_std[0], lo=cr_std[1], hi=cr_std[2]),
              dict(name="CR_AUClm2s", est=cr_lm[0], lo=cr_lm[1], hi=cr_lm[2]), dict(name="Blm_AUClm2s", est=bl_lm[0], lo=bl_lm[1], hi=bl_lm[2]),
              dict(name="Blm2s_AUClm2s", est=bl2_lm[0], lo=bl2_lm[1], hi=bl2_lm[2])]).to_csv(os.path.join(OUT, "g2_formulation.csv"), index=False)
print("G2", g2, {k: fmt(v) for k, v in g2r.items()}, flush=True)

# ======================= G3: Wolbers-type concordance on GPU with multiplicity bootstrap
Tt = torch.tensor(T_lm, device=dev); dt_ = torch.tensor(d_lm, device=dev)
Cl = torch.tensor(Cmat[:, ilm].T, dtype=torch.float32, device=dev)   # N x (B+1)


def conc_boot(F_h, k):
    """F_h: (N,) risk for cause k at tau=H. returns (B+1,) concordance."""
    I = torch.where((dt_ == k) & (Tt <= H))[0]
    Ti = Tt[I][:, None]; Tj = Tt[None, :]; dj = dt_[None, :]
    comp = (Tj > Ti) | ((Tj == Ti) & (dj == 0)) | ((Tj <= Ti) & (dj > 0) & (dj != k))
    comp &= (I[:, None] != torch.arange(len(Tt), device=dev)[None, :])
    r = torch.tensor(F_h, device=dev, dtype=torch.float32)
    ri = r[I][:, None]; rj = r[None, :]
    conc = ((ri > rj).float() + 0.5 * (ri == rj).float()) * comp.float()
    ci = Cl[I]                                     # n_I x (B+1)
    num = (ci * (conc @ Cl)).sum(0); den = (ci * (comp.float() @ Cl)).sum(0)
    return (num / den).cpu().numpy()


g3 = {}
for enc in ["GRU", "LR"]:
    cc = {}
    for fs in ["F1", "F2"]:
        for k in (1, 2):
            cc[(fs, k)] = np.mean([conc_boot(Zget("cr", enc, fs)[s][("lm_F1" if k == 1 else "lm_F2")][:, H - 1], k) for s in range(len(SEEDS))], 0)
    for k in (1, 2):
        loss = cc[("F2", k)] - cc[("F1", k)]
        g3[(enc, k)] = dict(C_F1=cc[("F1", k)][0], C_F2=cc[("F2", k)][0], loss=loss[0], lo=np.percentile(loss[1:], 2.5), hi=np.percentile(loss[1:], 97.5),
                            C_F1_ci=(np.percentile(cc[("F1", k)][1:], 2.5), np.percentile(cc[("F1", k)][1:], 97.5)),
                            C_F2_ci=(np.percentile(cc[("F2", k)][1:], 2.5), np.percentile(cc[("F2", k)][1:], 97.5)))
    # ratio CI
    l1 = cc[("F2", 1)] - cc[("F1", 1)]; l2 = cc[("F2", 2)] - cc[("F1", 2)]
    g3[(enc, "diff_l2_minus_2l1")] = dict(est=(l2 - 2 * l1)[0], lo=np.percentile((l2 - 2 * l1)[1:], 2.5), hi=np.percentile((l2 - 2 * l1)[1:], 97.5))
l1, l2 = g3[("GRU", 1)]["loss"], g3[("GRU", 2)]["loss"]
g3_pass = bool(l2 > 0 and l2 >= cfg["gates"]["G3"]["cause2_loss_over_cause1_loss_min"] * max(l1, 0))
rowsg3 = [dict(enc=e, cause=k, **{kk: (str(vv) if isinstance(vv, tuple) else vv) for kk, vv in v.items()}) for (e, k), v in g3.items() if k in (1, 2)]
pd.DataFrame(rowsg3).to_csv(os.path.join(OUT, "g3_ego_by_cause.csv"), index=False)
print("G3", g3_pass, rowsg3, flush=True)

# ======================= G4 + JAAD checks
tr = load_tracks()
mj = pd.read_parquet(os.path.join(ROOT, "pp_jaad.parquet"))


def aj(T, delta, c, nb=T3S):
    S, F1, F2 = 1.0, 0.0, 0.0
    for u in range(1, nb + 1):
        n = c[T >= u].sum()
        if n <= 0:
            break
        d1 = c[(T == u) & (delta == 1)].sum(); d2 = c[(T == u) & (delta == 2)].sum()
        F1 += S * d1 / n; F2 += S * d2 / n; S *= 1 - (d1 + d2) / n
    return F1, F2


first = mj.sort_values("s_frame").groupby("key").head(1).reset_index(drop=True)
first["beh"] = first.key.str.endswith("b")
res4 = {}
for name, sub in [("all", first), ("beh_only", first[first.beh]), ("test_split", first[first.split == "test"])]:
    T_, d_ = sub["T"].values, sub.delta.values; n = len(sub)
    rg = np.random.RandomState(5); keys = np.arange(n)
    diffs = []; est = None
    for b in range(B + 1):
        c = np.ones(n) if b == 0 else np.bincount(rg.randint(0, n, n), minlength=n).astype(float)
        F1, F2 = aj(T_, d_, c); naive = c[(d_ == 1) & (T_ <= T3S)].sum() / c.sum()
        if b == 0:
            est = (F1, naive, F1 - naive, F2)
        else:
            diffs.append(F1 - naive)
    res4[name] = dict(n=n, AJ_CIF_cross_3s=est[0], naive_prop_3s=est[1], diff_pp=100 * est[2], lo_pp=100 * np.percentile(diffs, 2.5), hi_pp=100 * np.percentile(diffs, 97.5),
                      AJ_CIF_pass_3s=est[3], frac_censored_before_3s=float(((d_ == 0) & (T_ < T3S)).mean()))
g4 = res4["all"]; g4_pass = bool(g4["diff_pp"] >= cfg["gates"]["G4"]["jaad_cif_diff_pp_min"] and g4["lo_pp"] > 0)
pd.DataFrame(res4).T.to_csv(os.path.join(OUT, "g4_jaad_censoring.csv"))
print("G4", g4_pass, res4, flush=True)

# JAAD model checks (informational, E5-style)
lj = mj[mj.split == "test"].reset_index(drop=True); Tj, dj_ = lj["T"].values, lj.delta.values; cj = np.ones(len(lj))
rowsj = []
for head in ["cr", "naive", "blm"]:
    for enc in ["LR", "GRU"]:
        rr = []
        for s in SEEDS:
            z = np.load(os.path.join(PRED, f"jaad_{head}_{enc}_F1_s{s}.npz"))
            sc4 = z["lm_p"] if head == "blm" else z["lm_F1"][:, T4S - 1]; sc2 = z["lm_p"] if head == "blm" else z["lm_F1"][:, T2S - 1]
            case, ctrl, comp, free, w = status(Tj, dj_, cj, T4S); obs4 = (w * case).sum() / cj.sum()
            rr.append(dict(auc_2s=ipcw_auc(sc2, Tj, dj_, cj, T2S), brier_4s=brier(sc4, Tj, dj_, cj, T4S), mean_pred_4s=sc4.mean(), ipcw_observed_4s=obs4))
        rowsj.append(dict(head=head, enc=enc, **{k: np.mean([x[k] for x in rr]) for k in rr[0]}))
jm = pd.DataFrame(rowsj); jm.to_csv(os.path.join(OUT, "jaad_models.csv"), index=False); print(jm.round(4).to_string(), flush=True)

json.dump(dict(G1=g1, G2=g2, G3=dict(passed=g3_pass, loss_cause1=l1, loss_cause2=l2), G4=dict(passed=g4_pass, **g4)), open(os.path.join(OUT, "gates.json"), "w"), indent=1, default=float)
json.dump({"G1_drop_lm": G1_drop_lm, "G1_drop_phase": G1_drop_ph, "g1_res": {k: v[:3] for k, v in res.items()}, "g2r": g2r,
           "g3": {str(k): v for k, v in g3.items()}}, open(os.path.join(OUT, "p3_numbers.json"), "w"), indent=1, default=float)
print("DONE")
