"""Walk pilot Stage 4a (CPU only), exactly as stage4a_prereg.md (committed before this script was run).
Predicted walking through the text route: T-est picks each track's Stage 3 PT-walk / PT-stand score by a binary walking
estimate. Writes outputs/s4a/stage4a_result.json, oof_estimates.csv, dose_response.png."""
import glob, hashlib, json, os
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__)); P = os.path.dirname(HERE)
SOR, PRB = os.path.join(P, "seeing_or_reasoning"), os.path.join(P, "probe")
OUT = os.path.join(HERE, "outputs", "s4a"); os.makedirs(OUT, exist_ok=True)
B, SEED, DELTA = 2000, 0, 0.03
CGRID = np.logspace(-4, 2, 13)                                   # probe-study grid
FZP = json.load(open(os.path.join(PRB, "frozen_probe.json")))
LAYERS, VIEW = FZP["layers"], FZP["views"]
PW = FZP["selection"]["cues"]["walking"]["primary"]; assert (PW["loc"], PW["layer"], PW["fs"]) == ("Q", 27, "static")
G6 = FZP["box_baseline"]["G6"]

# ---------------- data
cues = pd.concat([pd.read_csv(os.path.join(SOR, f"cues_{sp}.csv")).assign(split=sp) for sp in ("train", "val")])
cues = cues.sort_values(["clip", "track_id"]).set_index("track_id")
fz = json.load(open(os.path.join(HERE, "frozen_walk_pilot.json")))
fold = json.load(open(os.path.join(HERE, fz["fold_file"])))["track_fold"]
cues["fold"] = [fold[t] for t in cues.index]
peds = list(cues.index); n = len(peds); assert n == 1082
y, walk, clip, F = (cues.label.values.astype(int), cues.walking.values.astype(int), cues["clip"].values, cues["fold"].values)

s3 = pd.DataFrame([json.loads(l) for f in glob.glob(os.path.join(HERE, "outputs", "s3", "**", "s3*_gpu*.jsonl"), recursive=True)
                   for l in open(f)])
fixed = set(s3[s3.ped.isin(set(s3[s3.nan].ped)) & ~s3.nan].ped)                # WP-18 rows replace the all-NaN ones
s3 = s3[~(s3.ped.isin(fixed) & s3.nan)]
assert len(s3) == 6492 and not s3.nan.any()
S = s3.pivot_table(index="ped", columns="cond", values="s", aggfunc="mean").loc[peds]
C0, PTW, PTS = S["P0"].values, S["PT-walk"].values, S["PT-stand"].values

nat = pd.concat([pd.read_parquet(f) for f in
                 [os.path.join(SOR, "outputs", f"KP{x}_qwen", f"scores_KP{x}_qwen.parquet") for x in "abcd"] +
                 [os.path.join(SOR, "outputs", "d3_qwen", "v1", "D3_qwen", "scores_D3_qwen.parquet")]]).set_index("key").s
v = VIEW["walking"]
s_nat = np.array([(nat[f"{p}|P|walking|{v}|YN"] + nat[f"{p}|P|walking|{v}|NY"]) / 2 for p in peds])


def load_q27(split, want):
    out = {}
    for f in sorted(glob.glob(os.path.join(PRB, "outputs", split, "features", "*.npz"))):
        z = np.load(f); ks = [str(k) for k in z["keys"]]
        idx = [i for i, k in enumerate(ks) if k in want]
        if idx:
            Q = z["Q"]
            for i in idx:
                out[ks[i]] = Q[i][LAYERS.index(27)].astype(np.float32).copy()
            del Q
    return out


kq = {p: f"{p}|PR|walking|{v}|YN" for p in peds}
Fq = {}
for sp in ("train", "val"):
    Fq.update(load_q27(sp, {kq[p] for p in peds if cues.loc[p, "split"] == sp}))
assert len(Fq) == n
Xq = np.stack([Fq[kq[p]] for p in peds]); Xb = cues[G6].values.astype(float)
assert np.isfinite(Xq).all() and np.isfinite(Xb).all()


# ---------------- cross-fitted estimators
def lr(C):
    return LogisticRegression(C=C, penalty="l2", solver="lbfgs", max_iter=5000, random_state=0)


def prep(Xtr, Xte, pca):
    sc = StandardScaler().fit(Xtr); a, b = sc.transform(Xtr), sc.transform(Xte)
    if pca:
        pc = PCA(n_components=min(256, a.shape[0] - 1, a.shape[1]), random_state=0).fit(a); a, b = pc.transform(a), pc.transform(b)
    return a, b


def fit_predict(X, ytr_idx, te_idx, target, pca):
    Xtr, ytr, gtr = X[ytr_idx], target[ytr_idx], clip[ytr_idx]
    curve = []
    for C in CGRID:
        aucs = []
        for itr, ite in GroupKFold(5).split(Xtr, ytr, gtr):
            a, b = prep(Xtr[itr], Xtr[ite], pca)
            aucs.append(roc_auc_score(ytr[ite], lr(C).fit(a, ytr[itr]).predict_proba(b)[:, 1]))
        curve.append(np.mean(aucs))
    C = float(CGRID[int(np.argmax(curve))])
    a, b = prep(Xtr, X[te_idx], pca)
    m = lr(C).fit(a, ytr)
    return m.predict_proba(b)[:, 1], m.predict_proba(a)[:, 1], C


def prev_threshold(score_tr, w_tr):
    """t such that the share of training scores above t equals the training walking prevalence."""
    return float(np.quantile(score_tr, 1 - w_tr.mean()))


cont = {k: np.full(n, np.nan) for k in ("native", "box", "probe")}
binv = {k: np.zeros(n, int) for k in ("native", "native_prev", "box", "probe", "box_05", "probe_05", "true")}
cont["native"] = s_nat; binv["native"] = (s_nat > 0).astype(int); binv["true"] = walk
meta = {"C": {"box": {}, "probe": {}}, "thr": {"native_prev": {}, "box": {}, "probe": {}}}
for k in range(5):
    tr, te = np.where(F != k)[0], np.where(F == k)[0]
    t = prev_threshold(s_nat[tr], walk[tr]); binv["native_prev"][te] = (s_nat[te] > t); meta["thr"]["native_prev"][k] = t
    for name, X, pca in (("box", Xb, False), ("probe", Xq, True)):
        pte, ptr, C = fit_predict(X, tr, te, walk, pca)
        cont[name][te] = pte; meta["C"][name][k] = C
        t = prev_threshold(ptr, walk[tr]); meta["thr"][name][k] = t
        binv[name][te] = (pte > t); binv[f"{name}_05"][te] = (pte > 0.5)
    print("fold", k, "done", {nm: meta["C"][nm][k] for nm in ("box", "probe")}, flush=True)
assert all(np.isfinite(c).all() for c in cont.values())

# late fusion: cross-fitted LR(C=1) on standardised [C0, w_hat]
T, FU = {}, {}
for e, w in binv.items():
    T[e] = np.where(w == 1, PTW, PTS)
    fu = np.zeros(n)
    for k in range(5):
        tr, te = np.where(F != k)[0], np.where(F == k)[0]
        Z = np.column_stack([C0, w]).astype(float); sc = StandardScaler().fit(Z[tr])
        fu[te] = LogisticRegression(C=1.0, max_iter=5000).fit(sc.transform(Z[tr]), y[tr]).predict_proba(sc.transform(Z[te]))[:, 1]
    FU[e] = fu
assert np.allclose(T["true"], np.where(walk == 1, PTW, PTS))

# ---------------- clip bootstrap
clips = np.array(sorted(set(clip))); cidx = {c: np.where(clip == c)[0] for c in clips}
rng = np.random.default_rng(SEED)
draws = [np.concatenate([cidx[c] for c in rng.choice(clips, len(clips), replace=True)]) for _ in range(B)]
A = lambda t, s, i=None: roc_auc_score(t if i is None else t[i], s if i is None else s[i])
ests = list(binv)
stat_fns = {"C0": lambda i: A(y, C0, i)}
for e in ests:
    stat_fns[f"T_{e}"] = (lambda e: lambda i: A(y, T[e], i))(e)
    stat_fns[f"label_{e}"] = (lambda e: lambda i: A(y, binv[e], i))(e)
    stat_fns[f"fusion_{e}"] = (lambda e: lambda i: A(y, FU[e], i))(e)
    if e != "true":
        stat_fns[f"wauc_bin_{e}"] = (lambda e: lambda i: A(walk, binv[e], i))(e)
for e in ("native", "box", "probe"):
    stat_fns[f"wauc_cont_{e}"] = (lambda e: lambda i: A(walk, cont[e], i))(e)
point = {k: f(None) for k, f in stat_fns.items()}
point["wauc_bin_true"] = 1.0
boot = {k: np.array([f(i) for i in draws]) for k, f in stat_fns.items()}
boot["wauc_bin_true"] = np.ones(B)
print("bootstrap done", flush=True)


def diff(a, b):
    d, db = point[a] - point[b], boot[a] - boot[b]
    return dict(diff=float(d), ci=[float(np.percentile(db, 2.5)), float(np.percentile(db, 97.5))],
                p_one_sided=float((1 + (db <= 0).sum()) / (B + 1)))


ci = lambda k: [float(np.percentile(boot[k], 2.5)), float(np.percentile(boot[k], 97.5))]
rows = {}
for e in ests:
    r = dict(walk_auc_binary=point[f"wauc_bin_{e}"], walk_auc_binary_ci=ci(f"wauc_bin_{e}"),
             walk_rate=float(binv[e].mean()), T_auc=point[f"T_{e}"], T_auc_ci=ci(f"T_{e}"),
             T_minus_C0=diff(f"T_{e}", "C0"), label_only_auc=point[f"label_{e}"], label_only_ci=ci(f"label_{e}"),
             fusion_auc=point[f"fusion_{e}"], fusion_ci=ci(f"fusion_{e}"), T_minus_fusion=diff(f"T_{e}", f"fusion_{e}"),
             T_minus_label_only_NOT_PREREG=diff(f"T_{e}", f"label_{e}"))   # WP-21: descriptive
    if f"wauc_cont_{e}" in point:
        r["walk_auc_continuous"] = point[f"wauc_cont_{e}"]
    rows[e] = r

# ---------------- dose-response over the 5 primary estimators
PRIM = ["native", "native_prev", "box", "probe", "true"]
x = np.array([point[f"wauc_bin_{e}"] for e in PRIM]); yv = np.array([point[f"T_{e}"] - point["C0"] for e in PRIM])
slope, icpt = np.polyfit(x, yv, 1)
bs = np.array([np.polyfit([boot[f"wauc_bin_{e}"][b] for e in PRIM], [boot[f"T_{e}"][b] - boot["C0"][b] for e in PRIM], 1)[0]
               for b in range(B)])
rho = round(float(spearmanr(x, yv).correlation), 10)                # WP-21: exact 0.9 (one swap in 5) must meet ">= 0.9"
xstar = float((DELTA - icpt) / slope) if slope > 0 else None
best_nonoracle = float(max(x[:-1]))
dose = dict(points={e: dict(x=float(a), y=float(b)) for e, a, b in zip(PRIM, x, yv)}, spearman=rho, slope=float(slope),
            slope_ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], intercept=float(icpt), x_star=xstar,
            best_nonoracle_walk_auc=best_nonoracle, reach_limit=min(0.95, best_nonoracle + 0.10))

# ---------------- pre-registered reading
tp = rows["probe"]["T_minus_C0"]
steady = rho >= 0.9 and dose["slope_ci"][0] > 0
worth = bool(steady and xstar is not None and xstar <= dose["reach_limit"])


def vs_fusion(d):
    lo, hi = d["ci"]
    if -DELTA <= lo and hi <= DELTA:
        return "equivalent to late fusion (CI inside ±δ)"
    if lo > 0:
        return "text better than fusion"
    if hi < 0:
        return "text worse than fusion"
    return "unresolved at δ"


reading = dict(
    repair_with_predicted_walking=bool(tp["ci"][0] > 0),
    probe_not_good_enough=bool(tp["ci"][0] <= 0 <= tp["ci"][1]),
    steady_rise=bool(steady), stage4_worth_it=worth,
    text_vs_fusion={e: vs_fusion(rows[e]["T_minus_fusion"]) for e in ests})

strat = {f"C0_crossing_auc_within_walking{w}": float(roc_auc_score(y[walk == w], C0[walk == w])) for w in (0, 1)}
strat["C0_walking_auc"] = float(roc_auc_score(walk, C0))
res = dict(diagnostics_NOT_PREREG=strat, n=n, n_clips=len(clips), C0_auc=point["C0"], C0_ci=ci("C0"), rows=rows, dose_response=dose, reading=reading,
           meta=meta, script_sha256=hashlib.sha256(open(__file__, "rb").read()).hexdigest(),
           prereg_sha256=hashlib.sha256(open(os.path.join(HERE, "stage4a_prereg.md"), "rb").read()).hexdigest())
json.dump(res, open(os.path.join(OUT, "stage4a_result.json"), "w"), indent=1)
pd.DataFrame(dict(ped=peds, clip=clip, fold=F, label=y, walking=walk, C0=C0, PT_walk=PTW, PT_stand=PTS,
                  **{f"cont_{k}": v for k, v in cont.items()}, **{f"w_{k}": v for k, v in binv.items()},
                  **{f"fusion_{k}": v for k, v in FU.items()})).to_csv(os.path.join(OUT, "oof_estimates.csv"), index=False)

print(f"C0 {point['C0']:.3f}")
for e in ests:
    r = rows[e]
    print(f"{e:12s} wAUCbin {r['walk_auc_binary']:.3f} rate {r['walk_rate']:.2f} | T {r['T_auc']:.3f} "
          f"T-C0 {r['T_minus_C0']['diff']:+.3f} [{r['T_minus_C0']['ci'][0]:+.3f},{r['T_minus_C0']['ci'][1]:+.3f}] "
          f"| label {r['label_only_auc']:.3f} | fusion {r['fusion_auc']:.3f} T-fus {r['T_minus_fusion']['diff']:+.3f} "
          f"[{r['T_minus_fusion']['ci'][0]:+.3f},{r['T_minus_fusion']['ci'][1]:+.3f}] | T-label {r['T_minus_label_only_NOT_PREREG']['diff']:+.3f} "
          f"[{r['T_minus_label_only_NOT_PREREG']['ci'][0]:+.3f},{r['T_minus_label_only_NOT_PREREG']['ci'][1]:+.3f}]")
print(json.dumps(dose, indent=1)); print(json.dumps(reading, indent=1))

# ---------------- dose-response figure
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
NAMES = {"native": "native (s > 0)", "native_prev": "native, prevalence threshold", "box": "box motion (G6)",
         "probe": "hidden-state probe (Q L27)", "true": "annotation (T1)"}
fig, ax = plt.subplots(figsize=(6.4, 4.4), dpi=150)
xs = np.linspace(0.6, 1.0, 50)
ax.plot(xs, icpt + slope * xs, color="#9aa0a6", lw=1, zorder=1, label=f"least-squares line (slope {slope:.2f})")
ax.axhline(DELTA, color="#c5221f", lw=0.8, ls="--", zorder=1, label=f"δ = {DELTA}")
ax.axhline(0, color="#3c4043", lw=0.6, zorder=1)
for e in PRIM:
    r = rows[e]; xv, yv_ = r["walk_auc_binary"], r["T_minus_C0"]["diff"]
    xe = np.abs(np.array([r["walk_auc_binary_ci"]]).T - xv) if e != "true" else None
    ye = np.abs(np.array([r["T_minus_C0"]["ci"]]).T - yv_)
    ax.errorbar(xv, yv_, xerr=xe, yerr=ye, fmt="o", color="#1a73e8", ecolor="#8ab4f8", capsize=2, ms=5, zorder=3)
    ax.annotate(NAMES[e], (xv, yv_), textcoords="offset points", xytext=(6, -10 if e == "probe" else 6), fontsize=7.5, color="#3c4043")
ax.set_xlabel("Walking AUC of the binary estimate (vs annotation)")
ax.set_ylabel("Crossing AUC gain over C0 (text route)")
ax.set_title("PIE train + val, 1,082 tracks; 95% clip-bootstrap CIs", fontsize=9)
ax.legend(fontsize=7.5, loc="upper left", frameon=False)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "dose_response.png")); print("figure saved")
