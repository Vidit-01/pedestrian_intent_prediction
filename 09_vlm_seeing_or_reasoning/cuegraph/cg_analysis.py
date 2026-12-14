"""CueGraph pilot analysis (prereg_cuegraph_pilot.md §3-§4). Reads cache/preds*.npz; writes results_pilot.json and figures.
Usage: python cuegraph/cg_analysis.py [--select-only]   (--select-only prints the val-selected lambda and reads no test number)"""
import json, os, sys
import numpy as np, pandas as pd
from scipy.stats import rankdata, spearmanr
from sklearn.ensemble import GradientBoostingRegressor

H = os.path.dirname(os.path.abspath(__file__)); P = os.path.dirname(H); C = os.path.join(H, "cache")
sys.path.insert(0, os.path.join(P, "seeing_or_reasoning", "src"))
Dz = np.load(os.path.join(C, "cg_data.npz"))
SPL = ["train", "val", "test", "pm", "jaad"]
D = {sp: {k.split("__")[1]: Dz[k] for k in Dz.files if k.startswith(sp + "__")} for sp in SPL}
R = dict(np.load(os.path.join(C, "preds.npz")))
if os.path.exists(os.path.join(C, "preds_variants.npz")):
    R.update(dict(np.load(os.path.join(C, "preds_variants.npz"))))
sig = lambda z: 1 / (1 + np.exp(-np.asarray(z, float)))
B, SEED = 2000, 0
CONC = ["walking", "looking", "signal", "crosswalk", "intersection"]


def fast_auc(y, s):
    y = np.asarray(y); r = rankdata(s); n1 = y.sum(); n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0) if n1 and n0 else np.nan


def draws(clips):
    clips = np.asarray(clips); uc = np.unique(clips); mem = {c: np.flatnonzero(clips == c) for c in uc}
    rng = np.random.default_rng(SEED)
    return [np.concatenate([mem[c] for c in rng.choice(uc, len(uc))]) for _ in range(B)]


DR = {sp: draws(D[sp]["clip"]) for sp in ["test", "pm", "jaad"]}


def ci(sp, s):
    y = D[sp]["y"]; v = np.array([fast_auc(y[i], s[i]) for i in DR[sp]]); v = v[np.isfinite(v)]
    return dict(auc=float(fast_auc(y, s)), ci=[float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))])


def dci(sp, a, b):
    y = D[sp]["y"]; d = np.array([fast_auc(y[i], a[i]) - fast_auc(y[i], b[i]) for i in DR[sp]]); d = d[np.isfinite(d)]
    return dict(diff=float(fast_auc(y, a) - fast_auc(y, b)), ci=[float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
                p_one_sided=float((1 + (d <= 0).sum()) / (len(d) + 1)))


models = sorted({k.split("|")[0] for k in R})
P_ = {m: {sp: np.mean([sig(R[f"{m}|s{s}|{sp}"]) for s in range(5)], 0) for sp in SPL[1:]} for m in models}
for m in models:
    P_[m]["oof"] = np.mean([sig(R[f"{m}|s{s}|oof"]) for s in range(5)], 0)
val_auc = {m: float(fast_auc(D["val"]["y"], P_[m]["val"])) for m in models}
lams = [m for m in models if m.startswith("CG_lam")]
LSEL = max(lams, key=lambda m: val_auc[m]); lsel = float(LSEL.split("lam")[1])
print("val AUC:", {m: round(v, 4) for m, v in val_auc.items()}); print("SELECTED lambda_c =", lsel, "(", LSEL, ")")
if "--select-only" in sys.argv:
    sys.exit(0)

# ---------------- G6-LR (paper-1 fit) and references
from stageB import fit_G  # noqa: E402
g = fit_G(D["train"]["g6"].astype(float), D["train"]["y"])
for sp in SPL[1:]:
    P_.setdefault("G6_LR", {})[sp] = g.predict_proba(D[sp]["g6"].astype(float))[:, 1]
val_auc["G6_LR"] = float(fast_auc(D["val"]["y"], P_["G6_LR"]["val"]))
ref = pd.read_csv(os.path.join(P, "scr", "outputs", "predictions_pie_test.csv"), index_col=0).loc[D["test"]["peds"]]
assert (ref.label.values == D["test"]["y"]).all()
REF = {"SCR_probe_3B (ref)": ref.SCR_probe_3B.values, "R0_C2_3B (ref)": ref.R0_C2_3B.values}

edges = np.percentile(D["train"]["h_last"], [100 / 3, 200 / 3])
small = {sp: D[sp]["h_last"] <= edges[0] for sp in ["test", "pm"]}
T1 = {}
order = ["G6_LR", "G6_temporal", "ENC_MLP", "ENC_temporal", "G6ENC_temporal"] + lams + [m for m in models if m.startswith("CGconc") or m.startswith("CGresid") or m.startswith("CGbin") or m.startswith("CGfull")]
for m in order:
    seeds = [float(fast_auc(D["test"]["y"], R[f"{m}|s{s}|test"])) for s in range(5)] if m != "G6_LR" else [np.nan]
    T1[m] = dict(val=val_auc[m], test=ci("test", P_[m]["test"]), seed_mean=float(np.mean(seeds)), seed_sd=float(np.std(seeds)),
                 small_tercile=float(fast_auc(D["test"]["y"][small["test"]], P_[m]["test"][small["test"]])),
                 pm=ci("pm", P_[m]["pm"]), jaad=ci("jaad", P_[m]["jaad"]))
for n, s in REF.items():
    T1[n] = dict(test=ci("test", s), small_tercile=float(fast_auc(D["test"]["y"][small["test"]], s[small["test"]])))

E1 = dict(enc_minus_g6t=dci("test", P_["ENC_temporal"]["test"], P_["G6_temporal"]["test"]),
          g6enc_minus_g6t=dci("test", P_["G6ENC_temporal"]["test"], P_["G6_temporal"]["test"]),
          enc_minus_g6t_jaad=dci("jaad", P_["ENC_temporal"]["jaad"], P_["G6_temporal"]["jaad"]),
          g6enc_minus_g6t_pm=dci("pm", P_["G6ENC_temporal"]["pm"], P_["G6_temporal"]["pm"]))
E1["stop"] = bool(E1["enc_minus_g6t"]["ci"][1] <= 0)
E1["fused_disagrees"] = bool((E1["g6enc_minus_g6t"]["ci"][1] <= 0) != E1["stop"])
E2 = dict(selected=LSEL, cg_minus_g6enc=dci("test", P_[LSEL]["test"], P_["G6ENC_temporal"]["test"]),
          cg_minus_g6enc_jaad=dci("jaad", P_[LSEL]["jaad"], P_["G6ENC_temporal"]["jaad"]))
d = E2["cg_minus_g6enc"]; E2["concepts_interpretability_only"] = bool(d["ci"][0] <= 0 and d["diff"] <= 0.005)

# ---------------- Table 2: concept controls for each CG lambda
T2 = {}
for m in lams:
    base = [fast_auc(D["test"]["y"], R[f"{m}|s{s}|test"]) for s in range(5)]
    perm = [np.mean([fast_auc(D["test"]["y"], z) for z in R[f"{m}|s{s}|test_perm"]]) for s in range(5)]
    cauc = {}
    for sp, lab in (("test", D["test"]["C"]), ("jaad", D["jaad"]["C"])):
        cl = np.mean([R[f"{m}|s{s}|{sp}|conc"] for s in range(5)], 0)
        cauc[sp] = {c: float(fast_auc(lab[:, j], cl[:, j])) for j, c in enumerate(CONC)}
    T2[m] = dict(perm_drop=float(np.mean(base) - np.mean(perm)), perm_drop_sd=float(np.std(np.array(base) - np.array(perm))),
                 walk_int_dlogit=float(np.mean([R[f"{m}|s{s}|walk_int"].mean() for s in range(5)])),
                 walk_int_sd=float(np.std([R[f"{m}|s{s}|walk_int"].mean() for s in range(5)])), concept_auc=cauc,
                 test_auc=T1[m]["test"]["auc"], val_auc=val_auc[m])

# ---------------- Experiment 3: gates
cands = ["G6ENC_temporal", LSEL] + [m for m in models if m.startswith(("CGconc", "CGresid", "CGbin", "CGfull"))]
AB = max(cands, key=lambda m: val_auc[m])
ll = lambda p, y: -(y * np.log(np.clip(p, 1e-7, 1)) + (1 - y) * np.log(np.clip(1 - p, 1e-7, 1)))
ent = lambda p: -(p * np.log(np.clip(p, 1e-7, 1)) + (1 - p) * np.log(np.clip(1 - p, 1e-7, 1)))
yt = D["train"]["y"]; pA, pAB = P_["G6_temporal"]["oof"], P_[AB]["oof"]
dtr = ll(pA, yt) - ll(pAB, yt)
feat = lambda pa, gf: np.column_stack([pa, ent(pa), gf])
gbr = GradientBoostingRegressor(n_estimators=200, max_depth=2, learning_rate=0.05, subsample=0.8, random_state=0).fit(feat(pA, D["train"]["gf"]), dtr)
BUD = [0.1, 0.2, 0.3, 0.5, 1.0]


def ece(p, y, nb=10):
    b = np.minimum((p * nb).astype(int), nb - 1)
    return float(sum(abs(p[b == k].mean() - y[b == k].mean()) * (b == k).mean() for k in range(nb) if (b == k).any()))


def mix(pa, pab, score, b, tie=None):
    n = len(pa); k = int(round(b * n)); sel = np.zeros(n, bool)
    if k:
        sel[np.argsort(-score, kind="stable")[:k]] = True
    return np.where(sel, pab, pa)


def gate_eval(sp):
    y = D[sp]["y"]; pa, pab = P_["G6_temporal"][sp], P_[AB][sp]; gf = D[sp]["gf"]
    dl = ll(pa, y) - ll(pab, y)
    r_ent = rankdata(ent(pa)) / len(pa); r_sz = rankdata(-gf[:, 0]) / len(pa)
    S = {"entropy": ent(pa), "size": -gf[:, 0], "entropy_or_size": (r_ent + r_sz) / 2, "voi": gbr.predict(feat(pa, gf)), "oracle": dl}
    rng = np.random.default_rng(0); RS = [rng.random(len(pa)) for _ in range(200)]
    sm = D[sp]["h_last"] <= edges[0]
    out = dict(auc_A=float(fast_auc(y, pa)), auc_AB=float(fast_auc(y, pab)), stageAB=AB, gates={})
    for nm, s in list(S.items()) + [("random", None)]:
        rows = []
        for b in BUD:
            if s is None:
                ps = [mix(pa, pab, r, b) for r in RS]
                rows.append(dict(budget=b, auc=float(np.mean([fast_auc(y, p) for p in ps])), ll=float(np.mean([ll(p, y).mean() for p in ps])),
                                 brier=float(np.mean([((p - y) ** 2).mean() for p in ps])), small_auc=float(np.mean([fast_auc(y[sm], p[sm]) for p in ps]))))
            else:
                p = mix(pa, pab, s, b)
                rows.append(dict(budget=b, auc=float(fast_auc(y, p)), ll=float(ll(p, y).mean()), brier=float(((p - y) ** 2).mean()),
                                 ece=ece(p, y), small_auc=float(fast_auc(y[sm], p[sm]))))
        out["gates"][nm] = dict(rows=rows, spearman=(None if s is None else float(spearmanr(s, dl).correlation)))
    for nm in out["gates"]:
        for r, o in zip(out["gates"][nm]["rows"], out["gates"]["oracle"]["rows"]):
            r["regret"] = r["ll"] - o["ll"]
    gain = out["auc_AB"] - out["auc_A"]; out["gain_full"] = gain
    for nm in out["gates"]:
        for r in out["gates"][nm]["rows"]:
            r["retained"] = float((r["auc"] - out["auc_A"]) / gain) if gain else np.nan
    # paired bootstrap at 30 %: VoI vs entropy, VoI vs random (20 random draws per bootstrap)
    pv, pe = mix(pa, pab, S["voi"], 0.3), mix(pa, pab, S["entropy"], 0.3); pr = [mix(pa, pab, r, 0.3) for r in RS[:20]]
    dv_e, dv_r = [], []
    for i in DR[sp]:
        a = fast_auc(y[i], pv[i]); dv_e.append(a - fast_auc(y[i], pe[i])); dv_r.append(a - np.mean([fast_auc(y[i], q[i]) for q in pr]))
    q = lambda v: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]
    out["boot30"] = dict(voi_minus_entropy=q(dv_e), voi_minus_random=q(dv_r))
    return out


G = {sp: gate_eval(sp) for sp in ["test", "pm"]}
gt = G["test"]["gates"]; r30 = lambda nm: [r for r in gt[nm]["rows"] if r["budget"] == 0.3][0]
G1_drop = bool(r30("voi")["regret"] >= r30("random")["regret"])
keeps = any(r["retained"] >= 0.9 for r in gt["voi"]["rows"] if r["budget"] <= 0.3)
beats = r30("voi")["auc"] > r30("entropy")["auc"] and r30("voi")["auc"] > r30("random")["auc"]
G2_proceed = bool(keeps and beats and not E1["stop"])
DEC = dict(E1_stop=E1["stop"], E1_fused_disagrees=E1["fused_disagrees"], E2_concepts_interpretability_only=E2["concepts_interpretability_only"],
           G1_drop_adaptive=G1_drop, G2_proceed=G2_proceed, G2_parts=dict(voi_keeps_90pct_at_le30=bool(keeps), voi_beats_entropy_and_random_at30=bool(beats)),
           gain_full_test=G["test"]["gain_full"])
# ---------------- POST HOC (CG-05): AUC within ego-speed terciles of PIE test (speed used for stratifying only)
def vmean(f):
    S = {r["ped"]: r["v_mean"] for r in map(json.loads, open(f, encoding="utf-8"))}
    return S
vtr = vmean(os.path.join(P, "seeing_or_reasoning", "outputs", "samples_all", "samples_train_S1.jsonl"))
vte = vmean(os.path.join(P, "seeing_or_reasoning", "outputs", "samples_all", "samples_test_S1.jsonl"))
ved = np.percentile([vtr[p] for p in D["train"]["peds"]], [100 / 3, 200 / 3]); vt = np.array([vte[p] for p in D["test"]["peds"]])
vb = np.digitize(vt, ved)
POSTHOC = dict(note="POST HOC (CG-05), not pre-registered", speed_edges_train=ved.tolist(), strata={})
for k in range(3):
    m_ = vb == k; yk = D["test"]["y"][m_]
    POSTHOC["strata"][f"speed_tercile_{k}"] = dict(n=int(m_.sum()), pos=float(yk.mean()),
        **{nm: float(fast_auc(yk, P_[nm]["test"][m_])) for nm in ["G6_LR", "G6_temporal", "ENC_temporal", "G6ENC_temporal", LSEL, AB]})
json.dump(dict(lambda_selected=lsel, stageAB=AB, val_auc=val_auc, table1=T1, E1=E1, E2=E2, table2=T2, gates=G, decisions=DEC, posthoc_speed=POSTHOC,
               tercile_edges_train=edges.tolist(), gate_train_delta=dict(mean=float(dtr.mean()), frac_pos=float((dtr > 0).mean()))),
          open(os.path.join(H, "results_pilot.json"), "w"), indent=1, default=float)

# ---------------- figure: AUC and regret vs activated-track rate (PIE test)
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt  # noqa: E402
COL = {"voi": "#2a6fdb", "entropy": "#e07b39", "size": "#3aa370", "entropy_or_size": "#9b59b6", "random": "#8a8a8a", "oracle": "#222222"}
NAME = {"voi": "Learned VoI", "entropy": "Entropy", "size": "Size", "entropy_or_size": "Entropy ∪ size", "random": "Random", "oracle": "Oracle (bound)"}
fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
for nm in ["oracle", "voi", "entropy", "entropy_or_size", "size", "random"]:
    rows = gt[nm]["rows"]; x = [0] + [r["budget"] * 100 for r in rows]
    ax[0].plot(x, [G["test"]["auc_A"]] + [r["auc"] for r in rows], marker="o", ms=4, lw=2, color=COL[nm], label=NAME[nm], ls="--" if nm == "oracle" else "-")
    ax[1].plot([r["budget"] * 100 for r in rows], [r["regret"] for r in rows], marker="o", ms=4, lw=2, color=COL[nm], ls="--" if nm == "oracle" else "-")
ax[0].axhline(G["test"]["auc_A"], color="#bbbbbb", lw=1); ax[0].axhline(G["test"]["auc_AB"], color="#bbbbbb", lw=1)
ax[0].set(xlabel="Tracks sent to Stage B (%)", ylabel="PIE test AUC", title="AUC vs activated-track rate")
ax[1].set(xlabel="Tracks sent to Stage B (%)", ylabel="Log loss − oracle", title="Gate regret")
for a in ax:
    a.grid(alpha=0.25); a.spines[["top", "right"]].set_visible(False)
ax[0].legend(fontsize=7, frameon=False)
fig.suptitle(f"CueGraph pilot gate study (Stage A = G6-temporal, Stage AB = {AB})", fontsize=9)
fig.tight_layout(); fig.savefig(os.path.join(H, "fig1_gates.png"), dpi=160)
print(json.dumps(DEC, indent=1))
