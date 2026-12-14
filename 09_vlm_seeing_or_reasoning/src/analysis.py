"""Offline analysis for the PID-VLM pilot (pilot.md §5-§8). Runs locally on CPU.
Usage: python analysis.py --data <pie_val dir> --scores <scores_full.parquet> --out <dir> [--smoke_summary f.json]
"""
import argparse, json, os
from collections import Counter

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

B_PRIMARY = 2000
SEED = 0


# ---------------------------------------------------------------- data
def load_jsonl(p):
    return [json.loads(l) for l in open(p)]


def blr_features(r):
    b0, b1 = r["boxes"][0], r["boxes"][-1]
    cx = lambda b: (b[0] + b[2]) / 2
    h = lambda b: b[3] - b[1]
    return [r["v0"], r["v1"], r["v1"] - r["v0"], r["v_mean"],
            cx(b1), (b1[1] + b1[3]) / 2, b1[2] - b1[0], h(b1),
            cx(b1) - cx(b0), h(b1) - h(b0)]


def fit_blr(train, val):
    X = np.array([blr_features(r) for r in train]); y = np.array([r["label"] for r in train])
    Xv = np.array([blr_features(r) for r in val])
    gs = GridSearchCV(make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)),
                      {"logisticregression__C": np.logspace(-3, 2, 11)}, scoring="roc_auc",
                      cv=StratifiedKFold(5, shuffle=True, random_state=SEED))
    gs.fit(X, y)
    return gs.best_estimator_.decision_function(Xv), dict(C=float(gs.best_params_["logisticregression__C"]),
                                                         cv_auc=float(gs.best_score_), n_train=len(train),
                                                         train_pos=int(y.sum()))


# ---------------------------------------------------------------- AUC machinery
def auc(y, s):
    y, s = np.asarray(y), np.asarray(s)
    if y.min() == y.max():
        return np.nan
    return roc_auc_score(y, s)


def delong_paired(y, a, b):
    """DeLong (1988) test for two correlated AUCs. Returns (auc_a, auc_b, diff, se, p)."""
    y = np.asarray(y).astype(bool)
    def comps(s):
        pos, neg = s[y], s[~y]
        m, n = len(pos), len(neg)
        cmp = (pos[:, None] > neg[None, :]) + 0.5 * (pos[:, None] == neg[None, :])
        return cmp.mean(), cmp.mean(1), cmp.mean(0), m, n
    A, Va, Wa, m, n = comps(np.asarray(a, float)); B, Vb, Wb, _, _ = comps(np.asarray(b, float))
    S10 = np.cov(np.vstack([Va, Vb])); S01 = np.cov(np.vstack([Wa, Wb]))
    S = S10 / m + S01 / n
    var = S[0, 0] + S[1, 1] - 2 * S[0, 1]
    se = np.sqrt(max(var, 1e-12))
    z = (A - B) / se
    return A, B, A - B, se, 2 * stats.norm.sf(abs(z))


def delong_single_ci(y, a):
    y = np.asarray(y).astype(bool); a = np.asarray(a, float)
    pos, neg = a[y], a[~y]
    cmp = (pos[:, None] > neg[None, :]) + 0.5 * (pos[:, None] == neg[None, :])
    A = cmp.mean(); se = np.sqrt(np.var(cmp.mean(1), ddof=1) / len(pos) + np.var(cmp.mean(0), ddof=1) / len(neg))
    return A - 1.96 * se, A + 1.96 * se


def ci(v):
    v = np.asarray(v); v = v[~np.isnan(v)]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if len(v) else [np.nan, np.nan]


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--scores", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--smoke_summary")
    ap.add_argument("--full_summary")
    ap.add_argument("--label", default="Qwen2.5-VL-3B, 672 px")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    s1 = load_jsonl(os.path.join(a.data, "samples_val_S1.jsonl"))
    s2 = load_jsonl(os.path.join(a.data, "samples_val_S2.jsonl"))
    tr = load_jsonl(os.path.join(a.data, "samples_train_S1.jsonl"))
    setup = json.load(open(os.path.join(a.data, "setup_report.json")))
    df = pd.read_parquet(a.scores)
    R = {"label": a.label}

    # ---- per-track final scores
    per_off = df.groupby(["sample", "ped", "cond", "area_idx", "order"])["s"].first().unstack("order")
    per_off["s_final"] = (per_off["YN"] + per_off["NY"]) / 2
    per_off["order_effect"] = per_off["YN"] - per_off["NY"]
    tr_scores = per_off.groupby(["sample", "ped", "cond"]).agg(s=("s_final", "mean"),
                                                             order_effect=("order_effect", "mean"),
                                                             n_off=("s_final", "size")).reset_index()
    wide = tr_scores.pivot_table(index=["sample", "ped"], columns="cond", values="s")
    meta = {("S1", r["ped"]): r for r in s1}
    meta.update({("S2", r["ped"]): r for r in s2})

    T1 = pd.DataFrame([dict(ped=r["ped"], vid=f"{r['set']}/{r['video']}", y=r["label"], S3=r["S3"],
                            irrelevant=r["irrelevant"]) for r in s1]).set_index("ped")
    for c in ["C1", "C2", "C3", "C4", "C5", "C6"]:
        T1[c] = wide.loc["S1"][c].reindex(T1.index)
    T2 = pd.DataFrame([dict(ped=r["ped"], vid=f"{r['set']}/{r['video']}", y=r["label"]) for r in s2]).set_index("ped")
    for c in ["C7", "C8"]:
        T2[c] = wide.loc["S2"][c].reindex(T2.index)
    blr, blr_info = fit_blr(tr, s1)
    T1["BLR"] = blr
    R["blr"] = blr_info
    miss = {c: int(T1[c].isna().sum()) for c in ["C1", "C2", "C3", "C4", "C5", "C6"]}
    miss.update({c: int(T2[c].isna().sum()) for c in ["C7", "C8"]})
    R["missing_scores"] = miss
    T1 = T1.dropna(subset=["C1", "C2", "C3", "C4", "C5", "C6"]).reset_index()
    T2 = T2.dropna(subset=["C7", "C8"]).reset_index()
    T3 = T1[T1.S3 == 1].reset_index(drop=True)
    for name, T in (("S1", T1), ("S2", T2), ("S3", T3)):
        R[f"n_{name}"] = dict(n=len(T), pos=int(T.y.sum()), pos_rate=round(T.y.mean(), 4), clips=T.vid.nunique())

    # ---- point estimates + descriptive
    conds1 = ["C1", "C2", "C3", "C4", "C5", "C6", "BLR"]
    point = {c: auc(T1.y, T1[c]) for c in conds1}
    point.update({c: auc(T2.y, T2[c]) for c in ["C7", "C8"]})
    point["C1@S3"], point["C2@S3"] = auc(T3.y, T3.C1), auc(T3.y, T3.C2)

    def contrasts(A1, A2, A3):
        return {"A": A1["C3"] - A1["C1"], "B": A1["C6"] - A1["C5"], "V": A1["C2"] - A1["C4"],
                "G_S1": A1["C1"] - A1["C2"], "G_S2": A2["C7"] - A2["C8"], "G_S3": A3["C1"] - A3["C2"],
                "D": A1["BLR"] - A1["C1"]}
    pc = contrasts(point, point, {"C1": point["C1@S3"], "C2": point["C2@S3"]})
    R["auc_point"] = point
    R["contrasts_point"] = pc

    desc = {}
    for c in conds1[:-1] + ["C7", "C8"]:
        T = T2 if c in ("C7", "C8") else T1
        samp = "S2" if c in ("C7", "C8") else "S1"
        oe = tr_scores[(tr_scores["sample"] == samp) & (tr_scores.cond == c)]
        p = 1 / (1 + np.exp(-T[c].values))
        desc[c] = dict(sd_s=float(T[c].std()), mean_s=float(T[c].mean()), yes_rate=float((T[c] > 0).mean()),
                       mean_abs_order_effect=float(oe.order_effect.abs().mean()),
                       pr_auc=float(average_precision_score(T.y, T[c])),
                       brier=float(np.mean((p - T.y.values) ** 2)))
    desc["BLR"] = dict(pr_auc=float(average_precision_score(T1.y, T1.BLR)))
    R["descriptive"] = desc

    # ---- paired clip-cluster bootstrap (primary) and track-level bootstrap
    for level in ("cluster", "track"):
        allclips = sorted(set(T1.vid) | set(T2.vid))
        rng = np.random.default_rng(SEED)
        boot = {k: [] for k in list(pc) + conds1 + ["C7", "C8"]}
        g1 = T1.groupby("vid").indices; g2 = T2.groupby("vid").indices; g3 = T3.groupby("vid").indices
        for b in range(B_PRIMARY):
            if level == "cluster":
                pick = [allclips[i] for i in rng.integers(0, len(allclips), len(allclips))]
                i1 = np.concatenate([g1[c] for c in pick if c in g1])
                i2 = np.concatenate([g2[c] for c in pick if c in g2])
                i3 = np.concatenate([g3[c] for c in pick if c in g3] or [np.array([], int)])
            else:
                i1 = rng.integers(0, len(T1), len(T1)); i2 = rng.integers(0, len(T2), len(T2))
                i3 = rng.integers(0, len(T3), len(T3))
            A1 = {c: auc(T1.y.values[i1], T1[c].values[i1]) for c in conds1}
            A2 = {c: auc(T2.y.values[i2], T2[c].values[i2]) for c in ["C7", "C8"]}
            A3 = {c: auc(T3.y.values[i3], T3[c].values[i3]) if len(i3) else np.nan for c in ["C1", "C2"]}
            for k, v in contrasts(A1, A2, A3).items():
                boot[k].append(v)
            for c in conds1:
                boot[c].append(A1[c])
            for c in ("C7", "C8"):
                boot[c].append(A2[c])
        R[f"ci_{level}"] = {k: ci(v) for k, v in boot.items()}
        R[f"boot_nan_{level}"] = {k: int(np.isnan(v).sum()) for k, v in boot.items()}

    # ---- DeLong (track-level, paired)
    dl = {}
    for name, (T, x, yv) in {"A": (T1, "C3", "C1"), "B": (T1, "C6", "C5"), "V": (T1, "C2", "C4"),
                             "G_S1": (T1, "C1", "C2"), "G_S2": (T2, "C7", "C8"), "G_S3": (T3, "C1", "C2"),
                             "D": (T1, "BLR", "C1")}.items():
        _, _, d, se, p = delong_paired(T.y, T[x], T[yv])
        dl[name] = dict(diff=float(d), ci=[float(d - 1.96 * se), float(d + 1.96 * se)], p=float(p))
    dl["C1_auc_ci"] = list(map(float, delong_single_ci(T1.y, T1.C1)))
    R["delong"] = dl

    # ---- leave-one-clip-out jackknife range of the contrasts
    jk = {k: [] for k in pc}
    for c in sorted(set(T1.vid) | set(T2.vid)):
        t1, t2, t3 = T1[T1.vid != c], T2[T2.vid != c], T3[T3.vid != c]
        A1 = {k: auc(t1.y, t1[k]) for k in conds1}
        A2 = {k: auc(t2.y, t2[k]) for k in ["C7", "C8"]}
        A3 = {k: auc(t3.y, t3[k]) for k in ["C1", "C2"]}
        for k, v in contrasts(A1, A2, A3).items():
            jk[k].append(v)
    R["loco_range"] = {k: [float(np.nanmin(v)), float(np.nanmax(v))] for k, v in jk.items()}

    # ---- sensitivity: relevant pedestrians only (irrelevant excluded)
    Tr = T1[T1.irrelevant == 0]
    R["relevant_only"] = dict(n=len(Tr), pos=int(Tr.y.sum()),
                              auc={c: float(auc(Tr.y, Tr[c])) for c in conds1})

    # ---- gates
    c1 = point["C1"]; lo = R["ci_cluster"]["C1"][0]
    G1 = bool(c1 >= 0.60 and lo > 0.50)
    th = dict(A=-0.03, Bplus=0.03, V=0.05, Bminus=0.01, G=0.03)
    sig = {}
    sig["A"] = pc["A"] >= th["A"]
    sig["B+"] = pc["B"] >= th["Bplus"]
    sig["B-"] = pc["V"] >= th["V"] and pc["B"] <= th["Bminus"]
    sig["C"] = pc["G_S1"] >= th["G"] and (pc["G_S2"] <= pc["G_S1"] / 2 or pc["G_S3"] <= pc["G_S1"] / 2)
    sig["D"] = point["BLR"] >= c1
    border = {"G1_auc": abs(c1 - 0.60) <= 0.01, "A": abs(pc["A"] - th["A"]) <= 0.01,
              "B+": abs(pc["B"] - th["Bplus"]) <= 0.01, "B-_V": abs(pc["V"] - th["V"]) <= 0.01,
              "B-_B": abs(pc["B"] - th["Bminus"]) <= 0.01, "C_G_S1": abs(pc["G_S1"] - th["G"]) <= 0.01,
              "C_half_S2": abs(pc["G_S2"] - pc["G_S1"] / 2) <= 0.01, "C_half_S3": abs(pc["G_S3"] - pc["G_S1"] / 2) <= 0.01}
    n_story = int(sig["A"]) + int(sig["B+"] or sig["B-"]) + int(sig["C"])
    if not G1:
        decision = "NO-GO (G1 failed) - remediations (a) InternVL3-2B / (b) 896 px are allowed before final NO-GO"
    elif n_story >= 2:
        decision = "GO"
    elif n_story == 1:
        decision = "CONDITIONAL GO"
    else:
        decision = "NO-GO (no signal among A, B+/B-, C)"
    R["gates"] = dict(G1=G1, G1_auc=c1, G1_ci_lo_cluster=lo, signals={k: bool(v) for k, v in sig.items()},
                      n_story_signals=n_story, borderline={k: bool(v) for k, v in border.items()},
                      decision_provisional=decision)
    if a.smoke_summary:
        R["g0_smoke"] = json.load(open(a.smoke_summary))
    if a.full_summary:
        R["g0_full"] = json.load(open(a.full_summary))
    R["setup"] = {k: setup[k] for k in setup if k not in ("sha256",)}
    json.dump(R, open(os.path.join(a.out, "pilot_results.json"), "w"), indent=1, default=float)
    T1.to_csv(os.path.join(a.out, "track_scores_S1.csv"), index=False)
    T2.to_csv(os.path.join(a.out, "track_scores_S2.csv"), index=False)
    reliability(T1, a.out)
    print(json.dumps({k: R[k] for k in ("n_S1", "n_S2", "n_S3", "auc_point", "contrasts_point", "gates")},
                     indent=1, default=float))


def reliability(T, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(8, 4))
    for ax, c in zip(axs, ("C1", "C3")):
        p = 1 / (1 + np.exp(-T[c].values)); y = T.y.values
        bins = np.linspace(0, 1, 11); k = np.clip(np.digitize(p, bins) - 1, 0, 9)
        xs = [p[k == i].mean() for i in range(10) if (k == i).any()]
        ys = [y[k == i].mean() for i in range(10) if (k == i).any()]
        ns = [(k == i).sum() for i in range(10) if (k == i).any()]
        ax.plot([0, 1], [0, 1], ls="--", c="gray", lw=1)
        ax.plot(xs, ys, marker="o")
        for x_, y_, n_ in zip(xs, ys, ns):
            ax.annotate(str(n_), (x_, y_), fontsize=7)
        ax.set_title(f"{c}: reliability (sigmoid(s))"); ax.set_xlabel("predicted P(yes)"); ax.set_ylabel("observed crossing rate")
    fig.tight_layout(); fig.savefig(os.path.join(out, "reliability_C1_C3.png"), dpi=120)


if __name__ == "__main__":
    main()
