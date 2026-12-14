"""Walk pilot Stage 4b (CPU), exactly as stage4bc_prereg.md: controlled-noise simulation of walking estimates on PIE
train + val, read off the Stage 3 PT-walk / PT-stand scores. Writes outputs/s4b/stage4b_result.json and sim_curve.png."""
import hashlib, json, os
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__)); SOR = os.path.join(HERE, "..", "seeing_or_reasoning")
OUT = os.path.join(HERE, "outputs", "s4b"); os.makedirs(OUT, exist_ok=True)
DELTA, NDRAW = 0.03, 200
FGRID = np.round(np.arange(0, 0.4001, 0.025), 3); TARGETS = [0.80, 0.85, 0.90]

d = pd.read_csv(os.path.join(HERE, "outputs", "s4a", "oof_estimates.csv"))          # Stage 3 order means, one row per track
cues = pd.concat([pd.read_csv(os.path.join(SOR, f"cues_{sp}.csv"), usecols=["track_id", "box_h_last"]) for sp in ("train", "val")])
d = d.merge(cues, left_on="ped", right_on="track_id", how="left"); assert len(d) == 1082 and d.box_h_last.notna().all()
terc = np.digitize(d.box_h_last.values, json.load(open(os.path.join(SOR, "frozen.json")))["tercile_edges_px"])
y, w, C0, PTW, PTS = d.label.values, d.walking.values, d.C0.values, d.PT_walk.values, d.PT_stand.values
auc_c0 = roc_auc_score(y, C0)
assert abs(roc_auc_score(y, np.where(w == 1, PTW, PTS)) - auc_c0 - 0.09242296045600285) < 1e-9   # = Stage 3 T1 - C0
m = np.where(terc == 0, 2.0, 1.0); m = m / m.mean()

res = {}
for model in ("random", "structured"):
    WA, G = np.zeros((len(FGRID), NDRAW)), np.zeros((len(FGRID), NDRAW))
    for dr in range(NDRAW):
        u = np.random.default_rng(dr).random(len(y))
        for fi, f in enumerate(FGRID):
            flip = u < (f if model == "random" else f * m)
            wh = np.where(flip, 1 - w, w)
            WA[fi, dr] = roc_auc_score(w, wh)
            G[fi, dr] = roc_auc_score(y, np.where(wh == 1, PTW, PTS)) - auc_c0
    curve = [dict(f=float(f), walk_auc_mean=float(WA[i].mean()), gain_mean=float(G[i].mean()),
                  gain_p2_5=float(np.percentile(G[i], 2.5)), gain_p97_5=float(np.percentile(G[i], 97.5)),
                  walk_auc_p2_5=float(np.percentile(WA[i], 2.5)), walk_auc_p97_5=float(np.percentile(WA[i], 97.5)))
             for i, f in enumerate(FGRID)]
    xa = np.array([c["walk_auc_mean"] for c in curve])[::-1]                      # increasing walking AUC
    at = {}
    for t in TARGETS:
        at[f"{t:.2f}"] = {k: float(np.interp(t, xa, np.array([c[k] for c in curve])[::-1])) for k in ("gain_mean", "gain_p2_5", "gain_p97_5")}
    ok = [c["walk_auc_mean"] for c in curve if c["gain_mean"] >= DELTA]
    res[model] = dict(curve=curve, at_targets=at, smallest_grid_walk_auc_with_mean_gain_ge_delta=float(min(ok)) if ok else None,
                      small_tercile_flip_rate_at_f=dict(zip(map(str, FGRID), (FGRID * m.max()).round(4).tolist())) if model == "structured" else None)

S = res["structured"]["at_targets"]
if S["0.90"]["gain_mean"] < DELTA:
    sim_reading = "skip Stage 4: even walking AUC 0.90 buys < delta under structured errors"
elif S["0.85"]["gain_mean"] >= DELTA or S["0.90"]["gain_mean"] >= DELTA:
    sim_reading = (f"walking AUC 0.85-0.90 buys >= delta under structured errors; target walking AUC = "
                   f"{res['structured']['smallest_grid_walk_auc_with_mean_gain_ge_delta']:.3f}")
out = dict(n=int(len(y)), C0_auc=float(auc_c0), n_draws=NDRAW, f_grid=FGRID.tolist(), tercile0_n=int((terc == 0).sum()),
           results=res, simulation_reading=sim_reading, script_sha256=hashlib.sha256(open(__file__, "rb").read()).hexdigest(),
           prereg_sha256=hashlib.sha256(open(os.path.join(HERE, "stage4bc_prereg.md"), "rb").read()).hexdigest())
json.dump(out, open(os.path.join(OUT, "stage4b_result.json"), "w"), indent=1)

for model in res:
    print(model)
    for c in res[model]["curve"]:
        print(f"  f={c['f']:.3f} wAUC {c['walk_auc_mean']:.3f} gain {c['gain_mean']:+.3f} [{c['gain_p2_5']:+.3f},{c['gain_p97_5']:+.3f}]")
    print("  at", json.dumps(res[model]["at_targets"]), "| smallest wAUC with gain>=delta", res[model]["smallest_grid_walk_auc_with_mean_gain_ge_delta"])
print(sim_reading)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
s4a = json.load(open(os.path.join(HERE, "outputs", "s4a", "stage4a_result.json")))["rows"]
fig, ax = plt.subplots(figsize=(6.4, 4.4), dpi=150)
for model, col in (("random", "#9aa0a6"), ("structured", "#1a73e8")):
    cv = res[model]["curve"]; x = [c["walk_auc_mean"] for c in cv]
    ax.fill_between(x, [c["gain_p2_5"] for c in cv], [c["gain_p97_5"] for c in cv], color=col, alpha=0.18, lw=0)
    ax.plot(x, [c["gain_mean"] for c in cv], color=col, lw=1.6, label=f"simulated, {model} flips (mean, 95% of draws)")
for e, lab in (("native", "native"), ("native_prev", "native, prev. thr."), ("box", "box"), ("probe", "probe")):
    r = s4a[e]; ax.plot(r["walk_auc_binary"], r["T_minus_C0"]["diff"], "o", color="#e37400", ms=4.5, zorder=4)
    ax.annotate(lab, (r["walk_auc_binary"], r["T_minus_C0"]["diff"]), textcoords="offset points", xytext=(4, -9), fontsize=7, color="#3c4043")
ax.axhline(DELTA, color="#c5221f", lw=0.8, ls="--", label=f"δ = {DELTA}"); ax.axhline(0, color="#3c4043", lw=0.6)
for t in TARGETS:
    ax.axvline(t, color="#dadce0", lw=0.6, zorder=0)
ax.set_xlabel("Walking AUC of the binary estimate (vs annotation)"); ax.set_ylabel("Crossing AUC gain over C0 (text route)")
ax.set_title("PIE train + val, 1,082 tracks; orange = real estimators (Stage 4a)", fontsize=9)
ax.legend(fontsize=7.5, loc="upper left", frameon=False); ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "sim_curve.png")); print("figure saved")
