"""POST HOC (SC-04; requested after the SCR results were seen). Not confirmatory.
Adds the speed-free geometry baseline G6 (box only: G_cx, G_cy, G_w, G_h, G_dcx, G_dh = G minus the 4 ego-speed
features; the audit's `drop_speed` row) and speed-only G to the SCR full / phase-stratified PIE test tables.
G6 / speed-only are fitted exactly like G (stageB.fit_G on all of PIE train S1, applied once to test).
Checks: refit full G == stored G column; G6 test AUC == audit_geometry.json drop_speed.
Writes scr/outputs/scr_g6.json.
"""
import json, os, sys
import numpy as np, pandas as pd

H = os.path.dirname(os.path.abspath(__file__)); P = os.path.dirname(H); OUT = os.path.join(H, "outputs")
SOR = os.path.join(P, "seeing_or_reasoning")
sys.path.insert(0, os.path.join(SOR, "src")); sys.path.insert(0, os.path.join(P, "src"))
from stageB import G_COLS, fit_G  # noqa: E402

FZ = json.load(open(os.path.join(H, "frozen_scr.json")))
pe = pd.read_csv(os.path.join(OUT, "predictions_pie_test.csv"), index_col=0)
tr = pd.read_csv(os.path.join(SOR, "cues_train.csv"), keep_default_na=False).set_index("track_id")
te = pd.read_csv(os.path.join(SOR, "cues_test.csv"), keep_default_na=False).set_index("track_id").loc[pe.index]
assert (te.label.values == pe.label.values).all()
SPEED = ["G_v0", "G_v1", "G_dv", "G_v_mean"]
SETS = {"G_refit": G_COLS, "G6": [c for c in G_COLS if c not in SPEED], "G_speed_only": SPEED}
assert SETS["G6"] == ["G_cx", "G_cy", "G_w", "G_h", "G_dcx", "G_dh"]
PRED = {}
for n, cols in SETS.items():
    m = fit_G(tr[cols].values.astype(float), tr.label.values.astype(int))
    PRED[n] = m.predict_proba(te[cols].values.astype(float))[:, 1]
    PRED[n + "_C"] = float(m[-1].C)
dG = float(np.abs(PRED["G_refit"] - pe.G.values).max())
assert dG < 1e-9, f"DATA-VALIDITY FAIL: refit G differs from stored G by {dG}"
AUD = json.load(open(os.path.join(SOR, "phase2b", "audit_geometry.json")))["splits"]["test"]["ablation"]

# shared bootstrap machinery (same draws, same stratified AUC as scr_analysis.py)
src = open(os.path.join(H, "scr_analysis.py"), encoding="utf-8").read()
ns = {**globals(), "B": FZ["bootstrap"]["B"], "rankdata": __import__("scipy.stats", fromlist=["rankdata"]).rankdata}
exec(src[src.index("def fast_auc"):src.index("draws_pie, draws_j = ")], ns)
fast_auc, boot_matrix, summarise = ns["fast_auc"], ns["boot_matrix"], ns["summarise"]
exec(open(os.path.join(P, "probe", "stage5_eval.py"), encoding="utf-8").read().split("def boot_draws")[1].split("def auc(")[0].join(["def boot_draws", ""]),
     ns.update(SEED=0) or ns)
draws = ns["boot_draws"](pe["clip"].values)
y, bins, qual = pe.label.values.astype(int), pe.phase_bin.values, FZ["phase"]["qualifying_bins"]

sc = {"SCR_probe_3B": pe.SCR_probe_3B.values, "R0_C2_3B": pe.R0_C2_3B.values, "R1": pe.R1.values,
      "G": pe.G.values, "G6": PRED["G6"], "G_speed_only": PRED["G_speed_only"]}
aud_g6 = AUD["drop_speed"]["auc"] if isinstance(AUD["drop_speed"], dict) else AUD["drop_speed"]
assert abs(fast_auc(y, PRED["G6"])[0] - aud_g6) < 1e-9, (fast_auc(y, PRED["G6"])[0], aud_g6)

nA, MA = boot_matrix(y, sc, draws); tA, dA = summarise(y, sc, nA, MA)
nB, MB = boot_matrix(y, sc, draws, bins, qual); tB, dB = summarise(y, sc, nB, MB, bins, qual)
within = {n: {int(b): float(fast_auc(y[bins == b], s[bins == b])[0]) for b in qual} for n, s in sc.items()}
pairs = ["SCR_probe_3B|G6", "SCR_probe_3B|G", "G|G6", "G6|R0_C2_3B", "R1|G6"]
R = dict(note="POST HOC (SC-04), after SCR results were seen. Not confirmatory. Two-sided p reported.",
         check=dict(refit_G_max_abs_diff=dG, G6_test_auc_equals_audit_drop_speed=aud_g6),
         C={n: PRED[n + "_C"] for n in SETS}, full=tA, stratified=tB, within_bin=within,
         diffs_full={p: dA(*p.split("|"), two_sided=True) for p in pairs},
         diffs_strat={p: dB(*p.split("|"), two_sided=True) for p in pairs},
         full_minus_strat={n: float(tA[n]["auc"] - tB[n]["auc"]) for n in sc})
json.dump(R, open(os.path.join(OUT, "scr_g6.json"), "w"), indent=1, default=float)
pd.DataFrame({"G6": PRED["G6"], "G_speed_only": PRED["G_speed_only"]}, index=pe.index).to_csv(os.path.join(OUT, "predictions_g6_pie_test.csv"))

f = lambda t: f"{t['auc']:.3f} [{t['ci'][0]:.3f}, {t['ci'][1]:.3f}]"
print("checks:", R["check"], "C:", R["C"])
print(f"{'reader':16s} {'full':24s} {'stratified':24s} within-bin " + " ".join(f"b{b}" for b in qual))
for n in sc:
    print(f"{n:16s} {f(tA[n]):24s} {f(tB[n]):24s} " + " ".join(f"{within[n][b]:.3f}" for b in qual))
for p in pairs:
    for lab, d in (("full", R["diffs_full"][p]), ("strat", R["diffs_strat"][p])):
        print(f"{p:18s} {lab:5s} {d['diff']:+.3f} [{d['ci'][0]:+.3f}, {d['ci'][1]:+.3f}] p2={d['p_two_sided']:.4f}")
