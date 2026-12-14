"""SCR phase-matched follow-up: analysis (prereg_scr_pm.md, committed 3c010c7 before any pass). CPU only.
Inputs: scr/outputs/pm/kaggle_pass/ (passes_PM.parquet, features/*.npz, summary.json, determinism_g*.json).
The frozen SCR readers are rebuilt by executing scr_analysis.py (commit 57a0701) up to its bootstrap draws, with all
of its data-validity asserts; nothing is refitted on phase-matched data.
Writes scr/outputs/pm/{pm_results.json, pm_predictions.csv}.
"""
import glob, json, os, sys
import numpy as np, pandas as pd

H = os.path.dirname(os.path.abspath(__file__)); P = os.path.dirname(H); PMD = os.path.join(H, "outputs", "pm")
KP = os.path.join(PMD, "kaggle_pass")
MAN = json.load(open(os.path.join(PMD, "manifest_PM.json")))

# ---- frozen SCR readers + bootstrap machinery (scr_analysis.py up to the draws)
src = open(os.path.join(H, "scr_analysis.py"), encoding="utf-8").read()
src = src[:src.index("draws_pie, draws_j = ")].replace('"scr_log.txt"', '"pm/pm_log.txt"')
NS = {"__file__": os.path.join(H, "scr_analysis.py"), "__name__": "scr_defs"}
exec(compile(src, "scr_defs", "exec"), NS)
g, say, OBJ, READ, PP, apply_obj, logit = NS["g"], NS["say"], NS["OBJ"], NS["READ"], NS["PP"], NS["apply_obj"], NS["logit"]
SC1, pte, y1, clip = NS["SCORES_PIE"], list(NS["pte"]), NS["y_te"], NS["clip_te"]
fast_auc, boot_matrix, summarise, B = NS["fast_auc"], NS["boot_matrix"], NS["summarise"], NS["B"]
CUES, PRIM = NS["CUES"], NS["PRIM"]
VIEW = json.load(open(os.path.join(P, "seeing_or_reasoning", "frozen.json")))["best_view"]
R = dict(prereg="prereg_scr_pm.md (3c010c7)", manifest=MAN, validity={})

# ---- data validity (prereg §5)
pp = pd.read_parquet(os.path.join(KP, "passes_PM.parquet")).drop_duplicates("key", keep="first").set_index("key")
jobs = [json.loads(l) for l in open(os.path.join(PMD, "jobs_PM.jsonl"))]
miss = sorted({j["key"] for j in jobs} - set(pp.index))
summ = json.load(open(os.path.join(KP, "summary.json")))
V = R["validity"]
V.update(n_passes=int(len(pp)), expected=len(jobs), missing=len(miss), nan_logits=int(pp.nan.sum()),
         feat_nonfinite=int(pp.feat_nonfinite.sum()), retries=int(pp.retry_fp32_vision.sum()),
         max_d_hook=float(pp.d_hook.max()) if "d_hook" in pp else None, determinism=summ.get("determinism"),
         kernel_hours=summ.get("kernel_hours"), secs_by_view=summ.get("secs_by_view"))
anc = pp[pp.role == "anchor"]
V["anchor_max_d_cached"] = float(anc.d_cached.max()); V["anchor_d_cached_by_cond"] = anc.groupby("cond").d_cached.max().to_dict()
V["anchor_n_over_2e-2"] = int((anc.d_cached > 2e-2).sum())
say(f"[PM] validity: {json.dumps(V, default=float)}")
assert not miss and V["nan_logits"] == 0 and V["feat_nonfinite"] == 0, "DATA-VALIDITY FAIL: missing / NaN / non-finite"
assert V["anchor_n_over_2e-2"] == 0, "DATA-VALIDITY FAIL: anchor scores do not reproduce S1 (|s - cached| > 2e-2)"


# ---- features (same layout and helpers as probe/stage4_fit.py)
def load_pm_feats(keys):
    out = {}
    for p in sorted(glob.glob(os.path.join(KP, "features", "*.npz"))):
        z = np.load(p)
        for i, k in enumerate(str(x) for x in z["keys"]):
            if k in keys:
                out.setdefault(k, {})["Q"] = z["Q"][i].copy()
        if "vis_keys" in z.files:
            for i, k in enumerate(str(x) for x in z["vis_keys"]):
                if k in keys:
                    out.setdefault(k, {}).update(ENC=z["ENC"][i].copy(), VIS=z["VIS"][i].copy())
    return out


new = sorted(pp[pp.role == "new"].ped.unique()); anchors = MAN["anchors"]
assert len(new) == 494
want = lambda peds, cs: {g["key"](p, c) for p in peds for c in cs} | {g["key"](p, g["VIS_CUE"][c]) for p in peds for c in cs}
F = load_pm_feats(want(new + anchors, CUES))
prob = {c: dict(zip(new + anchors, apply_obj(OBJ[c], g["matrix"](F, new + anchors, c, tuple(OBJ[c]["combo"]))))) for c in CUES}
# anchors: frozen probes on new-kernel features vs stored S1 test predictions; features vs stored S1 features
FS1 = g["load_feats"]("test", want(anchors, CUES))
V["anchor_probe_pred_max_abs_diff"] = {c: float(max(abs(prob[c][p] - PP.loc[p, f"{c}_primary"]) for p in anchors)) for c in CUES}
V["anchor_feature_max_abs_diff"] = {
    c: float(np.abs(g["matrix"](F, anchors, c, tuple(OBJ[c]["combo"])) - g["matrix"](FS1, anchors, c, tuple(OBJ[c]["combo"]))).max()) for c in CUES}
say(f"[PM] anchors: probe pred diff {V['anchor_probe_pred_max_abs_diff']} | feature diff {V['anchor_feature_max_abs_diff']}")
assert max(V["anchor_probe_pred_max_abs_diff"].values()) < 2e-2, "DATA-VALIDITY FAIL: anchor probe predictions do not reproduce S1"

s = pp.s
nat = {c: {p: (s[f"{p}|PR|{c}|{VIEW[c]}|YN"] + s[f"{p}|P|{c}|{VIEW[c]}|NY"]) / 2 for p in new + anchors} for c in CUES}
c2 = {p: (s[f"{p}|R0|C2|full|YN"] + s[f"{p}|R0|C2|full|NY"]) / 2 for p in new + anchors}


def readers(peds):
    Xp = np.column_stack([logit([prob["walking"][p] for p in peds]), logit([prob["signal"][p] for p in peds]),
                          logit([prob["crosswalk"][p] for p in peds]), [nat["looking"][p] for p in peds], [nat["intersection"][p] for p in peds]])
    Xn = np.column_stack([[nat[c][p] for p in peds] for c in CUES])
    return dict(SCR_probe_3B=READ["SCR_probe_3B"].predict_proba(Xp)[:, 1], SCR_native_3B=READ["SCR_native_3B"].predict_proba(Xn)[:, 1],
                R0_C2_3B=np.array([c2[p] for p in peds]))


ra = readers(anchors); ia = [pte.index(p) for p in anchors]
V["anchor_reader_max_abs_diff"] = {k: float(np.abs(v - SC1[k][ia]).max()) for k, v in ra.items()}
say(f"[PM] anchors: reader score diff vs S1 {V['anchor_reader_max_abs_diff']}")

# ---- phase-matched score vectors (S1 scores for crossers + 3 unchanged; new passes for the 494)
rn = readers(new); pos = {p: i for i, p in enumerate(pte)}; inew = np.array([pos[p] for p in new])
SC = {k: SC1[k].copy() for k in ("SCR_probe_3B", "SCR_native_3B", "R0_C2_3B")}
for k in SC:
    SC[k][inew] = rn[k]
geo = pd.read_csv(os.path.join(PMD, "pm_geometry_predictions.csv"), index_col=0).loc[pte]
r1 = pd.read_csv(os.path.join(PMD, "pm_r1_predictions.csv"), index_col=0).loc[pte]
cpm = pd.read_csv(os.path.join(PMD, "cues", "cues_test.csv"), keep_default_na=False).set_index("track_id").loc[pte]
assert np.array_equal(geo.label.values, y1) and np.array_equal(r1.label.values, y1) and np.array_equal(cpm.label.values, y1)
SC.update(R1=r1.R1.values, G=geo.G.values, G6=geo.G6.values, G_speed_only=geo.G_speed_only.values)
g6s1 = pd.read_csv(os.path.join(H, "outputs", "predictions_g6_pie_test.csv"), index_col=0).loc[pte]
S1 = {k: SC1[k] for k in ("SCR_probe_3B", "SCR_native_3B", "R0_C2_3B", "R1", "G")} | {"G6": g6s1.G6.values, "G_speed_only": g6s1.G_speed_only.values}
for k, v in SC.items():
    assert np.isfinite(v).all(), k

# ---- tests (prereg §7)
draws = NS["boot_draws"](clip)
assert len(draws) == B
nA, MA = boot_matrix(y1, SC, draws); tab, d = summarise(y1, SC, nA, MA)
R["auc_pm"] = tab
R["primary"] = d("SCR_probe_3B", "R0_C2_3B", closure=("R1", "R0_C2_3B"))
R["primary"]["holds"] = bool(R["primary"]["ci"][0] > 0)
R["secondary"] = {f"{a} - {b}": d(a, b, two_sided=True) for a, b in
                  (("SCR_probe_3B", "G"), ("SCR_probe_3B", "G6"), ("SCR_native_3B", "R0_C2_3B"), ("SCR_probe_3B", "SCR_native_3B"), ("R1", "SCR_probe_3B"))}
# S1 -> PM change per reader (paired, same tracks, same draws)
both = {f"{k}@S1": v for k, v in S1.items()} | {f"{k}@PM": v for k, v in SC.items() if k in S1}
nC, MC = boot_matrix(y1, both, draws); tC, dC = summarise(y1, both, nC, MC)
R["s1_to_pm"] = {k: dict(s1=tC[f"{k}@S1"]["auc"], pm=tC[f"{k}@PM"]["auc"], change=dC(f"{k}@PM", f"{k}@S1", two_sided=True)) for k in S1}
# terciles (frozen edges, scored window's box_h_last)
edges = json.load(open(os.path.join(P, "seeing_or_reasoning", "frozen.json")))["tercile_edges_px"]
terc = np.digitize(cpm.box_h_last.values.astype(float), edges)
R["terciles"] = {}
for t in range(3):
    m = terc == t
    nT, MT = boot_matrix(y1, SC, draws, subset=m); tT, dT = summarise(y1, SC, nT, MT, subset=m)
    R["terciles"][t] = dict(n=int(m.sum()), crossers=int(y1[m].sum()), auc={k: tT[k]["auc"] for k in SC},
                            SCR_minus_C2=dT("SCR_probe_3B", "R0_C2_3B", two_sided=True))
# per-cue (walking, looking): frozen probe vs native against the scored window's true cue
pc = {}
for c in ("walking", "looking"):
    tru = cpm[c].values.astype(int)
    pr1 = PP[f"{c}_primary"].values.copy(); na1 = NS["NAT3"]["test"][c].copy()
    pr1[inew] = [prob[c][p] for p in new]; na1[inew] = [nat[c][p] for p in new]
    pc[c] = dict(all=dict(probe=fast_auc(tru, pr1)[0], native=fast_auc(tru, na1)[0], prevalence=float(tru.mean())),
                 new_windows=dict(probe=fast_auc(tru[inew], pr1[inew])[0], native=fast_auc(tru[inew], na1[inew])[0], prevalence=float(tru[inew].mean())))
R["per_cue"] = pc
json.dump(R, open(os.path.join(PMD, "pm_results.json"), "w"), indent=1, default=float)
pd.DataFrame(SC, index=pte).assign(label=y1, clip=clip, tercile=terc, new_window=np.isin(pte, new)).to_csv(os.path.join(PMD, "pm_predictions.csv"))

f = lambda t: f"{t['auc']:.3f} [{t['ci'][0]:.3f}, {t['ci'][1]:.3f}]"
fd = lambda t: f"{t['diff']:+.3f} [{t['ci'][0]:+.3f}, {t['ci'][1]:+.3f}]"
say("[PM] AUC on the phase-matched set: " + " | ".join(f"{k} {f(v)}" for k, v in tab.items()))
say(f"[PM] PRIMARY SCR-probe-3B - R0-C2-3B: {fd(R['primary'])} p1={R['primary']['p_one_sided']:.4f} closure {R['primary']['closure']['value']:.2f} -> holds={R['primary']['holds']}")
for k, v in R["secondary"].items():
    say(f"[PM] {k}: {fd(v)} p2={v['p_two_sided']:.4f}")
for k, v in R["s1_to_pm"].items():
    say(f"[PM] {k}: S1 {v['s1']:.3f} -> PM {v['pm']:.3f} change {fd(v['change'])}")
for t, v in R["terciles"].items():
    say(f"[PM] tercile {t} n={v['n']} pos={v['crossers']}: " + ", ".join(f"{k} {a:.3f}" for k, a in v["auc"].items()) + f" | SCR-C2 {fd(v['SCR_minus_C2'])}")
say(f"[PM] per-cue: {json.dumps(pc, default=lambda x: round(float(x), 3))}")
