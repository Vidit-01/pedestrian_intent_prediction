"""Stage 6 pre-declared variants and diagnostics (brief of 10 Dec evening, Track A2-A4; PR-16). CPU, existing outputs.

A2  R3 variants with the frozen R1 readers: R3(a), R3-probe, R3-probe-walk, R3-probe-control, R3-truewalk (reference),
    R3-truecontrol (reference). AUC + clip-bootstrap CI and paired difference vs R3(a). Both control codings on both
    datasets (PIE frozen primary = 3-level, JAAD frozen primary = 2-level).
A3  Soft cues (secondary): R3-learned-probe = logistic reader fitted on PIE train with cross-fitted (5-fold, clip-grouped,
    frozen combo and C) probe probabilities for walking/signal/crosswalk + native probabilities for looking/intersection;
    R3-learned-native = same reader procedure on the five native probabilities. PIE test and JAAD test (PIE reader, no
    refit). Differences vs each other and vs R1, with CIs.
A4  Descriptive: yes-rate vs prevalence, Brier, ECE(10); val-prevalence-matched thresholds (post hoc); walking shuffle
    AUCs (from h1h2.json); fraction of test clips constant in each cue; JAAD crosswalk breakdown.
No new tests: no Holm, no p-values used for decisions. Writes outputs/stage6/stage6_extra.json and stage6_log.txt.
"""
import json, os, pickle, sys, time
import numpy as np, pandas as pd
from sklearn.metrics import brier_score_loss
from sklearn.model_selection import GroupKFold

H = os.path.dirname(os.path.abspath(__file__))
OUT6 = os.path.join(H, "outputs", "stage6"); os.makedirs(OUT6, exist_ok=True)
# stage5_eval definitions + data section (statistics, native scores, mismatch sets), with its log redirected
src5 = open(os.path.join(H, "stage5_eval.py"), encoding="utf-8").read()
src5 = src5[:src5.index("H1H2 = dict(pie={}, jaad={})")]
src5 = src5.replace('LOG = open(os.path.join(OUT, "stage5_log.txt"), "a")', 'LOG = open(os.path.join(H, "outputs", "stage6", "stage6_log.txt"), "a")')
NS = {"__file__": os.path.join(H, "stage5_eval.py"), "__name__": "stage5_defs"}
exec(compile(src5, "stage5_defs", "exec"), NS)
g, say, auc, auc_ci, diff_ci, sig = NS["g"], NS["say"], NS["auc"], NS["auc_ci"], NS["diff_ci"], NS["sig"]
SOR, JD, P = NS["SOR"], NS["JD"], NS["P"]
cues_pie, cj, pte, pj, ptr, gtr = NS["cues_pie"], NS["cj"], NS["pte"], NS["pj"], NS["ptr"], NS["gtr"]
native_jaad, SEL, sha_file = NS["native_jaad"], NS["SEL"], NS["sha_file"]
draws_pie, draws_jaad = NS["boot_draws"](cues_pie["test"]["clip"].values), NS["boot_draws"](cj["clip"].values)
sys.path.insert(0, os.path.join(SOR, "src")); sys.path.insert(0, os.path.join(SOR, "phase2b", "src"))
from prompts import perceived_control  # noqa: E402
from control2 import COLS2  # noqa: E402
from stageB import fit_lr_grouped  # noqa: E402

S5 = os.path.join(H, "outputs", "stage5")
PP = pd.read_csv(os.path.join(S5, "predictions_pie_probe.csv"), index_col=0).loc[pte]
PJ = pd.read_csv(os.path.join(S5, "predictions_jaad_probe.csv"), index_col=0).loc[pj]
H1H2 = json.load(open(os.path.join(S5, "h1h2.json")))
RES = {}
CUES, PRIM = ["walking", "signal", "crosswalk", "looking", "intersection"], ["walking", "signal", "crosswalk"]
TRUE_PIE = {"walking": "walking", "signal": "signal_S", "crosswalk": "crosswalk_C", "looking": "looking", "intersection": "intersection"}

# ------------------------------------------------------------------ readers (frozen; rebuilt and checked as in Stage 5)
AP = pd.read_csv(os.path.join(SOR, "analysis_predictions_test.csv"), keep_default_na=False).set_index("track_id").loc[pte]
M = pickle.load(open(os.path.join(SOR, "stageB_models.pkl"), "rb"))
R1p3 = M["R1_cues"]
trc = pd.read_csv(os.path.join(SOR, "cues_train.csv"), keep_default_na=False); trc["control_any"] = (trc.control > 0).astype(int)
R1p2, _ = fit_lr_grouped(trc[COLS2].values.astype(float), trc.label.values, trc["clip"].values)
JP = pd.read_csv(os.path.join(JD, "results", "predictions_test.csv"), keep_default_na=False).set_index("track_id").loc[pj]
jtr = pd.read_csv(os.path.join(JD, "data", "build", "cues_train.csv"), keep_default_na=False)
jtr["ctrl1"], jtr["ctrl2"] = (jtr.control == 1).astype(int), (jtr.control == 2).astype(int)
X2, X3 = ["walking", "looking", "intersection", "control_any"], ["walking", "looking", "intersection", "ctrl1", "ctrl2"]
R1j2, _ = fit_lr_grouped(jtr[X2].values.astype(float), jtr.label.values, jtr["clip"].values)
R1j3, _ = fit_lr_grouped(jtr[X3].values.astype(float), jtr.label.values, jtr["clip"].values)
assert np.allclose(R1j2.predict_proba(JP[X2].values.astype(float))[:, 1], JP.R1.values, atol=1e-12)
assert np.allclose(R1j3.predict_proba(JP[X3].values.astype(float))[:, 1], JP.R1_3L.values, atol=1e-12)
sj = {c: native_jaad(pj, c) for c in CUES}


def reader(dataset, levels, walk, look, inter, ctl):
    ctl = np.asarray(ctl)
    if levels == 3:
        X = np.column_stack([walk, look, inter, ctl == 1, ctl == 2]).astype(float)
        return (R1p3 if dataset == "pie" else R1j3).predict_proba(X)[:, 1]
    X = np.column_stack([walk, look, inter, ctl > 0]).astype(float)
    return (R1p2 if dataset == "pie" else R1j2).predict_proba(X)[:, 1]


def ctl_from(p_sig, p_cw, ts=0.5, tc=0.5):
    return np.where(np.asarray(p_sig) > ts, 2, np.where(np.asarray(p_cw) > tc, 1, 0))


# cue inputs per dataset: native (frozen R3(a) inputs), probe (frozen primaries), true
D = {}
ctl_nat_pie = AP.control_hat.values.astype(int)
assert np.array_equal(ctl_nat_pie, ctl_from(AP.p_signal, AP.p_crosswalk))
D["pie"] = dict(y=AP.label.values.astype(int), clip=AP["clip"].values, draws=draws_pie, look=AP.p_looking.values, inter=AP.p_intersection.values,
                walk=dict(native=AP.p_walking.values, probe=PP.walking_primary.values, true=AP.walking.values.astype(float)),
                ctl=dict(native=ctl_nat_pie, probe=ctl_from(PP.signal_primary, PP.crosswalk_primary), true=AP.control.values.astype(int)),
                R1={3: AP.R1_cues.values, 2: pd.read_csv(os.path.join(SOR, "phase2b", "control2_test_predictions.csv")).set_index("track_id").loc[pte].R1_2L.values})
assert np.allclose(reader("pie", 3, D["pie"]["walk"]["native"], D["pie"]["look"], D["pie"]["inter"], ctl_nat_pie), AP.R3.values, atol=1e-12)
ctl_nat_j = ctl_from(sig(sj["signal"]), sig(sj["crosswalk"]))
D["jaad"] = dict(y=JP.label.values.astype(int), clip=JP["clip"].values, draws=draws_jaad, look=sig(sj["looking"]), inter=sig(sj["intersection"]),
                 walk=dict(native=sig(sj["walking"]), probe=PJ.walking_primary.values, true=cj.walking.values.astype(float)),
                 ctl=dict(native=ctl_nat_j, probe=ctl_from(PJ.signal_primary, PJ.crosswalk_primary), true=cj.control.values.astype(int)),
                 R1={2: JP.R1.values, 3: JP.R1_3L.values})
assert np.allclose(reader("jaad", 2, D["jaad"]["walk"]["native"], D["jaad"]["look"], D["jaad"]["inter"], ctl_nat_j), JP.R3_a.values, atol=1e-12)
assert np.allclose(reader("jaad", 3, D["jaad"]["walk"]["native"], D["jaad"]["look"], D["jaad"]["inter"], ctl_nat_j), JP.R3_a_3L.values, atol=1e-12)
assert np.allclose(reader("pie", 3, PP.walking_primary, AP.p_looking, AP.p_intersection, D["pie"]["ctl"]["probe"]), PP.R3_probe.values, atol=1e-12)
say("readers rebuilt; R3(a) and R3-probe reproduce the frozen / Stage 5 predictions")

# ------------------------------------------------------------------ A2 variants
VAR = {"R3_a": ("native", "native"), "R3_probe": ("probe", "probe"), "R3_probe_walk": ("probe", "native"),
       "R3_probe_control": ("native", "probe"), "R3_truewalk": ("true", "native"), "R3_truecontrol": ("native", "true")}
PRIMARY_LEVELS = {"pie": 3, "jaad": 2}
A2 = {}
for ds, d in D.items():
    A2[ds] = {"primary_levels": PRIMARY_LEVELS[ds]}
    for lv in (3, 2):
        sc = {v: reader(ds, lv, d["walk"][w], d["look"], d["inter"], d["ctl"][c]) for v, (w, c) in VAR.items()}
        r = {"R1": auc_ci(d["y"], d["R1"][lv], None, d["draws"])}
        for v, s in sc.items():
            r[v] = auc_ci(d["y"], s, None, d["draws"])
            if v != "R3_a":
                r[f"{v}_minus_R3_a"] = diff_ci(d["y"], s, sc["R3_a"], None, d["draws"], closure_ref=(d["R1"][lv], sc["R3_a"]))
        A2[ds][f"{lv}L"] = r
        say(f"A2 {ds} {lv}L: " + " | ".join(f"{v} {r[v]['auc']:.3f}" for v in ["R1"] + list(VAR)) + " || " +
            " | ".join(f"{v} {r[f'{v}_minus_R3_a']['diff']:+.3f} [{r[f'{v}_minus_R3_a']['ci'][0]:+.3f},{r[f'{v}_minus_R3_a']['ci'][1]:+.3f}]"
                       for v in VAR if v != "R3_a"))
    A2[ds]["perceived_changes_vs_native"] = dict(
        walking_binary_at_0p5=int(((d["walk"]["probe"] > 0.5) != (d["walk"]["native"] > 0.5)).sum()),
        control=int((d["ctl"]["probe"] != d["ctl"]["native"]).sum()), control_any=int(((d["ctl"]["probe"] > 0) != (d["ctl"]["native"] > 0)).sum()),
        control_acc=dict(native=float((d["ctl"]["native"] == d["ctl"]["true"]).mean()), probe=float((d["ctl"]["probe"] == d["ctl"]["true"]).mean())),
        control_any_acc=dict(native=float(((d["ctl"]["native"] > 0) == (d["ctl"]["true"] > 0)).mean()),
                             probe=float(((d["ctl"]["probe"] > 0) == (d["ctl"]["true"] > 0)).mean())),
        control_confusion_probe={f"true{t}": np.bincount(d["ctl"]["probe"][d["ctl"]["true"] == t], minlength=3).tolist() for t in (0, 1, 2)},
        control_confusion_native={f"true{t}": np.bincount(d["ctl"]["native"][d["ctl"]["true"] == t], minlength=3).tolist() for t in (0, 1, 2)})
RES["A2"] = A2

# ------------------------------------------------------------------ probe features (train for A3 cross-fit, val for A4.2)
OBJ = {}
for c in PRIM:
    fn = os.path.join(H, "outputs", "stage4", "models", f"{c}_primary.pkl")
    assert sha_file(fn) == SEL[c]["model_sha256"]["primary"], c
    OBJ[c] = pickle.load(open(fn, "rb"))
cv = pd.read_csv(os.path.join(SOR, "cues_val.csv")).sort_values(["clip", "track_id"]).set_index("track_id")
pva = list(cv.index)
OOF, PVAL, XF = {}, {}, {}
for c in PRIM:
    t0 = time.time(); combo = tuple(OBJ[c]["combo"]); C = float(OBJ[c]["lr"].C)
    want = lambda peds: {g["key"](p, c) for p in peds} | {g["key"](p, g["VIS_CUE"][c]) for p in peds}
    Ftr, Fva = g["load_feats"]("train", want(ptr)), g["load_feats"]("val", want(pva))
    Xtr, Xva = g["matrix"](Ftr, ptr, c, combo), g["matrix"](Fva, pva, c, combo)
    del Ftr, Fva
    ytr = cues_pie["train"][g["LABEL"][c]].values.astype(int)
    oof = np.full(len(ptr), np.nan)
    for k, (a, b) in enumerate(GroupKFold(5).split(Xtr, ytr, gtr)):
        Za, (Zb,), _ = g["fit_transform"](Xtr[a], [Xtr[b]])
        oof[b] = g["lr"](C).fit(Za, ytr[a]).predict_proba(Zb)[:, 1]
    OOF[c] = oof
    PVAL[c] = NS["apply"](OBJ[c], Xva)
    XF[c] = dict(combo=list(map(str, combo)), C=C, oof_auc_train=auc(ytr, oof), val_auc_frozen=auc(cv[g["LABEL"][c]].values.astype(int), PVAL[c]),
                 val_auc_stage4=float(next(r["val_auc"] for r in NS["RES4"][c]["grid"] if (r["loc"], r["layer"], r["fs"]) == combo)))
    say(f"[{c}] cross-fit OOF train AUC {XF[c]['oof_auc_train']:.3f} | val AUC frozen {XF[c]['val_auc_frozen']:.4f} "
        f"(Stage 4 {XF[c]['val_auc_stage4']:.4f}) | {(time.time() - t0) / 60:.1f} min")
    assert abs(XF[c]["val_auc_frozen"] - XF[c]["val_auc_stage4"]) < 1e-9, "frozen probe on val != Stage 4 val AUC"
RES["probe_inputs"] = XF

# ------------------------------------------------------------------ A3 soft-cue readers (secondary)
nat_tr = {c: sig(g["native"](g["NAT"]["train"], ptr, c)) for c in CUES}
for c in CUES:
    assert np.allclose(sig(NS["native_pie"](pte, c)), AP[f"p_{c}"].values, atol=1e-9), c
ylab_tr = cues_pie["train"].label.values.astype(int)
Xlp_tr = np.column_stack([OOF["walking"], OOF["signal"], OOF["crosswalk"], nat_tr["looking"], nat_tr["intersection"]])
Xln_tr = np.column_stack([nat_tr[c] for c in CUES])
RLp, ip = fit_lr_grouped(Xlp_tr, ylab_tr, gtr)
RLn, inn = fit_lr_grouped(Xln_tr, ylab_tr, gtr)
A3 = dict(fits=dict(learned_probe=ip, learned_native=inn, features=["walking", "signal", "crosswalk", "looking", "intersection"],
                    coef_std_probe=RLp[-1].coef_[0].tolist(), coef_std_native=RLn[-1].coef_[0].tolist()))
for ds, d in D.items():
    T = PP if ds == "pie" else PJ
    natp = {c: AP[f"p_{c}"].values for c in CUES} if ds == "pie" else {c: sig(sj[c]) for c in CUES}
    sp = RLp.predict_proba(np.column_stack([T.walking_primary, T.signal_primary, T.crosswalk_primary, natp["looking"], natp["intersection"]]))[:, 1]
    sn = RLn.predict_proba(np.column_stack([natp[c] for c in CUES]))[:, 1]
    R1 = d["R1"][PRIMARY_LEVELS[ds]]
    A3[ds] = dict(R1=auc_ci(d["y"], R1, None, d["draws"]), R3_learned_probe=auc_ci(d["y"], sp, None, d["draws"]),
                  R3_learned_native=auc_ci(d["y"], sn, None, d["draws"]),
                  learned_probe_minus_learned_native=diff_ci(d["y"], sp, sn, None, d["draws"]),
                  R1_minus_learned_probe=diff_ci(d["y"], R1, sp, None, d["draws"]),
                  R1_minus_learned_native=diff_ci(d["y"], R1, sn, None, d["draws"]))
    if ds == "jaad":
        A3[ds]["frozen_jaad_R3_learned_for_reference"] = auc_ci(d["y"], JP.R3_learned.values, None, d["draws"])
    x = A3[ds]
    say(f"A3 {ds}: R1 {x['R1']['auc']:.3f} | learned-probe {x['R3_learned_probe']['auc']:.3f} | learned-native {x['R3_learned_native']['auc']:.3f} | "
        f"probe-native {x['learned_probe_minus_learned_native']['diff']:+.3f} {np.round(x['learned_probe_minus_learned_native']['ci'], 3).tolist()} | "
        f"R1-probe {x['R1_minus_learned_probe']['diff']:+.3f} {np.round(x['R1_minus_learned_probe']['ci'], 3).tolist()}")
RES["A3"] = A3


# ------------------------------------------------------------------ A4.1 yes-rate, Brier, ECE
def ece(y, p, bins=10):
    y, p = np.asarray(y, float), np.clip(np.asarray(p, float), 0, 1)
    idx = np.minimum((p * bins).astype(int), bins - 1)
    return float(sum(abs(p[idx == b].mean() - y[idx == b].mean()) * (idx == b).mean() for b in range(bins) if (idx == b).any()))


A41 = {}
for ds in ("pie", "jaad"):
    T = PP if ds == "pie" else PJ
    lab = cues_pie["test"] if ds == "pie" else cj
    A41[ds] = {}
    for c in CUES:
        y = lab[TRUE_PIE[c] if ds == "pie" else c].values.astype(int)
        p = T[f"{c}_primary"].values
        n = sig(T[f"native_{c}"].values)
        A41[ds][c] = dict(prevalence=float(y.mean()), probe_yes_rate=float((p > 0.5).mean()), native_yes_rate=float((n > 0.5).mean()),
                          probe_brier=float(brier_score_loss(y, p)), native_brier_raw_sigmoid=float(brier_score_loss(y, n)),
                          probe_ece10=ece(y, p), native_ece10_raw_sigmoid=ece(y, n),
                          probe_acc_0p5=float(((p > 0.5) == y).mean()), native_acc_0=float(((n > 0.5) == y).mean()),
                          probe_mean_p_pos=float(p[y == 1].mean()), probe_mean_p_neg=float(p[y == 0].mean()))
        a = A41[ds][c]
        say(f"A4.1 {ds} {c}: prev {a['prevalence']:.3f} | yes probe {a['probe_yes_rate']:.3f} native {a['native_yes_rate']:.3f} | "
            f"Brier {a['probe_brier']:.3f}/{a['native_brier_raw_sigmoid']:.3f} | ECE {a['probe_ece10']:.3f}/{a['native_ece10_raw_sigmoid']:.3f}")
RES["A4_1_calibration"] = A41

# ------------------------------------------------------------------ A4.2 val-prevalence-matched thresholds (post hoc)
TH = {}
for c in PRIM:
    prev = float(cv[g["LABEL"][c]].mean())
    t = float(np.quantile(PVAL[c], 1 - prev))
    TH[c] = dict(val_prevalence=prev, threshold=t, val_yes_rate_at_t=float((PVAL[c] > t).mean()), val_yes_rate_at_0p5=float((PVAL[c] > 0.5).mean()))
A42 = dict(thresholds=TH, note="post hoc, descriptive; thresholds from PIE val, applied unchanged to PIE test and JAAD test")
for ds, d in D.items():
    T = PP if ds == "pie" else PJ
    ctl_t = ctl_from(T.signal_primary, T.crosswalk_primary, TH["signal"]["threshold"], TH["crosswalk"]["threshold"])
    wbin05 = (T.walking_primary.values > 0.5).astype(float)
    wbint = (T.walking_primary.values > TH["walking"]["threshold"]).astype(float)
    A42[ds] = {}
    for lv in (3, 2):
        base = reader(ds, lv, d["walk"]["native"], d["look"], d["inter"], d["ctl"]["native"])
        V = {"R3_probe_frozen_0p5": reader(ds, lv, d["walk"]["probe"], d["look"], d["inter"], d["ctl"]["probe"]),
             "R3_probe_control_at_t": reader(ds, lv, d["walk"]["probe"], d["look"], d["inter"], ctl_t),
             "R3_probe_walkbin0p5": reader(ds, lv, wbin05, d["look"], d["inter"], d["ctl"]["probe"]),
             "R3_probe_walkbin_t_control_t": reader(ds, lv, wbint, d["look"], d["inter"], ctl_t)}
        A42[ds][f"{lv}L"] = {k: dict(**auc_ci(d["y"], v, None, d["draws"]), minus_R3_a=diff_ci(d["y"], v, base, None, d["draws"]))
                            for k, v in V.items()}
    lab = cues_pie["test"] if ds == "pie" else cj
    A42[ds]["yes_rates_at_t"] = {c: dict(prevalence=float(lab[TRUE_PIE[c] if ds == "pie" else c].mean()), at_0p5=float((T[f"{c}_primary"] > 0.5).mean()),
                                         at_t=float((T[f"{c}_primary"] > TH[c]["threshold"]).mean())) for c in PRIM}
    A42[ds]["control_acc_at_t"] = float((ctl_t == d["ctl"]["true"]).mean())
    say(f"A4.2 {ds} {PRIMARY_LEVELS[ds]}L: " + " | ".join(f"{k} {v['auc']:.3f} ({v['minus_R3_a']['diff']:+.3f})" for k, v in A42[ds][f"{PRIMARY_LEVELS[ds]}L"].items()))
RES["A4_2_thresholds"] = A42

# ------------------------------------------------------------------ A4.3 walking shuffles (from Stage 5)
RES["A4_3_walking_shuffles"] = {ds: {k: H1H2[ds]["walking"][k] for k in H1H2[ds]["walking"] if k.startswith("shuffled_")}
                                | {"primary_auc": H1H2[ds]["walking"]["primary"]["auc"]} for ds in ("pie", "jaad")}

# ------------------------------------------------------------------ A4.4 cue constancy within test clips
A44 = {}
for ds in ("pie", "jaad"):
    lab = cues_pie["test"] if ds == "pie" else cj
    A44[ds] = {}
    for c in CUES:
        col = TRUE_PIE[c] if ds == "pie" else c
        gb = lab.groupby("clip")[col]
        nun, size = gb.nunique(), gb.size()
        multi = size > 1
        A44[ds][c] = dict(n_clips=int(len(nun)), frac_constant=float((nun == 1).mean()), n_single_track_clips=int((~multi).sum()),
                          frac_constant_among_multi_track_clips=float((nun[multi] == 1).mean()) if multi.any() else None,
                          frac_tracks_in_constant_clips=float(lab[col].groupby(lab["clip"]).transform("nunique").eq(1).mean()),
                          majority_share_track_weighted=float(lab.groupby("clip")[col].agg(lambda v: max(v.mean(), 1 - v.mean()) * len(v)).sum() / len(lab)),
                          clip_mean_auc_in_sample=auc(lab[col].values.astype(int), lab[col].groupby(lab["clip"]).transform("mean").values),
                          shuffled_withinclip_at_primary=H1H2[ds][c].get("shuffled_withinclip_at_primary", {}).get("auc"),
                          shuffled_across_train_at_primary=H1H2[ds][c].get("shuffled_across_train_at_primary", {}).get("auc"),
                          primary_auc=H1H2[ds][c]["primary"]["auc"])
        a = A44[ds][c]
        say(f"A4.4 {ds} {c}: constant in {a['frac_constant']:.2f} of {a['n_clips']} clips ({a['n_single_track_clips']} single-track); "
            f"tracks in constant clips {a['frac_tracks_in_constant_clips']:.2f} | majority share {a['majority_share_track_weighted']:.2f} | "
            f"clip-mean AUC {a['clip_mean_auc_in_sample']:.3f} | shuffle within {a['shuffled_withinclip_at_primary']} across {a['shuffled_across_train_at_primary']}")
RES["A4_4_constancy"] = A44

# ------------------------------------------------------------------ A4.5 JAAD crosswalk
jv = pd.read_csv(os.path.join(JD, "data", "build", "cues_val.csv"), keep_default_na=False)
edges = [float(q) for q in jv.box_h_last.quantile([1 / 3, 2 / 3])]
terc = np.digitize(cj.box_h_last.values, edges)
y = cj.crosswalk.values.astype(int); p = PJ.crosswalk_primary.values; n = PJ.native_crosswalk.values
A45 = dict(resolution={int(k): int(v) for k, v in cj.img_w.value_counts().items()}, note_resolution="all JAAD test tracks are 1920x1080: no resolution split possible; "
           "no per-clip source field in the build tables",
           overall=dict(n=int(len(y)), prevalence=float(y.mean()), probe_auc=auc(y, p), native_auc=auc(y, n), probe_yes_rate=float((p > 0.5).mean()),
                        native_yes_rate=float((n > 0).mean()), probe_mean_p_pos=float(p[y == 1].mean()), probe_mean_p_neg=float(p[y == 0].mean()),
                        probe_acc_0p5=float(((p > 0.5) == y).mean()), native_acc_0=float(((n > 0) == y).mean()),
                        probe_acc_best_threshold=float(max(((p > t) == y).mean() for t in np.unique(p))),
                        auc_ci_probe=auc_ci(y, p, None, draws_jaad), auc_ci_native=auc_ci(y, n, None, draws_jaad)),
           tercile_edges_px_from_jaad_val=edges,
           by_tercile={int(t): dict(n=int((terc == t).sum()), prevalence=float(y[terc == t].mean()), probe_auc=auc(y[terc == t], p[terc == t]),
                                     native_auc=auc(y[terc == t], n[terc == t]), probe_yes_rate=float((p[terc == t] > 0.5).mean()),
                                     native_yes_rate=float((n[terc == t] > 0).mean())) for t in (0, 1, 2)},
           pie_test_reference=dict(prevalence=float(cues_pie["test"]["crosswalk_C"].mean()), probe_auc=H1H2["pie"]["crosswalk"]["primary"]["auc"],
                                   native_auc=H1H2["pie"]["crosswalk"]["native"]["auc"], probe_yes_rate=float((PP.crosswalk_primary > 0.5).mean())))
for k in ("scene_ped_crossing", "designated_raw"):
    if k in cj:
        A45[f"by_{k}"] = {str(v): dict(n=int((cj[k] == v).sum()), prevalence=float(y[cj[k].values == v].mean()),
                                       probe_auc=auc(y[cj[k].values == v], p[cj[k].values == v]), native_auc=auc(y[cj[k].values == v], n[cj[k].values == v]))
                          for v in sorted(cj[k].unique(), key=str)}
o = A45["overall"]
say(f"A4.5 JAAD crosswalk: prev {o['prevalence']:.3f} | AUC probe {o['probe_auc']:.3f} native {o['native_auc']:.3f} | yes probe {o['probe_yes_rate']:.3f} "
    f"native {o['native_yes_rate']:.3f} | acc probe {o['probe_acc_0p5']:.3f} (best-t {o['probe_acc_best_threshold']:.3f}) native {o['native_acc_0']:.3f} | "
    + " | ".join(f"T{t} n={v['n']} probe {v['probe_auc']:.3f} native {v['native_auc']:.3f}" for t, v in A45["by_tercile"].items()))
RES["A4_5_jaad_crosswalk"] = A45

RES["provenance"] = dict(script_sha256=sha_file(os.path.abspath(__file__)), frozen_probe_sha256=sha_file(os.path.join(H, "frozen_probe.json")),
                         stage5_predictions_sha256={sp: sha_file(os.path.join(S5, f"predictions_{sp}_probe.csv")) for sp in ("pie", "jaad")})
json.dump(RES, open(os.path.join(OUT6, "stage6_extra.json"), "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
pd.DataFrame(dict(track_id=ptr, oof_walking=OOF["walking"], oof_signal=OOF["signal"], oof_crosswalk=OOF["crosswalk"])).to_csv(
    os.path.join(OUT6, "oof_probe_train.csv"), index=False)
say("stage6_extra done")
