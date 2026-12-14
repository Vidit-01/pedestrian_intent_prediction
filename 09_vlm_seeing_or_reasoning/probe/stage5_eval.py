"""Stage 5: frozen evaluation on PIE test and JAAD test (prereg_probe.md §5-§6). CPU part.
User decision 10 Dec (PR-15): proceed with every pass kept; sensitivity analysis reruns H1 and H3 without mismatched passes.

Applies the frozen Stage 4 objects (outputs/stage4/models/*.pkl, sha256-checked against frozen_probe.json) unchanged.
H2 layer curves: each of the 26 combinations is refitted on PIE train with the C chosen in Stage 4 (deterministic, same
pipeline); the refit of each frozen combination must reproduce the frozen object's test predictions exactly.
H3: S1 (R3-probe − R3(a)) here; P1 needs the R4-probe prompts scored on Kaggle, so this script writes those jobs
(and checks that the rebuilt R4(a) prompts equal the frozen TD5 / JR4 prompts byte for byte); stage5_p1.py finishes.
Writes outputs/stage5/{h1h2.json, h3_s1.json, predictions_*.csv, jobs_R4P_*.jsonl}.
"""
import glob, hashlib, json, os, pickle, sys, time
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, brier_score_loss

H3_ONLY = "--h3-only" in sys.argv
sys.argv = [sys.argv[0], "--cues", "none"]
H = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(H, "stage4_fit.py"), encoding="utf-8").read()
ns = {"__file__": os.path.join(H, "stage4_fit.py")}
exec(compile(src[:src.index("for cue in CUES:")], "stage4_fit_defs", "exec"), ns)
g = ns
P = os.path.dirname(H); SOR = os.path.join(P, "seeing_or_reasoning"); JD = os.path.join(P, "jaad")
sys.path.insert(0, os.path.join(SOR, "src")); sys.path.insert(0, os.path.join(SOR, "phase2b", "src"))
OUT = os.path.join(H, "outputs", "stage5"); os.makedirs(OUT, exist_ok=True)
FZ = json.load(open(os.path.join(H, "frozen_probe.json")))
SEL = FZ["selection"]["cues"]
RES4 = json.load(open(os.path.join(H, "outputs", "stage4", "results.json")))
CUES = ["walking", "signal", "crosswalk", "looking", "intersection"]
PRIMARY_CUES = ["walking", "signal", "crosswalk"]
JLABEL = {"walking": "walking", "looking": "looking", "intersection": "intersection", "crosswalk": "crosswalk", "signal": "signal"}
B, SEED = 2000, 0
LOG = open(os.path.join(OUT, "stage5_log.txt"), "a")
sig = lambda x: 1 / (1 + np.exp(-np.asarray(x, float)))


def say(*a):
    s = time.strftime("%H:%M:%S ") + " ".join(map(str, a)); print(s, flush=True); LOG.write(s + "\n"); LOG.flush()


# ------------------------------------------------------------------ statistics (prereg §6)
def boot_draws(clips):
    clips = np.asarray(clips); uc = np.unique(clips); mem = {c: np.flatnonzero(clips == c) for c in uc}
    rng = np.random.default_rng(SEED)
    return [np.concatenate([mem[c] for c in rng.choice(uc, len(uc))]) for _ in range(B)]


def auc(y, s):
    return float(roc_auc_score(y, s)) if len(set(y)) == 2 else np.nan


def auc_ci(y, s, clips, draws=None):
    y, s = np.asarray(y), np.asarray(s, float); draws = draws or boot_draws(clips)
    v = np.array([auc(y[i], s[i]) for i in draws if len(set(y[i])) == 2])
    return dict(auc=auc(y, s), ci=[float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))], n_boot=int(len(v)))


def diff_ci(y, a, b, clips, draws=None, closure_ref=None):
    """Paired clip bootstrap of AUC(a) − AUC(b); one-sided p = (1 + #{Δ* <= 0}) / (B + 1).
    closure_ref = (hi, lo) scores: also the closure (AUC a − AUC b) / (AUC hi − AUC lo) with its percentile CI."""
    y, a, b = np.asarray(y), np.asarray(a, float), np.asarray(b, float); draws = draws or boot_draws(clips)
    d, cl = [], []
    for i in draws:
        if len(set(y[i])) < 2:
            continue
        da = auc(y[i], a[i]) - auc(y[i], b[i]); d.append(da)
        if closure_ref is not None:
            den = auc(y[i], closure_ref[0][i]) - auc(y[i], closure_ref[1][i])
            cl.append(da / den if den != 0 else np.nan)
    d = np.array(d)
    r = dict(diff=auc(y, a) - auc(y, b), ci=[float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
             p_one_sided=float((1 + (d <= 0).sum()) / (B + 1)), n_boot=int(len(d)))
    if closure_ref is not None:
        den = auc(y, closure_ref[0]) - auc(y, closure_ref[1]); cl = np.array(cl); cl = cl[np.isfinite(cl)]
        r["closure"] = dict(value=r["diff"] / den, denominator=den, ci=[float(np.percentile(cl, 2.5)), float(np.percentile(cl, 97.5))])
    return r


def holm(ps):
    order = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (m - k) * ps[i])); adj[i] = run
    return adj.tolist()


def sha_file(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


# ------------------------------------------------------------------ data
cues_pie = {sp: pd.read_csv(os.path.join(SOR, f"cues_{sp}.csv")).sort_values(["clip", "track_id"]).set_index("track_id")
            for sp in ["train", "test"]}
cj = pd.read_csv(os.path.join(JD, "data", "build", "cues_test.csv"), keep_default_na=False).sort_values(["clip", "track_id"]).set_index("track_id")
ptr, pte, pj = list(cues_pie["train"].index), list(cues_pie["test"].index), list(cj.index)
gtr = cues_pie["train"]["clip"].values
say(f"PIE train {len(ptr)}, PIE test {len(pte)} ({cues_pie['test']['clip'].nunique()} clips), JAAD test {len(pj)} ({cj['clip'].nunique()} clips)")

# native perception scores, order-averaged at the frozen view (cached)
def native_pie(peds, cue):
    return g["native"]([os.path.join(SOR, "outputs", f"t_td3{x}", f"scores_TD3{x}_qwen.parquet") for x in "abc"], peds, cue)


JX = pd.concat([pd.read_parquet(os.path.join(JD, "outputs", f"jx{i}", f"scores_JX{i}_qwen.parquet")) for i in (1, 2, 3)]).drop_duplicates("key")
JXs = JX.set_index("key").s


def native_jaad(peds, cue):
    v = g["VIEW"][cue]
    return np.array([(JXs[f"{p}|P|{cue}|{v}|YN"] + JXs[f"{p}|P|{cue}|{v}|NY"]) / 2 for p in peds])


# mismatched passes (PR-12): stored extraction vs cached native score > 2e-2
MM = {}
for split, f in (("test", "outputs/test/passes_TEST.parquet"), ("jaad", "outputs/jaad_all/passes_JAAD_all.parquet")):
    d = pd.read_parquet(os.path.join(H, f))
    MM[split] = set(d.loc[d.d_cached.abs() > 2e-2, "key"])
say("mismatched passes: test", len(MM["test"]), "jaad", len(MM["jaad"]))


def mm_tracks(split, cue):
    """Tracks whose Q pass for this cue or VIS pass for its visual cue is mismatched."""
    ks = MM[split]
    return {k.split("|")[0] for k in ks if k.split("|")[2] in (cue, g["VIS_CUE"][cue])}


def mm_any(split):
    return {k.split("|")[0] for k in MM[split]}


# ------------------------------------------------------------------ probes on test / JAAD
def apply(obj, X, extra=None):
    Z = obj["scaler"].transform(X)
    if obj.get("pca") is not None:
        Z = obj["pca"].transform(Z)
    if extra is not None:
        Z = np.hstack([Z, obj["gscaler"].transform(extra)])
    return obj["lr"].predict_proba(Z)[:, 1]


H1H2 = dict(pie={}, jaad={})
REFIT = {}   # max |p_refit - p_frozen| per frozen combination (curves only; frozen objects are used for H1/H2/H3)
PRED = dict(pie=pd.DataFrame(index=pte), jaad=pd.DataFrame(index=pj))
draws_pie, draws_jaad = boot_draws(cues_pie["test"]["clip"].values), boot_draws(cj["clip"].values)
if H3_ONLY:
    for sp in PRED:
        PRED[sp] = pd.read_csv(os.path.join(OUT, f"predictions_{sp}_probe.csv"), index_col=0).loc[PRED[sp].index]
    say("H3 only: H1/H2 predictions reloaded")
else:
    for cue in CUES:
        t0 = time.time()
        ytr = cues_pie["train"][g["LABEL"][cue]].values.astype(int)
        yte = cues_pie["test"][g["LABEL"][cue]].values.astype(int)
        yj = cj[JLABEL[cue]].astype(int).values
        want = lambda peds: {g["key"](p, cue) for p in peds} | {g["key"](p, g["VIS_CUE"][cue]) for p in peds}
        Ftr = g["load_feats"]("train", want(ptr)); Fte = g["load_feats"]("test", want(pte)); Fj = g["load_feats"]("jaad_all", want(pj))
        assert len(Ftr) == len(want(ptr)) and len(Fte) == len(want(pte)) and len(Fj) == len(want(pj)), cue
        nte, nj = native_pie(pte, cue), native_jaad(pj, cue)
        PRED["pie"][f"native_{cue}"] = nte; PRED["jaad"][f"native_{cue}"] = nj
        # native + Platt (1-D LR on PIE train native scores), as in Stage 4
        ntr = g["native"](g["NAT"]["train"], ptr, cue)
        platt = LogisticRegression(C=1e6, max_iter=5000).fit(ntr[:, None], ytr)
        R = {"pie": dict(native=auc_ci(yte, nte, None, draws_pie)), "jaad": dict(native=auc_ci(yj, nj, None, draws_jaad))}
        for sp, y, n in (("pie", yte, nte), ("jaad", yj, nj)):
            pn = platt.predict_proba(n[:, None])[:, 1]
            R[sp]["native"].update(brier_platt=float(brier_score_loss(y, pn)), acc_platt=float(((pn > 0.5) == y).mean()),
                                   yes_rate_raw=float((n > 0).mean()), prevalence=float(y.mean()))
        # frozen objects
        frozen_p = {}
        for name in ["primary", "ENC_best", "VIS_best", "Q_best"]:
            fn = os.path.join(H, "outputs", "stage4", "models", f"{cue}_{name}.pkl")
            assert sha_file(fn) == SEL[cue]["model_sha256"][name], (cue, name)
            obj = pickle.load(open(fn, "rb")); combo = tuple(obj["combo"])
            pt, pjj = apply(obj, g["matrix"](Fte, pte, cue, combo)), apply(obj, g["matrix"](Fj, pj, cue, combo))
            frozen_p[name] = (combo, pt, pjj)
            PRED["pie"][f"{cue}_{name}"] = pt; PRED["jaad"][f"{cue}_{name}"] = pjj
            for sp, y, p, dr in (("pie", yte, pt, draws_pie), ("jaad", yj, pjj, draws_jaad)):
                R[sp][name] = dict(combo=list(map(str, combo)), **auc_ci(y, p, None, dr), brier=float(brier_score_loss(y, p)),
                                   acc=float(((p > 0.5) == y).mean()), yes_rate=float((p > 0.5).mean()))
        # H1 contrast per cue (Holm later), H2 differences
        for sp, y, nat, dr in (("pie", yte, nte, draws_pie), ("jaad", yj, nj, draws_jaad)):
            pp = PRED[sp][f"{cue}_primary"].values
            R[sp]["H1_primary_minus_native"] = diff_ci(y, pp, nat, None, dr)
            for a_ in ("ENC_best", "VIS_best"):
                R[sp][f"H2_{a_}_minus_Q_best"] = diff_ci(y, PRED[sp][f"{cue}_{a_}"].values, PRED[sp][f"{cue}_Q_best"].values, None, dr)
            # sensitivity: without tracks whose relevant pass is mismatched
            drop = mm_tracks("test" if sp == "pie" else "jaad", cue)
            peds = pte if sp == "pie" else pj
            keep = np.array([p not in drop for p in peds])
            cl = (cues_pie["test"] if sp == "pie" else cj)["clip"].values[keep]
            R[sp]["H1_sensitivity_no_mismatch"] = dict(n_dropped=int((~keep).sum()), **diff_ci(y[keep], pp[keep], nat[keep], cl))
        # H2 curves: refit every combination on train with its Stage 4 C; frozen combos must reproduce exactly
        curves = {"pie": [], "jaad": []}
        for r4 in RES4[cue]["grid"]:
            combo = (r4["loc"], r4["layer"], r4["fs"])
            Xtr = g["matrix"](Ftr, ptr, cue, combo)
            Ztr, (Zte, Zj), _ = g["fit_transform"](Xtr, [g["matrix"](Fte, pte, cue, combo), g["matrix"](Fj, pj, cue, combo)])
            m = g["lr"](r4["C"]).fit(Ztr, ytr)
            pt, pjj = m.predict_proba(Zte)[:, 1], m.predict_proba(Zj)[:, 1]
            for name, (fc, fpt, fpj) in frozen_p.items():
                if fc == combo:
                    dmax = float(max(np.abs(pt - fpt).max(), np.abs(pjj - fpj).max()))
                    REFIT.setdefault(cue, {})[name] = dmax
                    assert dmax <= 1e-4, f"refit != frozen for {cue} {name}: {dmax}"
            curves["pie"].append(dict(loc=combo[0], layer=combo[1], fs=combo[2], C=r4["C"], val_auc=r4["val_auc"], **auc_ci(yte, pt, None, draws_pie)))
            curves["jaad"].append(dict(loc=combo[0], layer=combo[1], fs=combo[2], C=r4["C"], val_auc=r4["val_auc"], **auc_ci(yj, pjj, None, draws_jaad)))
        for sp in curves:
            R[sp]["curves"] = curves[sp]
        # shuffled-label controls on test (refit, same protocol): pre-registered within-clip best-of-26 (selected on val),
        # and the PR-14 controls at the primary combination (across-train seed 0; within-clip seed 0)
        pr = SEL[cue]["primary"]; pcombo = (pr["loc"], pr["layer"], pr["fs"])
        shp = RES4[cue]["shuffled_primary"]; scombo = (shp["loc"], shp["layer"], shp["fs"])
        ctrl = {"withinclip_selected": (scombo, g["shuffle_within_clip"](ytr, gtr, 0)),
                "withinclip_at_primary": (pcombo, g["shuffle_within_clip"](ytr, gtr, 0)),
                "across_train_at_primary": (pcombo, np.random.default_rng(0).permutation(ytr))}
        for nm, (combo, ysh) in ctrl.items():
            Xtr = g["matrix"](Ftr, ptr, cue, combo)
            C, _, _, _ = g["cv_select_C"](Xtr, ysh, gtr)
            Ztr, (Zte, Zj), _ = g["fit_transform"](Xtr, [g["matrix"](Fte, pte, cue, combo), g["matrix"](Fj, pj, cue, combo)])
            m = g["lr"](C).fit(Ztr, ysh)
            R["pie"][f"shuffled_{nm}"] = dict(combo=list(map(str, combo)), C=C, auc=auc(yte, m.predict_proba(Zte)[:, 1]))
            R["jaad"][f"shuffled_{nm}"] = dict(combo=list(map(str, combo)), C=C, auc=auc(yj, m.predict_proba(Zj)[:, 1]))
        # box-motion baselines (walking)
        if cue == "walking":
            Gte = lambda cols: cues_pie["test"][cols].values.astype(float)
            Gj = cj[g["G6"]].values.astype(float)
            Xte_p, Xj_p = g["matrix"](Fte, pte, cue, pcombo), g["matrix"](Fj, pj, cue, pcombo)
            for gname, cols in (("G10", g["G10"]), ("G6", g["G6"])):
                for nm in (gname, f"primary+{gname}"):
                    fn = os.path.join(H, "outputs", "stage4", "models", f"walking_{nm}.pkl")
                    assert sha_file(fn) == SEL[cue]["model_sha256"][nm], nm
                    obj = pickle.load(open(fn, "rb"))
                    pt = apply(obj, Gte(cols)) if nm == gname else apply(obj, Xte_p, Gte(cols))
                    PRED["pie"][f"walking_{nm}"] = pt
                    R["pie"][nm] = dict(**auc_ci(yte, pt, None, draws_pie), brier=float(brier_score_loss(yte, pt)))
                    if gname == "G6":
                        pjj = apply(obj, Gj) if nm == gname else apply(obj, Xj_p, Gj)
                        PRED["jaad"][f"walking_{nm}"] = pjj
                        R["jaad"][nm] = dict(**auc_ci(yj, pjj, None, draws_jaad), brier=float(brier_score_loss(yj, pjj)))
                R["pie"][f"primary_minus_{gname}"] = diff_ci(yte, PRED["pie"]["walking_primary"].values, PRED["pie"][f"walking_{gname}"].values, None, draws_pie)
                R["pie"][f"primary+{gname}_minus_{gname}"] = diff_ci(yte, PRED["pie"][f"walking_primary+{gname}"].values, PRED["pie"][f"walking_{gname}"].values, None, draws_pie)
            R["jaad"]["primary_minus_G6"] = diff_ci(yj, PRED["jaad"]["walking_primary"].values, PRED["jaad"]["walking_G6"].values, None, draws_jaad)
            R["jaad"]["primary+G6_minus_G6"] = diff_ci(yj, PRED["jaad"]["walking_primary+G6"].values, PRED["jaad"]["walking_G6"].values, None, draws_jaad)
        # scale terciles (secondary, PIE): probe vs native
        terc = np.digitize(cues_pie["test"]["box_h_last"].values, json.load(open(os.path.join(SOR, "frozen.json")))["tercile_edges_px"])
        R["pie"]["by_tercile"] = {int(t): dict(primary=auc(yte[terc == t], PRED["pie"][f"{cue}_primary"].values[terc == t]),
                                               native=auc(yte[terc == t], nte[terc == t]), n=int((terc == t).sum())) for t in (0, 1, 2)}
        for sp in ("pie", "jaad"):
            H1H2[sp][cue] = R[sp]
        say(f"[{cue}] PIE test primary {R['pie']['primary']['auc']:.3f} vs native {R['pie']['native']['auc']:.3f} | "
            f"JAAD {R['jaad']['primary']['auc']:.3f} vs {R['jaad']['native']['auc']:.3f} | {(time.time() - t0) / 60:.1f} min")
        del Ftr, Fte, Fj

    for sp in ("pie", "jaad"):
        ps = [H1H2[sp][c]["H1_primary_minus_native"]["p_one_sided"] for c in PRIMARY_CUES]
        for c, a in zip(PRIMARY_CUES, holm(ps)):
            H1H2[sp][c]["H1_primary_minus_native"]["p_holm"] = a
        ps = [H1H2[sp][c]["H1_sensitivity_no_mismatch"]["p_one_sided"] for c in PRIMARY_CUES]
        for c, a in zip(PRIMARY_CUES, holm(ps)):
            H1H2[sp][c]["H1_sensitivity_no_mismatch"]["p_holm"] = a
    H1H2["refit_vs_frozen_max_abs_p"] = REFIT
    json.dump(H1H2, open(os.path.join(OUT, "h1h2.json"), "w"), indent=1, default=float)
    for sp in PRED:
        PRED[sp].to_csv(os.path.join(OUT, f"predictions_{sp}_probe.csv"))
    say("H1/H2 written")

# ------------------------------------------------------------------ H3 (S1 here; P1 jobs)
from prompts import perceived_control, text_prompt  # noqa: E402
from control2 import COLS2, text2  # noqa: E402
from stageB import fit_lr_grouped  # noqa: E402
S1 = {}
# --- PIE: frozen R1 (3-level, primary) and R1-2L (Phase 2b procedure, alongside)
AP = pd.read_csv(os.path.join(SOR, "analysis_predictions_test.csv"), keep_default_na=False).set_index("track_id").loc[pte]
M = pickle.load(open(os.path.join(SOR, "stageB_models.pkl"), "rb"))
pp = PRED["pie"]
ctl_probe = np.array([perceived_control(a, b) for a, b in zip(pp.signal_primary, pp.crosswalk_primary)])
Xa = np.column_stack([AP.p_walking, AP.p_looking, AP.p_intersection, (AP.control_hat == 1), (AP.control_hat == 2)]).astype(float)
R3a = M["R1_cues"].predict_proba(Xa)[:, 1]
assert np.allclose(R3a, AP.R3.values, atol=1e-12), "R3(a) rebuild != frozen analysis"
Xp = np.column_stack([pp.walking_primary, AP.p_looking, AP.p_intersection, ctl_probe == 1, ctl_probe == 2]).astype(float)
R3p = M["R1_cues"].predict_proba(Xp)[:, 1]
trc = pd.read_csv(os.path.join(SOR, "cues_train.csv"), keep_default_na=False); trc["control_any"] = (trc.control > 0).astype(int)
m2, _ = fit_lr_grouped(trc[COLS2].values.astype(float), trc.label.values, trc["clip"].values)
C2P = pd.read_csv(os.path.join(SOR, "phase2b", "control2_test_predictions.csv")).set_index("track_id").loc[pte]
cany_a = (AP.control_hat.values > 0).astype(float)
R3a_2L = m2.predict_proba(np.column_stack([AP.p_walking, AP.p_looking, AP.p_intersection, cany_a]))[:, 1]
assert np.allclose(R3a_2L, C2P.R3_2L.values, atol=1e-12), "R3-2L rebuild != Phase 2b"
R3p_2L = m2.predict_proba(np.column_stack([pp.walking_primary, AP.p_looking, AP.p_intersection, (ctl_probe > 0).astype(float)]))[:, 1]
y, cl = AP.label.values.astype(int), AP["clip"].values
S1["pie"] = dict(
    R1=auc_ci(y, AP.R1_cues.values, None, draws_pie), R3_a=auc_ci(y, R3a, None, draws_pie), R3_probe=auc_ci(y, R3p, None, draws_pie),
    S1=diff_ci(y, R3p, R3a, None, draws_pie, closure_ref=(AP.R1_cues.values, R3a)),
    alongside_2L=dict(R1_2L=auc_ci(y, C2P.R1_2L.values, None, draws_pie), R3_a_2L=auc_ci(y, R3a_2L, None, draws_pie),
                      R3_probe_2L=auc_ci(y, R3p_2L, None, draws_pie),
                      S1_2L=diff_ci(y, R3p_2L, R3a_2L, None, draws_pie, closure_ref=(C2P.R1_2L.values, R3a_2L))),
    perceived_changes=dict(walking=int(((pp.walking_primary > 0.5).astype(int) != AP.walking_hat.values).sum()),
                           control=int((ctl_probe != AP.control_hat.values).sum()),
                           control_any=int(((ctl_probe > 0) != (AP.control_hat.values > 0)).sum())))
keep = np.array([p not in mm_any("test") for p in pte])
S1["pie"]["S1_sensitivity_no_mismatch"] = dict(n_dropped=int((~keep).sum()), **diff_ci(y[keep], R3p[keep], R3a[keep], cl[keep]))
PRED["pie"]["R3_probe"], PRED["pie"]["R3_probe_2L"], PRED["pie"]["control_probe"] = R3p, R3p_2L, ctl_probe
# R4-probe jobs (PIE): frozen R4 template (3-level, primary) + 2-level template (alongside); both speeds, both orders.
rows = {json.loads(l)["ped"]: json.loads(l) for l in open(os.path.join(SOR, "outputs", "samples_all", "samples_test_S1.jsonl"))}
td5 = {json.loads(l)["key"]: json.loads(l)["text"] for l in open(os.path.join(SOR, "jobs", "jobs_D5_test.jsonl"))}
c2l = {json.loads(l)["key"]: json.loads(l)["text"] for l in open(os.path.join(SOR, "jobs", "jobs_C2L_test.jsonl"))}
jobs, n_eq, n_eq2 = [], 0, 0
for i, pid in enumerate(pte):
    ca = dict(walking=int(AP.walking_hat.iloc[i]), looking=int(AP.looking_hat.iloc[i]), intersection=int(AP.intersection_hat.iloc[i]),
              control=int(AP.control_hat.iloc[i]))
    cp = dict(ca, walking=int(pp.walking_primary.iloc[i] > 0.5), control=int(ctl_probe[i]))
    for speed in (True, False):
        for order in ("YN", "NY"):
            v0, v1 = rows[pid]["v0"], rows[pid]["v1"]
            ta = text_prompt(ca, speed, order, v0, v1)
            assert ta == td5[f"{pid}|R4|perceived|sp{int(speed)}|{order}"], pid
            n_eq += 1
            ta2 = text2(dict(ca, control_any=int(ca["control"] > 0)), speed, order, v0, v1)
            assert ta2 == c2l[f"{pid}|C2L|perceived2|sp{int(speed)}|{order}"], pid
            n_eq2 += 1
            for var, c, txt in (("probe3", cp, text_prompt(cp, speed, order, v0, v1)),
                                ("probe2", dict(cp, control_any=int(cp["control"] > 0)), text2(dict(cp, control_any=int(cp["control"] > 0)), speed, order, v0, v1)),
                                ("native3", ca, ta), ("native2", dict(ca, control_any=int(ca["control"] > 0)), ta2)):
                jobs.append(dict(key=f"{pid}|R4P|{var}|sp{int(speed)}|{order}", ped=pid, cond="R4P", variant=var, speed=speed,
                                 order=order, kind="text", view=None, cues=c, text=txt))
with open(os.path.join(OUT, "jobs_R4P_pie_test.jsonl"), "w", encoding="utf-8") as f:
    for j in jobs:
        f.write(json.dumps(j) + "\n")
S1["pie"]["r4_prompt_rebuild"] = dict(td5_equal=f"{n_eq}/{n_eq}", c2l_equal=f"{n_eq2}/{n_eq2}", n_jobs=len(jobs))
say(f"PIE S1 {S1['pie']['S1']['diff']:+.3f} {S1['pie']['S1']['ci']} | R4 rebuild TD5 {n_eq}/{n_eq}, C2L {n_eq2}/{n_eq2} | jobs {len(jobs)}")

# --- JAAD: R1 (2L primary) and R1-3L refitted by the JAAD procedure on JAAD train; must reproduce the frozen predictions
sys.path.insert(0, os.path.join(JD, "src")); sys.path.insert(0, os.path.join(P, "src"))
import importlib.util  # noqa: E402
spec = importlib.util.spec_from_file_location("jobs_jaad", os.path.join(JD, "src", "jobs.py")); JJ = importlib.util.module_from_spec(spec)
sys_argv = sys.argv; sys.argv = [sys.argv[0]]; spec.loader.exec_module(JJ); sys.argv = sys_argv
jtr = pd.read_csv(os.path.join(JD, "data", "build", "cues_train.csv"), keep_default_na=False)
jtr["ctrl1"], jtr["ctrl2"] = (jtr.control == 1).astype(int), (jtr.control == 2).astype(int)
X2, X3 = ["walking", "looking", "intersection", "control_any"], ["walking", "looking", "intersection", "ctrl1", "ctrl2"]
R1j, _ = fit_lr_grouped(jtr[X2].values.astype(float), jtr.label.values, jtr["clip"].values)
R13j, _ = fit_lr_grouped(jtr[X3].values.astype(float), jtr.label.values, jtr["clip"].values)
JP = pd.read_csv(os.path.join(JD, "results", "predictions_test.csv"), keep_default_na=False).set_index("track_id").loc[pj]
assert np.allclose(R1j.predict_proba(JP[X2].values.astype(float))[:, 1], JP.R1.values, atol=1e-12)
sj = {c: native_jaad(pj, c) for c in CUES}
ya = {c: (sj[c] > 0).astype(int) for c in CUES}
ctl_a = np.where(ya["signal"] == 1, 2, np.where(ya["crosswalk"] == 1, 1, 0))
Ia = np.column_stack([sig(sj["walking"]), sig(sj["looking"]), sig(sj["intersection"]), (ctl_a > 0)]).astype(float)
R3aj = R1j.predict_proba(Ia)[:, 1]
assert np.allclose(R3aj, JP.R3_a.values, atol=1e-12), "JAAD R3_a rebuild != frozen"
pj_ = PRED["jaad"]
ctl_pj = np.where(pj_.signal_primary.values > 0.5, 2, np.where(pj_.crosswalk_primary.values > 0.5, 1, 0))
R3pj = R1j.predict_proba(np.column_stack([pj_.walking_primary, sig(sj["looking"]), sig(sj["intersection"]), (ctl_pj > 0)]).astype(float))[:, 1]
R3aj3 = R13j.predict_proba(np.column_stack([sig(sj["walking"]), sig(sj["looking"]), sig(sj["intersection"]), ctl_a == 1, ctl_a == 2]).astype(float))[:, 1]
assert np.allclose(R3aj3, JP.R3_a_3L.values, atol=1e-12)
R3pj3 = R13j.predict_proba(np.column_stack([pj_.walking_primary, sig(sj["looking"]), sig(sj["intersection"]), ctl_pj == 1, ctl_pj == 2]).astype(float))[:, 1]
yj, clj = JP.label.values.astype(int), JP["clip"].values
S1["jaad"] = dict(R1=auc_ci(yj, JP.R1.values, None, draws_jaad), R3_a=auc_ci(yj, R3aj, None, draws_jaad),
                  R3_probe=auc_ci(yj, R3pj, None, draws_jaad),
                  S1=diff_ci(yj, R3pj, R3aj, None, draws_jaad, closure_ref=(JP.R1.values, R3aj)),
                  alongside_3L=dict(R1_3L=auc_ci(yj, JP.R1_3L.values, None, draws_jaad), R3_a_3L=auc_ci(yj, R3aj3, None, draws_jaad),
                                    R3_probe_3L=auc_ci(yj, R3pj3, None, draws_jaad),
                                    S1_3L=diff_ci(yj, R3pj3, R3aj3, None, draws_jaad, closure_ref=(JP.R1_3L.values, R3aj3))),
                  perceived_changes=dict(walking=int(((pj_.walking_primary.values > 0.5).astype(int) != ya["walking"]).sum()),
                                         control_any=int(((ctl_pj > 0) != (ctl_a > 0)).sum()), control=int((ctl_pj != ctl_a).sum())))
keepj = np.array([p not in mm_any("jaad") for p in pj])
S1["jaad"]["S1_sensitivity_no_mismatch"] = dict(n_dropped=int((~keepj).sum()), **diff_ci(yj[keepj], R3pj[keepj], R3aj[keepj], clj[keepj]))
PRED["jaad"]["R3_probe"], PRED["jaad"]["R3_probe_3L"], PRED["jaad"]["control_probe"] = R3pj, R3pj3, ctl_pj
jrows = {json.loads(l)["ped"]: json.loads(l) for l in open(os.path.join(JD, "data", "build", "samples_test_S1.jsonl"))}
jr4 = {json.loads(l)["key"]: json.loads(l)["text"] for l in open(os.path.join(JD, "jobs", "jobs_JR4_test.jsonl"))}
jobs, n_eq = [], 0
for i, pid in enumerate(pj):
    st = jrows[pid]["veh_states"]
    ca = dict(walking=int(ya["walking"][i]), looking=int(ya["looking"][i]), intersection=int(ya["intersection"][i]),
              control=int(ctl_a[i]), control_any=int(ctl_a[i] > 0))
    cp = dict(ca, walking=int(pj_.walking_primary.iloc[i] > 0.5), control=int(ctl_pj[i]), control_any=int(ctl_pj[i] > 0))
    for lv in (2, 3):
        for speed in (True, False):
            for order in ("YN", "NY"):
                ta = JJ.text_prompt(ca, lv, speed, order, st)
                assert ta == jr4[f"{pid}|R4|a_{lv}L|sp{int(speed)}|{order}"], pid
                n_eq += 1
                for var, c, txt in ((f"probe{lv}", cp, JJ.text_prompt(cp, lv, speed, order, st)), (f"native{lv}", ca, ta)):
                    jobs.append(dict(key=f"{pid}|R4P|{var}|sp{int(speed)}|{order}", ped=pid, cond="R4P", variant=var, levels=lv,
                                     speed=speed, order=order, kind="text", view=None, cues=c, text=txt))
with open(os.path.join(OUT, "jobs_R4P_jaad_test.jsonl"), "w", encoding="utf-8") as f:
    for j in jobs:
        f.write(json.dumps(j) + "\n")
S1["jaad"]["r4_prompt_rebuild"] = dict(jr4_equal=f"{n_eq}/{n_eq}", n_jobs=len(jobs))
say(f"JAAD S1 {S1['jaad']['S1']['diff']:+.3f} {S1['jaad']['S1']['ci']} | JR4 rebuild {n_eq}/{n_eq} | jobs {len(jobs)}")
json.dump(S1, open(os.path.join(OUT, "h3_s1.json"), "w"), indent=1, default=float)
for sp in PRED:
    PRED[sp].to_csv(os.path.join(OUT, f"predictions_{sp}_probe.csv"))
json.dump(dict(script_sha256=sha_file(os.path.abspath(__file__)), frozen_probe_sha256=sha_file(os.path.join(H, "frozen_probe.json"))),
          open(os.path.join(OUT, "stage5_provenance.json"), "w"), indent=1)
say("done")
