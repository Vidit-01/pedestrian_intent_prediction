"""PR-14 (user decision 10 Dec): added label-shuffle controls at each cue's FROZEN primary combination, no selection.
  global   : train labels permuted across all of PIE train (seed 0 = the control; seeds 1-19 descriptive spread)
  withinclip: the pre-registered within-clip permutation, but at the fixed primary combination (no best-of-26), seeds 0-19
Same pipeline as stage4_fit.py (scaler > PCA(256) > L2 LR, C by clip-grouped 5-fold CV). Train/val only.
Writes outputs/stage4/shuffle_controls.json."""
import json, os, sys, time
import numpy as np

sys.argv = [sys.argv[0], "--cues", "none"]          # import stage4_fit's definitions without running its cue loop
H = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(H, "stage4_fit.py"), encoding="utf-8").read()
src = src[:src.index("for cue in CUES:")]           # definitions, data and native-score setup only
ns = {"__file__": os.path.join(H, "stage4_fit.py")}
exec(compile(src, "stage4_fit_defs", "exec"), ns)
g = ns
SEEDS = range(20)
res = json.load(open(os.path.join(g["OUT"], "results.json")))
out = {}
for cue in ["walking", "signal", "crosswalk", "looking", "intersection"]:
    t0 = time.time()
    pr = res[cue]["primary"]; combo = (pr["loc"], pr["layer"], pr["fs"])
    ptr, pva, gtr = g["ptr"], g["pva"], g["gtr"]
    ytr = g["cues"]["train"][g["LABEL"][cue]].values.astype(int); yva = g["cues"]["val"][g["LABEL"][cue]].values.astype(int)
    want_tr = {g["key"](p, cue) for p in ptr} | {g["key"](p, g["VIS_CUE"][cue]) for p in ptr}
    want_va = {g["key"](p, cue) for p in pva} | {g["key"](p, g["VIS_CUE"][cue]) for p in pva}
    Ftr, Fva = g["load_feats"]("train", want_tr), g["load_feats"]("val", want_va)
    Xtr, Xva = g["matrix"](Ftr, ptr, cue, combo), g["matrix"](Fva, pva, cue, combo)
    del Ftr, Fva
    R = dict(combo=list(combo), primary_val_auc=pr["val_auc"], native_val_auc=res[cue]["native"]["val_auc"],
             global_=[], withinclip=[])
    for s in SEEDS:
        yg = np.random.default_rng(s).permutation(ytr)
        r, _, _ = g["fit_eval"](Xtr, yg, gtr, Xva, yva)
        R["global_"].append(dict(seed=s, val_auc=r["val_auc"], C=r["C"], changed=float((yg != ytr).mean())))
        yw = g["shuffle_within_clip"](ytr, gtr, s)
        r2, _, _ = g["fit_eval"](Xtr, yw, gtr, Xva, yva)
        R["withinclip"].append(dict(seed=s, val_auc=r2["val_auc"], C=r2["C"], changed=float((yw != ytr).mean())))
    for k in ["global_", "withinclip"]:
        a = np.array([x["val_auc"] for x in R[k]])
        R[k + "summary"] = dict(seed0=float(a[0]), mean=float(a.mean()), sd=float(a.std(ddof=1)), min=float(a.min()), max=float(a.max()))
    out[cue] = R
    g["say"](f"[shuffle {cue}] {combo} primary {pr['val_auc']:.3f} native {R['native_val_auc']:.3f} | global seed0 "
             f"{R['global_summary']['seed0']:.3f} (20 seeds {R['global_summary']['mean']:.3f}±{R['global_summary']['sd']:.3f}) | "
             f"within-clip fixed seed0 {R['withinclipsummary']['seed0']:.3f} (mean {R['withinclipsummary']['mean']:.3f}) | {(time.time()-t0)/60:.1f} min")
    json.dump(out, open(os.path.join(g["OUT"], "shuffle_controls.json"), "w"), indent=1, default=float)
g["say"]("shuffle controls done")
