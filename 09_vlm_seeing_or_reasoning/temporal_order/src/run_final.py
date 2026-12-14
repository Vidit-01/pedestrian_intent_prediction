"""Final fit and test scoring with the selection frozen in results/selection[_box].json (prereg sections 4-5).
Trains each arm x 5 seeds on TRAIN with early stopping on VAL, scores standard test and phase-matched (PM) test.
  python temporal_order/src/run_final.py [--box]"""
import json, os, sys
import numpy as np, pandas as pd, torch
from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from readouts import *

BOX = "--box" in sys.argv
tag = "_box" if BOX else ""
sel = json.load(open(os.path.join(RES, f"selection{tag}.json")))
src, arms = sel["source"], (("pooled", "ordered") if BOX else ARMS)
TV = dict(np.load(os.path.join(CACHE, "feat_trainval.npz"), allow_pickle=True))
TE = dict(np.load(os.path.join(CACHE, "feat_test.npz"), allow_pickle=True))
perms = fixed_perms()
T = lambda a: torch.as_tensor(a)
Ztr, Zva = T(TV[f"train__{src}"]), T(TV[f"val__{src}"])
ytr, yva = TV["train__y"], TV["val__y"]
btr = T(TV["train__box"]) if BOX else None
bva = T(TV["val__box"]) if BOX else None
sets = {"std": (T(TE[f"test__{src}"]), TE["test__y"], T(TE["test__box"]) if BOX else None),
        "pm": (T(TE[f"pm__{src}"]), TE["pm__y"], T(TE["pm__box"]) if BOX else None)}
assert (TE["test__y"] == TE["pm__y"]).all() and (TE["test__peds"] == TE["pm__peds"]).all()
rng_r = np.random.default_rng(PERM_SEED + 1)
rand_perms = np.stack([rng_r.permutation(8) for _ in range(32)])   # sensitivity-only permutations


def job(arm, seed):
    m, va, ep = train(arm, Ztr, ytr, Zva, yva, GRID[sel["arm_cfg"][arm]], seed, perms, btr, bva)
    out = dict(arm=arm, seed=seed, val_auc=va, epoch=ep, scores={}, aucs={})
    for k, (Z, y, b) in sets.items():
        p = predict(m, Z, arm, perms if arm == "shuffled" else None, b)
        out["scores"][k] = p; out["aucs"][k] = float(roc_auc_score(y, p))
        if arm == "ordered" and not BOX:                      # sensitivity checks on the trained ordered model
            rev = predict(m, Z[:, torch.arange(7, -1, -1)], arm, None, b)
            rp = [predict(m, Z[:, T(q)], arm, None, b) for q in rand_perms]
            out["aucs"][k + "_reversed"] = float(roc_auc_score(y, rev))
            out["aucs"][k + "_permuted_mean_of_32"] = float(np.mean([roc_auc_score(y, q) for q in rp]))
            out["aucs"][k + "_permuted_prob_avg"] = float(roc_auc_score(y, np.mean(rp, 0)))
            out["scores"][k + "_reversed"] = rev
    return out


R = Parallel(n_jobs=8, verbose=5)(delayed(job)(a, s) for a in arms for s in SEEDS)
rows = [dict(arm=r["arm"], seed=r["seed"], val_auc=r["val_auc"], epoch=r["epoch"], **r["aucs"]) for r in R]
pd.DataFrame(rows).to_csv(os.path.join(RES, f"seed_aucs{tag}.csv"), index=False)
np.savez_compressed(os.path.join(RES, f"scores{tag}.npz"),
                    **{f"{r['arm']}|{r['seed']}|{k}": v for r in R for k, v in r["scores"].items()},
                    peds=TE["test__peds"], clip=TE["test__clip"], y=TE["test__y"], walking=TE["test__walking"], changed=TE["pm__changed"])
print(pd.DataFrame(rows).groupby("arm").mean(numeric_only=True).T.to_string())
