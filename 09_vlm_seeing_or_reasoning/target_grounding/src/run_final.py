"""Final fit (train, early stop on val) and test scoring with the frozen selection. Reads cache/xv_test.npz (built after the commit)."""
import json, os, sys
import numpy as np, pandas as pd, torch
from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tgcommon import *
from readout import *

sel = json.load(open(os.path.join(RES, "selection.json"))); src = sel["source"]
TV = dict(np.load(os.path.join(CACHE, "xv_trainval.npz"))); TE = dict(np.load(os.path.join(CACHE, "xv_test.npz")))
w = TV["train__wtrue"]; ms = (w.mean(), w.std())
def inp(d, sp, arm):
    X = np.concatenate([d[f"{sp}__person__{src}"], d[f"{sp}__scene__{src}"]], 1)
    if arm == "augmented": X = np.concatenate([X, d[f"{sp}__walk"][:, None]], 1)
    if arm == "oracle":
        wt = d[f"{sp}__wtrue"] if f"{sp}__wtrue" in d else d["wtrue_" + sp]
        X = np.concatenate([X, ((wt - ms[0]) / ms[1])[:, None]], 1)
    return torch.as_tensor(X.astype(np.float32))
ARMS = ("baseline", "augmented", "oracle"); y = TE["y"]
def job(arm, seed):
    m, va, ep = train(inp(TV, "train", arm), TV["train__y"], inp(TV, "val", arm), TV["val__y"], GRID[sel["arm_cfg"][arm]], seed)
    sc = {k: predict(m, inp(TE, k, arm)) for k in ("std", "pm")}
    return dict(arm=arm, seed=seed, val_auc=va, epoch=ep, scores=sc, aucs={k: float(roc_auc_score(y, v)) for k, v in sc.items()})
R = Parallel(n_jobs=4, verbose=5)(delayed(job)(a, s) for a in ARMS for s in SEEDS)
df = pd.DataFrame([dict(arm=r["arm"], seed=r["seed"], val_auc=r["val_auc"], epoch=r["epoch"], **r["aucs"]) for r in R])
df.to_csv(os.path.join(RES, "seed_aucs.csv"), index=False)
np.savez_compressed(os.path.join(RES, "scores.npz"), **{f"{r['arm']}|{r['seed']}|{k}": v for r in R for k, v in r["scores"].items()},
                    peds=TE["peds"], clip=TE["clip"], y=y, changed=TE["changed"], wtrue_std=TE["wtrue_std"], wtrue_pm=TE["wtrue_pm"],
                    walk_std=TE["std__walk"], walk_pm=TE["pm__walk"])
print(df.groupby("arm")[["val_auc", "std", "pm"]].mean())
