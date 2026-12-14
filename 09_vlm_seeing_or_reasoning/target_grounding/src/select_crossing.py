"""Source and hyper-parameter selection for the crossing heads, TRAIN and VAL only (prereg section 4).
Source = best BASELINE-arm mean val AUC (never looks at the augmented arm); each arm gets its own best config.
The oracle diagnostic arm is tuned the same way but never influences the source."""
import json, os, sys, time
import numpy as np, pandas as pd, torch
from joblib import Parallel, delayed
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tgcommon import *
from readout import *

FILE = os.path.join(CACHE, "xv_trainval.npz")
with np.load(FILE) as z:
    assert not any(k.startswith(("std__", "pm__", "test__")) for k in z.files)
SRC = json.load(open(os.path.join(RES, "feature_build.json")))["sources"]
ARMS = ("baseline", "augmented", "oracle")
_D = None
def D():
    global _D
    if _D is None:
        with np.load(FILE) as z: _D = {k: z[k] for k in z.files}
    return _D

def inp(d, sp, src, arm, mu_sd):
    X = np.concatenate([d[f"{sp}__person__{src}"], d[f"{sp}__scene__{src}"]], 1)
    if arm == "augmented": X = np.concatenate([X, d[f"{sp}__walk"][:, None]], 1)
    if arm == "oracle": X = np.concatenate([X, ((d[f"{sp}__wtrue"] - mu_sd[0]) / mu_sd[1])[:, None]], 1)
    return torch.as_tensor(X.astype(np.float32))

def job(src, arm, ci, seed):
    d = D(); t = time.time(); w = d["train__wtrue"]; ms = (w.mean(), w.std())
    m, a, ep = train(inp(d, "train", src, arm, ms), d["train__y"], inp(d, "val", src, arm, ms), d["val__y"], GRID[ci], seed)
    return dict(source=src, arm=arm, cfg=ci, seed=seed, val_auc=a, epoch=ep, sec=time.time() - t)

jobs = [(s, a, c, sd) for s in SRC for a in ARMS for c in range(len(GRID)) for sd in SEEDS]
print(len(jobs), "runs", flush=True)
df = pd.DataFrame(Parallel(n_jobs=4, verbose=5)(delayed(job)(*j) for j in jobs))
df.to_csv(os.path.join(RES, "selection_grid.csv"), index=False)
g = df.groupby(["source", "arm", "cfg"]).val_auc.mean().reset_index()
best = g.loc[g.groupby(["source", "arm"]).val_auc.idxmax()]
bb = best[best.arm == "baseline"].set_index("source").val_auc
win = max(SRC, key=lambda s: (round(bb[s], 12), -SRC.index(s)))
out = dict(sources=SRC, baseline_val_by_source={s: float(v) for s, v in bb.items()}, source=win,
           arm_cfg={a: int(best[(best.source == win) & (best.arm == a)].cfg.iloc[0]) for a in ARMS},
           arm_val={a: float(best[(best.source == win) & (best.arm == a)].val_auc.iloc[0]) for a in ARMS},
           per_source_arm={f"{r.source}|{r.arm}": dict(cfg=int(r.cfg), val=float(r.val_auc)) for r in best.itertuples()},
           params=dict(baseline=n_params(128), augmented=n_params(129), oracle=n_params(129)), grid=GRID, seeds=SEEDS)
json.dump(out, open(os.path.join(RES, "selection.json"), "w"), indent=1); print(json.dumps(out, indent=1))
