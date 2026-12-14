"""Source and hyper-parameter selection on TRAIN and VAL only (prereg sections 3-4).
Opens cache/feat_trainval.npz only; no test file is read. Writes results/selection_grid.csv and results/selection.json.
  python temporal_order/src/select_source.py [--box]       (--box: selection for the box-motion arms, run only after the GO gate)"""
import json, os, sys, time
import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from readouts import *

BOX = "--box" in sys.argv
SRC = [s for s in SOURCES if s not in ("VIS@32", "VIS@36")]    # TO-02
FILE = os.path.join(CACHE, "feat_trainval.npz")
with np.load(FILE, allow_pickle=True) as z:
    assert not any(k.startswith(("test__", "pm__")) for k in z.files)
    ytr, yva = z["train__y"], z["val__y"]
perms = fixed_perms()
_D = None


def get_D():
    global _D
    if _D is None:
        with np.load(FILE, allow_pickle=True) as z:
            _D = {k: z[k] for k in z.files if k.endswith(("__ENC", "__box")) or "__VIS@" in k}
    return _D


def job(src, arm, ci, seed):
    t = time.time()
    D = get_D()
    Ztr, Zva = torch.as_tensor(D[f"train__{src}"]), torch.as_tensor(D[f"val__{src}"])
    btr = torch.as_tensor(D["train__box"]) if BOX else None
    bva = torch.as_tensor(D["val__box"]) if BOX else None
    m, a, ep = train(arm, Ztr, ytr, Zva, yva, GRID[ci], seed, perms, btr, bva)
    return dict(source=src, arm=arm, cfg=ci, wd=GRID[ci]["wd"], p=GRID[ci]["p"], seed=seed, val_auc=a, epoch=ep, sec=time.time() - t)


sources = [SRC[0]] if BOX else SRC            # box arms use the already selected source (see run_final)
if BOX:
    sel0 = json.load(open(os.path.join(RES, "selection.json")))
    sources = [sel0["source"]]
arms = ("pooled", "ordered") if BOX else ARMS
jobs = [(s, a, c, sd) for s in sources for a in arms for c in range(len(GRID)) for sd in SEEDS]
print(len(jobs), "runs", flush=True)
rows = Parallel(n_jobs=min(8, os.cpu_count() or 4), verbose=5)(delayed(job)(*j) for j in jobs)
df = pd.DataFrame(rows)
tag = "_box" if BOX else ""
df.to_csv(os.path.join(RES, f"selection_grid{tag}.csv"), index=False)

# per source and arm: best configuration by mean val AUC over the 5 seeds; source score = mean of the arm values
g = df.groupby(["source", "arm", "cfg"]).val_auc.mean().reset_index()
best = g.loc[g.groupby(["source", "arm"]).val_auc.idxmax()]
score = best.groupby("source").val_auc.mean()
out = dict(box=BOX, n_params=n_params(64 * 8 + (96 if BOX else 0)), seeds=SEEDS, grid=GRID,
           source_scores={s: float(v) for s, v in score.items()},
           per_source_arm={f"{r.source}|{r.arm}": dict(cfg=int(r.cfg), val_auc_mean=float(r.val_auc)) for r in best.itertuples()})
if not BOX:
    order = [s for s in SRC if s in score.index]
    win = max(order, key=lambda s: (round(score[s], 12), -order.index(s)))       # ties go to the earlier candidate
    out["source"] = win
    out["arm_cfg"] = {a: int(best[(best.source == win) & (best.arm == a)].cfg.iloc[0]) for a in ARMS}
else:
    out["source"] = sources[0]
    out["arm_cfg"] = {a: int(best[(best.source == sources[0]) & (best.arm == a)].cfg.iloc[0]) for a in arms}
json.dump(out, open(os.path.join(RES, f"selection{tag}.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
