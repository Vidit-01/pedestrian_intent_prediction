"""Do cached group vectors carry position / earlier-group context? TRAIN and VAL only (no test).
Predict the group index (0..7) from a single group vector (multinomial logistic regression, fit on train, scored on val).
Variants: raw vector; per-track mean removed (what a shuffled readout cannot use as 'pooled' content);
Kendall tau of the order recovered per val track (argsort of expected index)."""
import json, os, sys
import numpy as np
from scipy.stats import kendalltau
from sklearn.linear_model import LogisticRegression
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *

D = np.load(os.path.join(CACHE, "feat_trainval.npz"), allow_pickle=True)
out = {}
for src in [s for s in SOURCES if s not in ("VIS@32", "VIS@36")]:
    r = {}
    for name, f in (("raw", lambda Z: Z), ("track_mean_removed", lambda Z: Z - Z.mean(1, keepdims=True))):
        Ztr, Zva = f(D[f"train__{src}"]), f(D[f"val__{src}"])
        n, g, d = Ztr.shape
        clf = LogisticRegression(max_iter=300, C=0.1).fit(Ztr.reshape(-1, d), np.tile(np.arange(g), n))
        P = clf.predict_proba(Zva.reshape(-1, d)).reshape(len(Zva), g, g)
        acc = float((P.argmax(-1) == np.arange(g)).mean())
        ev = (P * np.arange(g)).sum(-1)                      # expected index per group
        taus = [kendalltau(np.arange(g), e)[0] for e in ev]
        r[name] = dict(group_index_acc=acc, chance=1 / g, kendall_tau_mean=float(np.nanmean(taus)))
    out[src] = r
    print(src, json.dumps(r), flush=True)
json.dump(out, open(os.path.join(RES, "position_info.json"), "w"), indent=1)
