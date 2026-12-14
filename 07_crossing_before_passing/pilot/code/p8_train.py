"""Phase 1: 5-seed training (E-GRU only) under the repaired typing. Frozen by phase2_config.json."""
import os, time, json
import numpy as np, pandas as pd, torch
from common import *
import p2_train as P2

PRED = os.path.join(WORK, "preds_p8"); os.makedirs(PRED, exist_ok=True)
P2.PRED = PRED
SEEDS = [0, 1, 2, 3, 4]
FS = {"F0": [7, 8, 3, 6], "F1": [0, 1, 2, 3, 4, 5, 6], "F2": list(range(9)),
      "G_ego": [7, 8], "G_hgt": [3, 6], "G_xyv": [0, 1, 4, 5]}
LOG = open(os.path.join(WORK, "p8_log.txt"), "a")
def log(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.write(s + "\n"); LOG.flush()

X = np.load(os.path.join(WORK, "pp_pie_X.npy")); m = pd.read_parquet(os.path.join(ROOT, "pp_pie.parquet"))
Xw = np.load(os.path.join(WORK, "win_pie_X.npy")); mw = pd.read_parquet(os.path.join(ROOT, "windows_pie.parquet"))
Xm = np.load(os.path.join(WORK, "match_match_X.npy")); mm = pd.read_parquet(os.path.join(WORK, "match_match_meta.parquet"))
tr, va, te = [(m.split == s).values for s in ("train", "val", "test")]
std = mw.kind == "std"
wtr, wva, wte = [((mw.split == s) & std).values for s in ("train", "val", "test")]
mtr, mva, mte = [(mm.split == s).values for s in ("train", "val", "test")]
y_lm = (m.delta == 1).values.astype(np.float32); y_lm2 = ((m.delta == 1) & (m["T"] <= 10)).values.astype(np.float32)
tg = {h: (P2.targets(m[tr], h), P2.targets(m[va], h)) for h in ("cr",)}


def save(name, net, sets, head):
    d = {}
    for k, Xs in sets.items():
        o = P2.predict(net, Xs)
        if head in ("bstd", "blm", "blm2", "bstdM"):
            z = o[:, 0].cpu().numpy(); d[k + "_z"] = z; d[k + "_p"] = 1 / (1 + np.exp(-z))
        else:
            f1, f2 = P2.cif(head, o); d[k + "_F1"] = f1.cpu().numpy().astype(np.float32); d[k + "_F2"] = f2.cpu().numpy().astype(np.float32)
    np.savez_compressed(os.path.join(PRED, name + ".npz"), **d)


t0 = time.time()
for fs, idx in FS.items():
    def prep(A, ref_mask_X):
        mu = ref_mask_X[..., idx].reshape(-1, len(idx)).mean(0); sd = ref_mask_X[..., idx].reshape(-1, len(idx)).std(0) + 1e-6
        return lambda B: torch.tensor((B[..., idx] - mu) / sd, dtype=torch.float32)
    f_lm = prep(None, X[tr]); f_w = prep(None, Xw[wtr]); f_m = prep(None, Xm[mtr])
    for seed in SEEDS:
        heads = ["bstd"] if fs.startswith("G_") else ["bstd", "blm", "blm2", "cr"]
        for head in heads:
            name = f"p8_{head}_GRU_{fs}_s{seed}"
            if os.path.exists(os.path.join(PRED, name + ".npz")): continue
            if head == "bstd":   # window-trained: standardise with window train stats
                sets = {"lm": f_w(X[te]), "std": f_w(Xw[wte]), "mt": f_w(Xm[mte])}
                net, best, ep = P2.fit("GRU", "bstd", len(idx), f_w(Xw[wtr]), mw.y[wtr].values, f_w(Xw[wva]), mw.y[wva].values, seed)
            else:                # landmark-trained: standardise with landmark train stats
                sets = {"lm": f_lm(X[te]), "std": f_lm(Xw[wte]), "mt": f_lm(Xm[mte])}
                if head in ("blm", "blm2"):
                    yy = y_lm if head == "blm" else y_lm2
                    net, best, ep = P2.fit("GRU", head, len(idx), f_lm(X[tr]), yy[tr], f_lm(X[va]), yy[va], seed)
                else:
                    net, best, ep = P2.fit("GRU", "cr", len(idx), f_lm(X[tr]), None, f_lm(X[va]), None, seed, tg["cr"][0], tg["cr"][1])
            save(name, net, sets, head); log(f"{name} best={best:.4f} ep={ep} t={time.time()-t0:.0f}s")
        # matched-trained B-std (phase control retrained on matched windows)
        name = f"p8_bstdM_GRU_{fs}_s{seed}"
        if not os.path.exists(os.path.join(PRED, name + ".npz")):
            sets = {"lm": f_m(X[te]), "std": f_m(Xw[wte]), "mt": f_m(Xm[mte])}
            net, best, ep = P2.fit("GRU", "bstd", len(idx), f_m(Xm[mtr]), mm.y[mtr].values, f_m(Xm[mva]), mm.y[mva].values, seed)
            save(name, net, sets, "bstdM"); log(f"{name} best={best:.4f} ep={ep} t={time.time()-t0:.0f}s")
log("DONE")
