"""Descriptive link between A and B2 (EXPERIMENT_CONFIG.md section 7, last bullet).
(1) Spearman over even layers: B2 person@l recovery (crossing and walking readouts) vs A walking person_pool val AUC.
(2) Projection of the stored B2 pooled person states (clean vs corrupted) on the train-only walking probe direction per layer.
  python mech_pilot/analysis/coincidence.py <b2 val output dir>"""
import glob, json, os, sys
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")


def main(d):
    tab = pd.read_csv(os.path.join(RES, "a_probe_grid.csv"))
    b2 = json.load(open(os.path.join(RES, "b2_val.json")))
    L = list(range(0, 37, 2))
    auc = tab[(tab.cue == "walking") & (tab.group == "person_pool")].set_index("layer").val_auc
    out = {}
    for ro, res in b2["readouts"].items():
        rec = [res["sites"][f"person@{l}"]["rec"]["est"] for l in L]
        r, p = spearmanr(rec, [auc[l] for l in L])
        out[f"spearman_{ro}"] = dict(rho=float(r), p=float(p), peak_rec_layer=L[int(np.argmax(rec))],
                                     peak_auc_layer=L[int(np.argmax([auc[l] for l in L]))])
    z = np.load(os.path.join(RES, "a_directions_train.npz"))
    keys, X = [], []
    for p in sorted(glob.glob(os.path.join(d, "b2_pooled_g*.npz"))):
        q = np.load(p); keys += list(q["keys"]); X.append(q["X"])
    X = np.concatenate(X).astype(np.float32)                       # [pairs, 4 (orig, clean, corr, ctrl), NL, 2, d]
    R = {f"{r['pair']['rec']}|{r['pair']['don']}": r for p in glob.glob(os.path.join(d, "b2_g*.jsonl")) for r in map(json.loads, open(p))}
    sig = np.array([1.0 if R[k]["pair"]["rec_walking"] == 1 else -1.0 for k in keys])
    proj = []
    for l in range(37):
        w = z[f"walking|person_pool|{l}|lr"]
        pc, px, pk = X[:, 1, l, 0] @ w, X[:, 2, l, 0] @ w, X[:, 3, l, 0] @ w
        dd = sig * (pc - px)
        proj.append(dict(layer=l, mean_signed_clean_minus_corr=float(dd.mean()), frac_correct_sign=float((dd > 0).mean()),
                         mean_signed_clean_minus_ctrl=float((sig * (pc - pk)).mean()), sd_clean=float(pc.std())))
    out["probe_projection"] = proj
    json.dump(out, open(os.path.join(RES, "a_b2_coincidence.json"), "w"), indent=1)
    print({k: v for k, v in out.items() if k.startswith("spearman")})
    for q in proj[::4]:
        print(q)


if __name__ == "__main__":
    main(sys.argv[1])
