"""Evaluate an external model's set03 scores: own-window metrics (AUC/acc/F1, ped-clustered bootstrap) and S1-S4 on landmarks.
Usage: python ext_eval.py <name> <own.parquet> <landmarks.parquet> [reference_auc]
Bootstrap identical to p8_eval.py (seed 2026, B=2000, same pedestrian set) so results are paired with the in-house models.
"""
import os, sys, json, numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
ROOT = r"C:\Users\Siddhesh\OneDrive\Desktop\Sweden\Final\pilot"; WORK = os.path.join(ROOT, "work")
dev = torch.device("cpu"); B = 2000   # CPU only by request

m = pd.read_parquet(os.path.join(ROOT, "pp_pie.parquet")); mw = pd.read_parquet(os.path.join(ROOT, "windows_pie.parquet"))
mm = pd.read_parquet(os.path.join(WORK, "match_match_meta.parquet"))
lm = m[m.split == "test"].reset_index(drop=True)
std = mw[(mw.split == "test") & (mw.kind == "std")].reset_index(drop=True); mt = mm[mm.split == "test"].reset_index(drop=True)
peds = sorted(set(lm.key) | set(std.key) | set(mt.key)); pidx = {k: i for i, k in enumerate(peds)}; P = len(peds)
g = torch.Generator().manual_seed(2026)
C = torch.cat([torch.ones(1, P), torch.stack([torch.bincount(torch.randint(0, P, (P,), generator=g), minlength=P).float() for _ in range(B)])]).to(dev)


def gauc(score, pos, neg, pedi):
    sel = np.where(pos | neg)[0]
    s = torch.tensor(score[sel], device=dev, dtype=torch.float64)
    # ties: average-rank handling via small stable approach (scores are continuous probabilities; ties negligible)
    o = torch.argsort(s)
    ispos = torch.tensor(pos[sel], device=dev)[o].float(); isneg = torch.tensor(neg[sel], device=dev)[o].float()
    w = C[:, torch.tensor(pedi[sel], device=dev)[o]]
    cw = torch.cumsum(w * isneg, 1)
    return ((w * ispos * cw).sum(1) / ((w * ispos).sum(1) * (w * isneg).sum(1))).cpu().numpy()


def ci(a): return float(a[0]), float(np.percentile(a[1:], 2.5)), float(np.percentile(a[1:], 97.5))
def fmt(t): return f"{t[0]:.3f} [{t[1]:.3f}, {t[2]:.3f}]"


def evaluate(name, own_p, lm_p, ref=None):
    out = dict(name=name)
    own = pd.read_parquet(own_p); y = own.y.values.astype(bool); pi = own.key.map(pidx).values
    a = gauc(own.score.values, y, ~y, pi); out["own_auc"] = ci(a)
    pred = own.score.values > 0.5; tp = (pred & y).sum(); out["own_acc"] = float((pred == y).mean()); out["own_f1"] = float(2 * tp / (2 * tp + (pred & ~y).sum() + (~pred & y).sum()))
    out["own_n"] = int(len(own)); out["own_pos_frac"] = float(y.mean()); out["own_peds"] = int(own.key.nunique()); out["own_ref_auc"] = ref
    lmd = pd.read_parquet(lm_p).reset_index(drop=True); assert len(lmd) == len(lm), (len(lmd), len(lm))
    sc = lmd.score.values; T, d = lm["T"].values, lm.delta.values; pl = lm.key.map(pidx).values
    cross2 = (d == 1) & (T <= 10); pass2 = (d == 2) & (T <= 10)
    SUB = {"S1": (((d == 1) & (T >= 6) & (T <= 10)), ((d == 2) & (T >= 6) & (T <= 10))), "S2": (cross2, pass2),
           "S3": (cross2, (T > 10) & ~((d == 0) & (T < 10))), "S4": (cross2, ~cross2 & ~((d == 0) & (T < 10)))}
    A = {}
    for k, (pos, neg) in SUB.items():
        A[k] = gauc(sc, pos, neg, pl); out[k] = ci(A[k]); out[k + "_n"] = (int(pos.sum()), int(neg.sum()))
    out["S1_minus_S3"] = ci(A["S1"] - A["S3"])
    return out


def md(o):
    L = [f"### {o['name']}", f"- own-window AUC {fmt(o['own_auc'])} (published reference: {o['own_ref_auc']}); acc {o['own_acc']:.3f}; F1 {o['own_f1']:.3f}; windows {o['own_n']}, pedestrians {o['own_peds']}, positive fraction {o['own_pos_frac']:.3f}",
         "| S1 | S2 | S3 | S4 | S1 - S3 |", "|---|---|---|---|---|", "| " + " | ".join(fmt(o[k]) for k in ["S1", "S2", "S3", "S4", "S1_minus_S3"]) + " |"]
    return "\n".join(L)


if __name__ == "__main__":
    name, own_p, lm_p = sys.argv[1:4]; ref = float(sys.argv[4]) if len(sys.argv) > 4 else None
    o = evaluate(name, own_p, lm_p, ref)
    json.dump(o, open(os.path.join(ROOT, "results", f"ext_{name}.json"), "w"), indent=1); print(md(o))
