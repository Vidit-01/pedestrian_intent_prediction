"""Diagnostic: why does B-std fall from ~0.88 (windows) to ~0.5-0.6 (landmarks)?
Re-scores the SAME B-std models on landmark subsets that mimic the window protocol, step by step."""
import numpy as np, pandas as pd, os
from sklearn.metrics import roc_auc_score
from common import *
PRED = os.path.join(WORK, "preds")
m = pd.read_parquet(os.path.join(ROOT, "pp_pie.parquet")); lm = m[m.split == "test"].reset_index(drop=True)
T, d = lm["T"].values, lm.delta.values
mw = pd.read_parquet(os.path.join(ROOT, "windows_pie.parquet")); std = mw[(mw.split == "test") & (mw.kind == "std")].reset_index(drop=True)

def auc(s, pos, neg):
    mk = pos | neg
    if pos.sum() < 5 or neg.sum() < 5: return np.nan
    return roc_auc_score(pos[mk], s[mk])

cases = (d == 1) & (T <= 10)
subsets = {
 "S0 window protocol (own windows)": None,
 "S1 cross T in[6,10] vs pass T in[6,10] (both ~1-2 s before outcome)": ((d == 1) & (T >= 6) & (T <= 10), (d == 2) & (T >= 6) & (T <= 10)),
 "S2 cross T<=10 vs pass T<=10": (cases, (d == 2) & (T <= 10)),
 "S3 cross T<=10 vs event-free beyond 2 s (T>10)": (cases, (T > 10) & ~((d == 0) & (T < 10))),
 "S4 cross T<=10 vs all non-cross (P-lm, unweighted, censored-before-2s removed)": (cases, ~cases & ~((d == 0) & (T < 10))),
}
rows = []
for head, fs in [("bstd", "F0"), ("bstd", "F1"), ("bstd", "F2"), ("blm", "F2"), ("cr", "F2")]:
    for s in range(3):
        z = np.load(os.path.join(PRED, f"pie_{head}_GRU_{fs}_s{s}.npz"))
        sl = z["lm_p"] if head != "cr" else z["lm_F1"][:, 9]
        sw = z["std_p"] if head != "cr" else z["std_F1"][:, 19]
        r = dict(model=f"{head}-GRU-{fs}", seed=s, **{"S0 window protocol (own windows)": roc_auc_score(std.y.values, sw)})
        for k, v in subsets.items():
            if v is not None: r[k] = auc(sl, *v)
        rows.append(r)
df = pd.DataFrame(rows); out = df.groupby("model").mean(numeric_only=True).drop(columns="seed")
out.to_csv(os.path.join(ROOT, "results", "diag_gap.csv")); pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 60)
print(out.round(3).T.to_string())
# population facts
ctrl_free = (T > 10) & ~((d == 0) & (T < 10))
print("\ncounts: cases", cases.sum(), "pass<=2s", ((d == 2) & (T <= 10)).sum(), "event-free>2s", ctrl_free.sum())
# does time-from-landmark-to-outcome (exposure) alone separate cases from controls? (oracle-ish diagnostic, uses T)
print("oracle AUC of -T (known outcome time) cases vs all controls:", round(auc(-T.astype(float), cases, ~cases & ~((d == 0) & (T < 10))), 3))
# window nuisance: AUC of r on std windows
print("window protocol: AUC of r (frames to track end) on test windows:", round(roc_auc_score(std.y.values, std.r.values), 3))
