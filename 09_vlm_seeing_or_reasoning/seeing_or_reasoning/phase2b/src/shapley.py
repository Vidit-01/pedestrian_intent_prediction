"""Phase 2b Step 2: exact Shapley decomposition of S1 = R1 − R3 (prereg_2b.md §3). Local CPU, existing scores.
Tag: diagnostic on frozen test scores.

  python phase2b/src/shapley.py --split test --d3 <TD3a/b/c parquets>     (or --split val --d3 <D3 val parquet>)

v(S) = AUC of the FIXED R1-cues model (stageB_models.pkl, fitted on train, never refit) when the cues in S take their
perceived values (exactly the inputs R3 uses: sigmoid perception probabilities for walking / looking / intersection,
the frozen-rule control level) and the other cues their oracle values. Players: walking, looking, control,
intersection (control = one player covering both indicator columns). Loss L(S) = v(∅) − v(S); Shapley values of L
sum to v(∅) − v(all) = S1. 95% clip-cluster bootstrap CI (2,000 resamples, seed 0; the same resampled clip sets for
every subset). Checks: v(∅) and v(all) equal the frozen analysis's R1-cues and R3 AUCs.
"""
import argparse, itertools, json, math, os, pickle, sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ST = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ST, "src"))
from analysis import base_table, perceived  # noqa: E402  (SoR frozen analysis)
from sor_stats import SEED, _boot_idx, _pct, auc  # noqa: E402

PLAYERS = ["walking", "looking", "control", "intersection"]


def design(O, Pc, S):
    """Feature matrix for R1-cues with players in S perceived."""
    g = lambda k: Pc[k] if k in S else O[k]
    c = g("control")
    return np.column_stack([g("walking"), g("looking"), g("intersection"), (c == 1).astype(float), (c == 2).astype(float)])


def shapley(v):
    n = len(PLAYERS)
    phi = {}
    for p in PLAYERS:
        others = [q for q in PLAYERS if q != p]
        tot = 0.0
        for k in range(n):
            for S in itertools.combinations(others, k):
                w = math.factorial(k) * math.factorial(n - k - 1) / math.factorial(n)
                tot += w * (v[frozenset(S)] - v[frozenset(S) | {p}])          # loss contribution
        phi[p] = tot
    return phi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--d3", nargs="+", required=True)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    st = ST
    fr = json.load(open(os.path.join(st, "frozen.json")))
    cues = base_table(st, a.split, fr)
    _, pc = perceived(cues, a.d3, fr["best_view"])
    W = cues.set_index("track_id").loc[pc.index]
    M = pickle.load(open(os.path.join(st, "stageB_models.pkl"), "rb"))["R1_cues"]
    O = dict(walking=W.walking.values.astype(float), looking=W.looking.values.astype(float),
             intersection=W.intersection.values.astype(float), control=W.control.values.astype(int))
    Pc = dict(walking=pc.p_walking.values, looking=pc.p_looking.values, intersection=pc.p_intersection.values,
              control=pc.control_hat.values.astype(int))
    y, cl = W.label.values, W["clip"].values
    subsets = [frozenset(S) for k in range(5) for S in itertools.combinations(PLAYERS, k)]
    pred = {S: M.predict_proba(design(O, Pc, S))[:, 1] for S in subsets}
    v = {S: auc(y, pred[S]) for S in subsets}
    phi = shapley(v)
    S1 = v[frozenset()] - v[frozenset(PLAYERS)]
    assert abs(sum(phi.values()) - S1) < 1e-12
    # bootstrap: same clip resamples for every subset
    rng = np.random.default_rng(SEED)
    bphi = {p: [] for p in PLAYERS}; bS1 = []
    for i in _boot_idx(cl, "clip", rng):
        vb = {S: auc(y[i], pred[S][i]) for S in subsets}
        f = shapley(vb)
        for p in PLAYERS:
            bphi[p].append(f[p])
        bS1.append(vb[frozenset()] - vb[frozenset(PLAYERS)])
    R = dict(split=a.split, n=int(len(y)), pos=int(y.sum()), clips=int(len(np.unique(cl))),
             v={"+".join(sorted(S)) or "none_perceived": float(x) for S, x in v.items()},
             S1=dict(value=float(S1), ci_clip=_pct(bS1)),
             shapley={p: dict(value=float(phi[p]), ci_clip=_pct(bphi[p]), share=float(phi[p] / S1)) for p in PLAYERS},
             sum_check=float(sum(phi.values()) - S1))
    ref = os.path.join(st, f"analysis_{a.split}.json")
    if os.path.exists(ref):
        A = json.load(open(ref))["slices"]["all"]["auc"]
        R["check_vs_frozen"] = dict(R1_cues=[float(v[frozenset()]), A["R1_cues"]["auc"]],
                                    R3=[float(v[frozenset(PLAYERS)]), A["R3"]["auc"]])
        assert abs(v[frozenset()] - A["R1_cues"]["auc"]) < 1e-9 and abs(v[frozenset(PLAYERS)] - A["R3"]["auc"]) < 1e-9
    out = os.path.join(st, "phase2b", f"shapley_{a.split}{a.tag}.json")
    json.dump(R, open(out, "w"), indent=1)
    print("wrote", out)


if __name__ == "__main__":
    main()
