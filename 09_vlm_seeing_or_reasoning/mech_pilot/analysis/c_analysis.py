"""Experiment C (CPU): steering effects on test at alpha* (EXPERIMENT_CONFIG.md section 8).
  python mech_pilot/analysis/c_analysis.py <dir with c_test_g*.jsonl, c_alpha.json> [tag]
Tracks with any non-finite score are excluded (MP-05). Output: results/c_test{_tag}.json/.csv"""
import glob, json, os, sys
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
SOR = os.environ.get("MP_SOR", os.path.join(HERE, "..", "..", "seeing_or_reasoning"))
RES = os.environ.get("MP_RES", os.path.join(HERE, "..", "results"))
NB = 2000


def main(d, tag=""):
    R = [json.loads(l) for p in sorted(glob.glob(os.path.join(d, "c_test_g*.jsonl"))) for l in open(p)]
    fin = lambda r: np.all(np.isfinite(r["base"])) and all(np.all(np.isfinite(v)) for v in r["steer"].values())
    excluded = [r["ped"] for r in R if not fin(r)]
    R = [r for r in R if fin(r)]
    al = json.load(open(os.path.join(d, "c_alpha.json")))
    lab = pd.read_csv(os.path.join(SOR, "cues_test.csv")).set_index("track_id")
    lab.index = lab.index.astype(str)
    peds = [r["ped"] for r in R]
    clips = lab.loc[peds, "clip"].values
    yw, yc = lab.loc[peds, "walking"].astype(int).values, lab.loc[peds, "label"].astype(int).values
    reads = R[0]["reads"]
    col = lambda name: [i for i, r in enumerate(reads) if r.startswith(name + "_")]

    def score(arr, name):
        return np.asarray(arr)[:, col(name)].mean(1)
    base = np.array([r["base"] for r in R])
    dirs = sorted({k.split("|")[0] for k in R[0]["steer"]})
    S = {(u, sg): np.array([r["steer"][f"{u}|{sg}"] for r in R]) for u in dirs for sg in (1, -1)}
    u_cl = sorted(set(clips))
    pos = {c: np.where(clips == c)[0] for c in u_cl}
    rng = np.random.default_rng(0)
    BI = [np.concatenate([pos[u_cl[j]] for j in rng.integers(0, len(u_cl), len(u_cl))]) for _ in range(NB)]

    def ci(f):
        bs = np.array([f(i) for i in BI])
        bs = bs[np.isfinite(bs)]
        return dict(est=float(f(np.arange(len(R)))), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)))

    def sauc(y, s):
        return lambda i: roc_auc_score(y[i], s[i]) if len(set(y[i])) == 2 else np.nan
    out = dict(alpha=al, n=len(R), excluded=excluded, n_clips=len(u_cl), base_auc=dict(walking=ci(sauc(yw, score(base, "walking"))),
                                                                    cross=ci(sauc(yc, score(base, "cross")))), dirs={})
    rand = [u for u in dirs if u.startswith("rand")]
    for u in dirs:
        for sg in (1, -1):
            X = S[(u, sg)]
            r = {}
            for nm in ("walking", "cross", "crosswalk", "signal", "intersection"):
                dlt = score(X, nm) - score(base, nm)
                r[f"shift_{nm}"] = ci(lambda i, dlt=dlt: dlt[i].mean())
                if nm not in ("walking", "cross"):
                    r[f"absshift_{nm}"] = ci(lambda i, dlt=dlt: np.abs(dlt[i]).mean())
            r["auc_walking"] = ci(sauc(yw, score(X, "walking")))
            r["auc_cross"] = ci(sauc(yc, score(X, "cross")))
            if not u.startswith("rand"):
                # learned minus mean random direction (same sign), paired
                for nm in ("walking", "cross"):
                    dl = score(X, nm) - score(base, nm)
                    dr = np.mean([score(S[(v, sg)], nm) - score(base, nm) for v in rand], 0)
                    r[f"shift_{nm}_minus_random"] = ci(lambda i, dl=dl, dr=dr: dl[i].mean() - dr[i].mean())
            out["dirs"][f"{u}|{sg:+d}"] = r
    os.makedirs(RES, exist_ok=True)
    json.dump(out, open(os.path.join(RES, f"c_test{tag}.json"), "w"), indent=1)
    rows = [dict(direction=k, **{f"{m}_{q}": v[q] for m, v in r.items() for q in ("est", "lo", "hi")}) for k, r in out["dirs"].items()]
    pd.DataFrame(rows).to_csv(os.path.join(RES, f"c_test{tag}.csv"), index=False)
    print(json.dumps({k: (round(r["shift_walking"]["est"], 3), round(r["shift_cross"]["est"], 3)) for k, r in out["dirs"].items()}))


if __name__ == "__main__":
    main(sys.argv[1], ("_" + sys.argv[2]) if len(sys.argv) > 2 else "")
