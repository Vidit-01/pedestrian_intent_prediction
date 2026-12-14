"""P5b: phase-matched control on my pipeline, following the reference's rule (target frames-to-track-end drawn from TRAIN positives,
floor = train-positive minimum, clipped to what each track allows, short tracks dropped) AND its protocol (retrain on matched data)."""
import numpy as np, pandas as pd, torch, os, json, sys
from sklearn.metrics import roc_auc_score
from common import *
import p1_build as P1
import p2_train as P2

rng = np.random.RandomState(42)
tracks = load_tracks()["pie"]
rows = {"orig": [], "match": []}; XS = {"orig": [], "match": []}
dropped_peds = 0; kept_peds = 0
olap = int((1 - 0.6) * OBS)
# ---- pass 1: original std windows (frame-based r) + collect train positive r
std = []
for t in tracks:
    fr = t["frames"]; cp = int(t["crossing_point"])
    if cp not in set(fr.tolist()): continue
    end_idx = int(np.where(fr == cp)[0][0]); L = end_idx + 1
    if L < OBS + 30: continue
    F = P1.frame_feats(t); sp = P1.split_of(t); key = f"{t['video']}_{t['pid']}"; y = int(t["crossing"] > 0)
    st0 = max(0, L - OBS - 60); st1 = L - OBS - 30
    wins = [(st, int(fr[-1] - fr[st + OBS - 1])) for st in range(st0, st1 + 1, olap)]
    std.append(dict(t=t, F=F, sp=sp, key=key, y=y, wins=wins))
train_pos_r = np.array([r for s in std if s["sp"] == "train" and s["y"] == 1 for _, r in s["wins"]])
floor = int(train_pos_r.min())
print("rule from TRAIN positives: n=%d floor=%d quantiles(0,25,50,75,100)=%s" % (len(train_pos_r), floor, np.percentile(train_pos_r, [0, 25, 50, 75, 100]).round(0)))
for s in std:
    t, F, fr = s["t"], s["F"], s["t"]["frames"]
    for st, r in s["wins"]:
        XS["orig"].append(F[st:st + OBS]); rows["orig"].append(dict(split=s["sp"], key=s["key"], y=s["y"], r=r))
        if s["y"] == 1:
            XS["match"].append(F[st:st + OBS]); rows["match"].append(dict(split=s["sp"], key=s["key"], y=1, r=r))
    if s["y"] == 0:
        hi = int(fr[-1] - fr[OBS - 1])
        if hi < floor:
            dropped_peds += 1; continue
        kept_peds += 1
        for _ in s["wins"]:
            te = int(np.clip(rng.choice(train_pos_r), floor, hi)); anchor = fr[-1] - te
            pos = int(np.searchsorted(fr, anchor))
            if pos < OBS - 1 or pos >= len(fr) or (fr[pos] - fr[pos - OBS + 1]) != OBS - 1: continue
            XS["match"].append(F[pos - OBS + 1:pos + 1]); rows["match"].append(dict(split=s["sp"], key=s["key"], y=0, r=int(fr[-1] - fr[pos])))
D = {k: (np.stack(XS[k]), pd.DataFrame(rows[k])) for k in XS}
print("negative pedestrians dropped (track too short for floor): %d, kept %d" % (dropped_peds, kept_peds))
summ = {"floor": floor, "dropped_neg_peds": dropped_peds, "kept_neg_peds": kept_peds}
for k, (X, m) in D.items():
    print(k, "n", len(m), m.groupby(["split", "y"]).size().to_dict())
    summ[k + "_r_auc"] = {sp: float(roc_auc_score(m[m.split == sp].y, m[m.split == sp].r)) for sp in ["train", "val", "test"]}
    print("  AUC of r alone by split:", {a: round(b, 4) for a, b in summ[k + "_r_auc"].items()},
          "| r median pos %.0f neg %.0f" % (m[m.y == 1].r.median(), m[m.y == 0].r.median()))

# ---- train/eval
def split_arrays(k, idx):
    X, m = D[k]; msk = {sp: (m.split == sp).values for sp in ["train", "val", "test"]}
    mu = X[msk["train"]][..., idx].reshape(-1, len(idx)).mean(0); sd = X[msk["train"]][..., idx].reshape(-1, len(idx)).std(0) + 1e-6
    return {sp: (torch.tensor((X[msk[sp]][..., idx] - mu) / sd, dtype=torch.float32), m.y.values[msk[sp]]) for sp in msk}, (mu, sd), msk

res = []; pred_store = {}
for fs, idx in P2.FSETS.items():
    for enc in ("LR", "GRU"):
        for seed in P2.SEEDS:
            out = {}
            for train_on in ("orig", "match"):
                A, (mu, sd), msk = split_arrays(train_on, idx)
                net, best, ep = P2.fit(enc, "bstd", len(idx), A["train"][0], A["train"][1], A["val"][0], A["val"][1], seed)
                for ev in ("orig", "match"):
                    Xe, me = D[ev]; mt = (me.split == "test").values
                    Z = torch.tensor((Xe[mt][..., idx] - mu) / sd, dtype=torch.float32)
                    p = torch.sigmoid(P2.predict(net, Z)[:, 0]).cpu().numpy()
                    out[(train_on, ev)] = roc_auc_score(me.y.values[mt], p); pred_store[(fs, enc, seed, train_on, ev)] = p
            res.append(dict(fs=fs, enc=enc, seed=seed, **{f"train_{a}__test_{b}": v for (a, b), v in out.items()}))
            print(fs, enc, seed, {f"{a}->{b}": round(v, 3) for (a, b), v in out.items()}, flush=True)
R = pd.DataFrame(res); R.to_csv(os.path.join(ROOT, "results", "phase_control_per_seed.csv"), index=False)
S = R.groupby(["fs", "enc"]).mean(numeric_only=True).drop(columns="seed"); S.to_csv(os.path.join(ROOT, "results", "phase_control_summary.csv"))
print(S.round(3).to_string())

# ---- pedestrian-clustered bootstrap CI for the GRU rows (mean over seeds)
mt = D["match"][1]; mt = mt[mt.split == "test"].reset_index(drop=True); ko = {k: i for i, k in enumerate(sorted(mt.key.unique()))}
ki = mt.key.map(ko).values; brng = np.random.RandomState(1)
def boot(fs, enc, tr_on, ev):
    mm = D[ev][1]; mm = mm[mm.split == "test"].reset_index(drop=True); kk = mm.key.map({k: i for i, k in enumerate(sorted(mm.key.unique()))}).values
    P_ = np.mean([pred_store[(fs, enc, s, tr_on, ev)] for s in P2.SEEDS], 0); y_ = mm.y.values
    a = []
    for _ in range(500):
        c = np.bincount(brng.randint(0, kk.max() + 1, kk.max() + 1), minlength=kk.max() + 1)[kk]
        w = c > 0; yy = np.repeat(y_[w], c[w]); pp = np.repeat(P_[w], c[w])
        if yy.min() != yy.max(): a.append(roc_auc_score(yy, pp))
    return roc_auc_score(y_, P_), np.percentile(a, 2.5), np.percentile(a, 97.5)
ci = {}
for fs in ["F0", "F1", "F2"]:
    for tr_on, ev in [("orig", "orig"), ("orig", "match"), ("match", "match")]:
        ci[f"{fs}|GRU|train_{tr_on}->test_{ev}"] = boot(fs, "GRU", tr_on, ev)
        print(fs, "GRU", tr_on, "->", ev, "AUC %.3f [%.3f, %.3f] (seed-ensemble)" % ci[f"{fs}|GRU|train_{tr_on}->test_{ev}"])
# ---- independent control: AUC stratified by frames-to-end (within a stratum r carries (almost) no class information)
mm = D["match"][1]; mm = mm[mm.split == "test"].reset_index(drop=True); kk = mm.key.map({k: i for i, k in enumerate(sorted(mm.key.unique()))}).values
edges6 = np.quantile(mm.r.values, np.linspace(0, 1, 7)[1:-1]); strat = np.digitize(mm.r.values, edges6)
def strat_auc(p, y_, st, idx=None):
    num = den = 0.0; per = []
    for b in np.unique(st):
        s_ = (st == b); npos, nneg = y_[s_].sum(), (1 - y_[s_]).sum()
        if npos < 10 or nneg < 10: continue
        a = roc_auc_score(y_[s_], p[s_]); per.append(a); num += a * npos * nneg; den += npos * nneg
    return num / den, per
rr_alone, per_r = strat_auc(mm.r.values.astype(float), mm.y.values, strat)
print("stratified AUC of r alone (sanity, should be ~0.5):", round(rr_alone, 3), "within-stratum r spread is what is left")
strat_out = {"r_alone": rr_alone, "edges": edges6.tolist()}
for fs in ["F0", "F1", "F2"]:
    for enc in ["LR", "GRU"]:
        P_ = np.mean([pred_store[(fs, enc, s, "match", "match")] for s in P2.SEEDS], 0)
        a, per = strat_auc(P_, mm.y.values, strat)
        bs = []
        for _ in range(500):
            c = np.bincount(brng.randint(0, kk.max() + 1, kk.max() + 1), minlength=kk.max() + 1)[kk]; w = c > 0
            yy, pp, ss = np.repeat(mm.y.values[w], c[w]), np.repeat(P_[w], c[w]), np.repeat(strat[w], c[w])
            try: bs.append(strat_auc(pp, yy, ss)[0])
            except ZeroDivisionError: pass
        strat_out[f"{fs}|{enc}"] = dict(strat_auc=a, lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)), per_stratum=[round(x, 3) for x in per])
        print(fs, enc, "matched-trained, r-stratified AUC %.3f [%.3f, %.3f]; per stratum %s" % (a, np.percentile(bs, 2.5), np.percentile(bs, 97.5), [round(x, 3) for x in per]))
json.dump(strat_out, open(os.path.join(ROOT, "results", "phase_control_stratified.json"), "w"), indent=1)
json.dump(dict(summary=summ, ci=ci), open(os.path.join(ROOT, "results", "phase_control_summary.json"), "w"), indent=1, default=float)
