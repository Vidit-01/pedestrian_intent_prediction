"""Walking-evidence pilot, Stage 2 (CPU; walking labels only). See AGENT_PROMPT.md, Stage 2, and WP-11..WP-13.

For each outer fold f and each site (A = box tokens, B = final prompt position):
  1. inner selection inside the other 4 folds: for each candidate layer and C in logspace(-4, 2, 9), StandardScaler ->
     L2 logistic regression on walking; score = mean walking AUC over leave-one-fold-out on those 4 folds (folds are
     clip-grouped, so the inner CV is clip-grouped). Best (layer, C); ties -> earlier layer, then smaller C.
  2. refit on all 4 training folds; w_f = coef / scaler.scale_ (raw residual units); z = <w_f, h>;
     class means mu+_f, mu-_f of z on those folds.
  3. held-out walking AUC of z on fold f.
Also reports, per fold, the class-mean separation (mu+ - mu-) in SD units of z and the per-token write sizes, to compare
the walking write with Stage 1's +1 SD synthetic write (user decision 10 Dec, item 2a).

Features: one d-vector per track = mean of its two answer-order passes (WP-12).
--with-val adds the 239 PIE val tracks (user decision 10 Dec, item 3; WP-11): 34 clips, 5 folds rebuilt over all 34
clips with the Stage 0 rule (seed 0, balanced by track count; brief of 10 Dec evening, WP-15); writes the frozen file. Without it, train only (843 tracks), preliminary, no freeze.
Reads only track_id, clip, walking from the cue tables. Crossing labels are never read.
"""
import argparse, hashlib, json, os, random, time
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
SOR = os.path.join(HERE, "..", "seeing_or_reasoning")
LAYERS = [4, 10, 16, 22, 28, 34]
CS = np.logspace(-4, 2, 9)
ap = argparse.ArgumentParser()
ap.add_argument("--with-val", action="store_true")
args = ap.parse_args()
TAG = "34clips" if args.with_val else "train_only"


def track_feats(npz_paths):
    out = {}
    for p in npz_paths:
        z = np.load(p)
        keys = [str(k) for k in z["keys"]]
        for site in "AB":
            for L in LAYERS:
                X = z[f"{site}{L}"]
                for k, x in zip(keys, X):
                    out.setdefault((site, L), {}).setdefault(k.split("|")[0], []).append(x.astype(np.float64))
    return out


cols = ["track_id", "clip", "walking"]
cues = pd.read_csv(os.path.join(SOR, "cues_train.csv"), usecols=cols)
folds = json.load(open(os.path.join(HERE, "folds.json")))
clip_fold = dict(folds["clip_fold"])
paths = [os.path.join(HERE, "outputs", "s1", "feats_train.npz")]
if args.with_val:
    cv = pd.read_csv(os.path.join(SOR, "cues_val.csv"), usecols=cols)
    assert not set(cv["clip"]) & set(cues["clip"])
    cues = pd.concat([cues, cv], ignore_index=True)
    clips = cues.groupby("clip").size()                          # Stage 0 rule rebuilt over all 34 clips (WP-15)
    order = sorted(clips.index)
    random.Random(0).shuffle(order)
    order = sorted(order, key=lambda c: -clips[c])
    n, clip_fold = [0] * 5, {}
    for c in order:
        k = min(range(5), key=lambda i: (n[i], i))
        clip_fold[c] = k
        n[k] += int(clips[c])
    paths.append(os.path.join(HERE, "outputs", "s1v", "feats_val.npz"))
    json.dump(dict(seed=0, method="rebuilt over all 34 train+val clips with the Stage 0 rule: clips sorted by "
                   "size (seeded tie order), each to the fold with fewest tracks", clip_fold=clip_fold,
                   track_fold={t: clip_fold[c] for t, c in zip(cues.track_id, cues["clip"])}, tracks_per_fold=n,
                   clips_per_fold=[sum(1 for v in clip_fold.values() if v == k) for k in range(5)]),
              open(os.path.join(HERE, "folds_34clips.json"), "w"), indent=1)

F = track_feats(paths)
tracks = sorted(cues.track_id)
walk = dict(zip(cues.track_id, cues.walking.astype(int)))
fold = np.array([clip_fold[c] for c in cues.set_index("track_id").loc[tracks, "clip"]])
y = np.array([walk[t] for t in tracks])
X = {}
for key, d in F.items():
    assert set(d) == set(tracks), (key, len(d), len(tracks))
    assert all(len(d[t]) == 2 for t in tracks)
    X[key] = np.stack([np.mean(d[t], 0) for t in tracks])
syn_std = {int(k): v for k, v in json.load(open(os.path.join(HERE, "outputs", "s1", "synthetic_std.json"))).items()}
U = np.random.default_rng(0).standard_normal(2048)        # descriptive only (numpy, not Stage 1's torch u)


def fit(Xtr, ytr, C):
    sc = StandardScaler().fit(Xtr)
    lr = LogisticRegression(C=C, max_iter=5000).fit(sc.transform(Xtr), ytr)
    return sc, lr


def inner_score(site, L, C, f):
    tr = fold != f
    aucs = []
    for g in sorted(set(fold[tr])):
        a, b = tr & (fold != g), fold == g
        sc, lr = fit(X[(site, L)][a], y[a], C)
        aucs.append(roc_auc_score(y[b], lr.decision_function(sc.transform(X[(site, L)][b]))))
    return dict(site=site, f=f, L=L, C=float(C), auc=float(np.mean(aucs)), aucs=[float(v) for v in aucs])


t0 = time.time()
grid = [(s, L, C, f) for s in "AB" for f in range(5) for L in LAYERS for C in CS]
inner = Parallel(n_jobs=-1, verbose=0)(delayed(inner_score)(*g) for g in grid)
print(f"inner grid {len(grid)} fits x4 in {(time.time() - t0) / 60:.1f} min", flush=True)

res = {"A": [], "B": []}
for site in "AB":
    for f in range(5):
        cand = [r for r in inner if r["site"] == site and r["f"] == f]
        best = sorted(cand, key=lambda r: (-round(r["auc"], 12), LAYERS.index(r["L"]), r["C"]))[0]
        L, C = best["L"], best["C"]
        tr, te = fold != f, fold == f
        sc, lr = fit(X[(site, L)][tr], y[tr], C)
        w = lr.coef_[0] / sc.scale_                              # raw residual units: z = <w, h>
        z_tr, z_te = X[(site, L)][tr] @ w, X[(site, L)][te] @ w
        mu_p, mu_m = float(z_tr[y[tr] == 1].mean()), float(z_tr[y[tr] == 0].mean())
        sd = float(z_tr.std(ddof=1))
        ss = ((z_tr[y[tr] == 1] - mu_p) ** 2).sum() + ((z_tr[y[tr] == 0] - mu_m) ** 2).sum()
        sd_within = float(np.sqrt(ss / (tr.sum() - 2)))
        wn = float(np.linalg.norm(w))
        yt = y[te]
        to_true = np.abs(np.where(yt == 1, mu_p, mu_m) - z_te) / wn     # per-token ||delta|| of the W1 write
        to_opp = np.abs(np.where(yt == 1, mu_m, mu_p) - z_te) / wn      # per-token ||delta|| of the WF write
        u = U / np.linalg.norm(U)
        sd_u = float((X[(site, L)][tr] @ u).std(ddof=1))
        res[site].append(dict(
            fold=f, layer=L, C=C, inner_auc=best["auc"], inner_aucs=best["aucs"], n_train=int(tr.sum()),
            n_test=int(te.sum()), heldout_walk_auc=float(roc_auc_score(yt, z_te)),
            w=w.tolist(), w_norm=wn, b_raw=float(lr.intercept_[0] - (lr.coef_[0] * sc.mean_ / sc.scale_).sum()),
            mu_plus=mu_p, mu_minus=mu_m, sd_z=sd, sd_z_within=sd_within,
            sep_sd=(mu_p - mu_m) / sd, sep_sd_within=(mu_p - mu_m) / sd_within,
            gap_per_token_raw=(mu_p - mu_m) / wn,
            delta_true_median=float(np.median(to_true)), delta_opp_median=float(np.median(to_opp)),
            delta_true_p90=float(np.percentile(to_true, 90)), delta_opp_p90=float(np.percentile(to_opp, 90)),
            synthetic_delta_stage1=syn_std.get(L) if site == "A" else None,
            sd_random_unit_dir_train=sd_u))
        r = res[site][-1]
        print(f"site {site} fold {f}: L{L} C={C:.0e} inner {best['auc']:.3f} heldout {r['heldout_walk_auc']:.3f} | "
              f"sep {r['sep_sd']:.2f} SD (within-class {r['sep_sd_within']:.2f}) | per-token gap {r['gap_per_token_raw']:.3f} "
              f"| delta true/opp median {r['delta_true_median']:.3f}/{r['delta_opp_median']:.3f} | synthetic "
              f"{r['synthetic_delta_stage1']} | SD random dir {sd_u:.3f}", flush=True)

summ = {}
for site in "AB":
    Ls = [r["layer"] for r in res[site]]
    summ[site] = dict(layers=Ls, layer_agreement=max(Ls.count(L) for L in set(Ls)),
                      heldout_walk_auc=[round(r["heldout_walk_auc"], 4) for r in res[site]],
                      sep_sd=[round(r["sep_sd"], 3) for r in res[site]])
print(json.dumps(summ, indent=1))
out = dict(stage="2", tag=TAG, n_tracks=len(tracks), n_clips=int(cues["clip"].nunique()), layers=LAYERS,
           C_grid=CS.tolist(), features="per-track mean over the two answer orders",
           fold_file="folds_34clips.json" if args.with_val else "folds.json", summary=summ, sites=res,
           inner_grid=inner, script_sha256=hashlib.sha256(open(__file__, "rb").read()).hexdigest())
os.makedirs(os.path.join(HERE, "outputs", "s2"), exist_ok=True)
json.dump(out, open(os.path.join(HERE, "outputs", "s2", f"stage2_{TAG}.json"), "w"))
if args.with_val:
    frozen = dict(created="Stage 2 freeze",
                  decisions={"WP-10/WP-14 replay accepted": "gaps <= 0.0097 within the D24 envelope, explained by GPU-card "
                             "bimodality (PR-12b); hooks exactly neutral. Stage 3: C0 recomputed in the same run as the "
                             "interventions, never from cache; all conditions of a track in one session; GPU id logged "
                             "per pass.",
                             "WP-11 val added": "Stage 2-3 use PIE train + val (1,082 tracks, 34 clips); folds rebuilt over "
                             "34 clips (seed 0, track-count balanced); nested selection; no PIE test, no JAAD.",
                             "WP-14 delta": "delta = 0.03 AUC confirmed as the smallest worthwhile gain.",
                             "WP-15 Site B dropped": "Site B dropped from Stage 3 (secondary, saves cost); final-position "
                             "results stay descriptive from Stage 1."},
                  delta_auc=0.03, stage3_sites=["A"], n_tracks=len(tracks), n_clips=out["n_clips"], fold_file="folds_34clips.json",
                  folds={site: [{k: r[k] for k in ("fold", "layer", "C", "w", "mu_plus", "mu_minus", "heldout_walk_auc",
                                                   "sd_z", "sep_sd")} for r in res[site]] for site in "AB"},
                  script_sha256=out["script_sha256"])
    json.dump(frozen, open(os.path.join(HERE, "frozen_walk_pilot.json"), "w"))
    print("frozen_walk_pilot.json written")
