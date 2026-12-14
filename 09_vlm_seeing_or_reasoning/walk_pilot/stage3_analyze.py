"""Stage 3 (text-only) analysis, exactly as stage3_prereg.md (written before the run's results were seen).
Reads outputs/s3/**/s3_gpu*.jsonl; writes outputs/s3/stage3_result.json. Crossing labels are read here only."""
import glob, hashlib, json, os
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
SOR = os.path.join(HERE, "..", "seeing_or_reasoning")
B, SEED, DELTA = 2000, 0, 0.03
files = sorted(glob.glob(os.path.join(HERE, "outputs", "s3", "**", "s3_gpu*.jsonl"), recursive=True))
df = pd.DataFrame([json.loads(l) for f in files for l in open(f)])
fix_files = sorted(glob.glob(os.path.join(HERE, "outputs", "s3", "**", "s3_nanfix_gpu*.jsonl"), recursive=True))   # WP-18
fix = pd.DataFrame([json.loads(l) for f in fix_files for l in open(f)])
if len(fix):
    k3 = ["ped", "order", "cond"]
    fixed_peds = sorted(fix.ped.unique())
    assert len(fix) == 6 * len(fixed_peds) and set(map(tuple, fix[k3].values)) <= set(map(tuple, df[k3].values))
    assert df[df.ped.isin(fixed_peds)].nan.astype(bool).all(), "WP-18 replaces only all-NaN tracks"
    df = pd.concat([df[~df.ped.isin(fixed_peds)], fix], ignore_index=True)
    files += fix_files
cues = pd.concat([pd.read_csv(os.path.join(SOR, f"cues_{sp}.csv"), usecols=["track_id", "clip", "label", "walking", "box_h_last"])
                  for sp in ("train", "val")]).set_index("track_id").sort_index()
checks = dict(n_passes=int(len(df)), n_tracks=int(df.ped.nunique()), n_nan=int(df.nan.astype(bool).sum()),
              conds=df.cond.value_counts().to_dict(), one_gpu_per_track=bool((df.groupby("ped").gpu_uuid.nunique() == 1).all()),
              gpu_uuids=sorted(df.gpu_uuid.dropna().unique().tolist()),
              n_retry_fp32_vision=int(df.retry_fp32_vision.fillna(False).astype(bool).sum()), files=[os.path.relpath(f, HERE) for f in files])
assert checks["n_passes"] == 6492 and checks["n_tracks"] == 1082 and checks["n_nan"] == 0 and checks["one_gpu_per_track"], checks

S = df.pivot_table(index="ped", columns="cond", values="s", aggfunc="mean").loc[cues.index]   # mean over the two orders
y, clip, walk = cues.label.values.astype(int), cues["clip"].values, cues.walking.values.astype(int)


def shuffled(seed):
    a = json.load(open(os.path.join(HERE, f"shuffle_seed{seed}.json")))["assigned_walking"]
    a.update(json.load(open(os.path.join(HERE, f"shuffle_val_seed{seed}.json")))["assigned_walking"])
    return np.array([int(a[t]) for t in cues.index])


pick = lambda lab: np.where(lab == 1, S["PT-walk"].values, S["PT-stand"].values)
C = {"C0": S["P0"].values, "T1": pick(walk), "TF": pick(1 - walk)}
for k in range(5):
    C[f"TS{k}"] = pick(shuffled(k))
uc = np.unique(clip); mem = {c: np.flatnonzero(clip == c) for c in uc}
rng = np.random.default_rng(SEED)
draws = [np.concatenate([mem[c] for c in rng.choice(uc, len(uc))]) for _ in range(B)]
auc = lambda yy, s: float(roc_auc_score(yy, s))


def auc_ci(s):
    v = [auc(y[i], s[i]) for i in draws if len(set(y[i])) == 2]
    return dict(auc=auc(y, s), ci=[float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))])


def diff(a, b):
    d = np.array([auc(y[i], a[i]) - auc(y[i], b[i]) for i in draws if len(set(y[i])) == 2])
    return dict(diff=auc(y, a) - auc(y, b), ci=[float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
                p_one_sided=float((1 + (d <= 0).sum()) / (B + 1)), n_boot=int(len(d)))


def holm(ps):
    order = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (m - k) * ps[i])); adj[i] = run
    return adj.tolist()


R = dict(checks=checks, auc={k: auc_ci(v) for k, v in C.items()})
fam = {"T1_minus_C0": diff(C["T1"], C["C0"]), "T1_minus_TS": diff(C["T1"], C["TS0"])}
for k, a in zip(fam, holm([v["p_one_sided"] for v in fam.values()])):
    fam[k]["p_holm"] = a
R["primary"] = fam
R["diagnostics"] = dict(TF_minus_C0=diff(C["TF"], C["C0"]), TS_minus_C0=diff(C["TS0"], C["C0"]),
                        T1_minus_TS_seeds_1_4={k: diff(C["T1"], C[f"TS{k}"]) for k in range(1, 5)},
                        share_label_changed_seed0=float((shuffled(0) != walk).mean()))
# P0 vs the Stage 1 R0-C2 scores (same prompt, earlier sessions)
old = {}
for f in glob.glob(os.path.join(HERE, "outputs", "s1", "scores_gpu*.jsonl")) + glob.glob(os.path.join(HERE, "outputs", "s1v", "scores_val_gpu*.jsonl")):
    for l in open(f):
        r = json.loads(l); old[r["key"]] = r["s"]
p0 = df[df.cond == "P0"]
dd = np.array([abs(s - old[k]) for k, s in zip(p0.key, p0.s) if k in old])
R["diagnostics"]["P0_vs_stage1"] = dict(n_compared=int(len(dd)), max_abs=float(dd.max()) if len(dd) else None,
                                        n_gt_1e3=int((dd > 1e-3).sum()), n_exact=int((dd == 0).sum()))
t = fam["T1_minus_C0"]; ts = fam["T1_minus_TS"]
if t["p_holm"] < 0.05:
    dec = "Use text" + ("" if ts["p_holm"] < 0.05 else "; label specificity unresolved (T1 - TS not clear)")
elif t["ci"][1] < DELTA:
    dec = "Stop, low payoff"
else:
    dec = "Inconclusive"
R["decision"] = dict(row=dec, compatible_with_delta=dict(T1_minus_C0_upper_ge_delta=t["ci"][1] >= DELTA,
                                                         T1_minus_C0_lower_ge_delta=t["ci"][0] >= DELTA))
# Stage 3b descriptive
dlt = S["PT-walk"].values - S["PT-stand"].values
terc = np.digitize(cues.box_h_last.values, json.load(open(os.path.join(SOR, "frozen.json")))["tercile_edges_px"])
isval = np.array([t in set(pd.read_csv(os.path.join(SOR, "cues_val.csv")).track_id) for t in cues.index])
R["stage3b"] = dict(
    delta_text={f"walking{w}_label{l}": dict(n=int(((walk == w) & (y == l)).sum()), median=float(np.median(dlt[(walk == w) & (y == l)])),
                                            mean=float(dlt[(walk == w) & (y == l)].mean())) for w in (0, 1) for l in (0, 1)},
    by_tercile={int(k): {c: auc(y[terc == k], C[c][terc == k]) for c in ("C0", "T1")} | {"n": int((terc == k).sum())} for k in (0, 1, 2)},
    by_split={sp: {c: auc(y[m], C[c][m]) for c in ("C0", "T1")} | {"n": int(m.sum())} for sp, m in (("train", ~isval), ("val", isval))},
    walking_label_auc_for_crossing=auc(y, walk))
R["script_sha256"] = hashlib.sha256(open(__file__, "rb").read()).hexdigest()
json.dump(R, open(os.path.join(HERE, "outputs", "s3", "stage3_result.json"), "w"), indent=1)
for k, v in R["auc"].items():
    print(k, round(v["auc"], 3), [round(x, 3) for x in v["ci"]])
for k, v in {**fam, **{kk: vv for kk, vv in R["diagnostics"].items() if kk in ("TF_minus_C0", "TS_minus_C0")}}.items():
    print(k, f"{v['diff']:+.3f} [{v['ci'][0]:+.3f}, {v['ci'][1]:+.3f}] p={v['p_one_sided']:.4f}", "holm", v.get("p_holm"))
print("decision:", R["decision"]); print("P0 vs stage1:", R["diagnostics"]["P0_vs_stage1"])
