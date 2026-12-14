"""Walk pilot Stage 4c analysis, exactly as stage4bc_prereg.md (written before any 4c pass ran): frozen PIE-test
re-evaluation of the probe-delivered walking sentence. Reads outputs/s4c/**/s3_test_gpu*.jsonl; writes
outputs/s4c/stage4c_result.json. Crossing labels are read here only."""
import glob, hashlib, json, os
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__)); P = os.path.dirname(HERE); SOR = os.path.join(P, "seeing_or_reasoning")
OUT = os.path.join(HERE, "outputs", "s4c"); B, SEED, DELTA = 2000, 0, 0.03
files = sorted(glob.glob(os.path.join(OUT, "**", "s3_test_gpu*.jsonl"), recursive=True))
df = pd.DataFrame([json.loads(l) for f in files for l in open(f)])
checks = dict(n_passes=int(len(df)), n_tracks=int(df.ped.nunique()), n_nan=int(df.nan.astype(bool).sum()),
              conds=df.cond.value_counts().to_dict(), one_gpu_per_track=bool((df.groupby("ped").gpu_uuid.nunique() == 1).all()),
              gpu_uuids=sorted(df.gpu_uuid.dropna().unique().tolist()),
              n_retry_fp32_vision=int(df.retry_fp32_vision.astype(bool).sum()), files=[os.path.relpath(f, HERE) for f in files])
print(checks)
assert checks["n_passes"] == 4164 and checks["n_tracks"] == 694 and checks["n_nan"] == 0 and checks["one_gpu_per_track"], checks

cached = pd.read_parquet(os.path.join(SOR, "outputs", "t_tr0", "scores_TR0_qwen.parquet")).set_index("key").s
p0 = df[df.cond == "P0"].set_index("key").s
dd = (p0 - cached.loc[p0.index]).abs()
checks["P0_vs_cached_TR0_C2"] = dict(n=int(len(dd)), max_abs=float(dd.max()), n_gt_1e3=int((dd > 1e-3).sum()), n_exact=int((dd == 0).sum()))

cues = pd.read_csv(os.path.join(SOR, "cues_test.csv")).set_index("track_id").sort_index()
S = df.pivot_table(index="ped", columns="cond", values="s", aggfunc="mean").loc[cues.index]
y, walk, clip = cues.label.values.astype(int), cues.walking.values.astype(int), cues["clip"].values
C0, PTW, PTS = S["P0"].values, S["PT-walk"].values, S["PT-stand"].values
pcsv = os.path.join(P, "probe", "outputs", "stage5", "predictions_pie_probe.csv")
pr = pd.read_csv(pcsv).set_index("Unnamed: 0").loc[cues.index]
p_probe, s_nat = pr.walking_primary.values, pr.native_walking.values
tv = pd.read_csv(os.path.join(HERE, "outputs", "s4a", "oof_estimates.csv"))                   # train + val native s, walking
t_nat = float(np.quantile(tv.cont_native.values, 1 - tv.walking.mean()))
EST = {"probe": (p_probe > 0.5).astype(int), "native": (s_nat > 0).astype(int), "native_prev": (s_nat > t_nat).astype(int), "true": walk}
T = {e: np.where(w == 1, PTW, PTS) for e, w in EST.items()}

clips = np.array(sorted(set(clip))); cidx = {c: np.where(clip == c)[0] for c in clips}
rng = np.random.default_rng(SEED)
draws = [np.concatenate([cidx[c] for c in rng.choice(clips, len(clips), replace=True)]) for _ in range(B)]
A = lambda t, s, i=None: float(roc_auc_score(t if i is None else t[i], s if i is None else s[i]))
stats = {"C0": (y, C0)} | {f"T_{e}": (y, T[e]) for e in EST} | {f"label_{e}": (y, w) for e, w in EST.items()}
point = {k: A(*v) for k, v in stats.items()}
boot = {k: np.array([A(v[0], v[1], i) for i in draws]) for k, v in stats.items()}


def diff(a, b):
    db = boot[a] - boot[b]
    return dict(diff=point[a] - point[b], ci=[float(np.percentile(db, 2.5)), float(np.percentile(db, 97.5))],
                p_one_sided=float((1 + (db <= 0).sum()) / (B + 1)))


ci = lambda k: [float(np.percentile(boot[k], 2.5)), float(np.percentile(boot[k], 97.5))]
rows = {e: dict(yes_rate=float(w.mean()), walk_auc_binary=A(walk, w), T_auc=point[f"T_{e}"], T_ci=ci(f"T_{e}"),
                T_minus_C0=diff(f"T_{e}", "C0"), label_only_auc=point[f"label_{e}"], T_minus_label=diff(f"T_{e}", f"label_{e}"))
        for e, w in EST.items()}
rows["probe"]["walk_auc_continuous"] = A(walk, p_probe); rows["native"]["walk_auc_continuous"] = A(walk, s_nat)
terc = np.digitize(cues.box_h_last.values, json.load(open(os.path.join(SOR, "frozen.json")))["tercile_edges_px"])
by_t = {int(k): dict(n=int((terc == k).sum()), C0=A(y[terc == k], C0[terc == k]), T_probe=A(y[terc == k], T["probe"][terc == k]),
                     T1=A(y[terc == k], T["true"][terc == k]), probe_walk_auc_binary=A(walk[terc == k], EST["probe"][terc == k]))
        for k in (0, 1, 2)}

prim = rows["probe"]["T_minus_C0"]; lo, hi = prim["ci"]
reading = dict(repair_shown_with_predicted_walking=bool(lo > 0), gain_ge_delta_shown=bool(lo >= DELTA), gain_below_delta=bool(hi < DELTA))
s4b = json.load(open(os.path.join(HERE, "outputs", "s4b", "stage4b_result.json")))
res = dict(checks=checks, n=len(y), n_clips=len(clips), prevalence=dict(walking=float(walk.mean()), crossing=float(y.mean())),
           C0_auc=point["C0"], C0_ci=ci("C0"), native_prev_threshold=t_nat, rows=rows, by_tercile=by_t, reading=reading,
           stage4b_reading=s4b["simulation_reading"], probe_csv_sha256=hashlib.sha256(open(pcsv, "rb").read()).hexdigest(),
           script_sha256=hashlib.sha256(open(__file__, "rb").read()).hexdigest(),
           prereg_sha256=hashlib.sha256(open(os.path.join(HERE, "stage4bc_prereg.md"), "rb").read()).hexdigest())
json.dump(res, open(os.path.join(OUT, "stage4c_result.json"), "w"), indent=1)
print("P0 vs cached", checks["P0_vs_cached_TR0_C2"]); print(f"C0 {point['C0']:.3f} {ci('C0')}")
for e, r in rows.items():
    print(f"{e:12s} yes {r['yes_rate']:.3f} wAUCbin {r['walk_auc_binary']:.3f} | T {r['T_auc']:.3f} T-C0 {r['T_minus_C0']['diff']:+.3f} "
          f"[{r['T_minus_C0']['ci'][0]:+.3f},{r['T_minus_C0']['ci'][1]:+.3f}] p={r['T_minus_C0']['p_one_sided']:.4f} | label {r['label_only_auc']:.3f} "
          f"T-label {r['T_minus_label']['diff']:+.3f} [{r['T_minus_label']['ci'][0]:+.3f},{r['T_minus_label']['ci'][1]:+.3f}]")
print(json.dumps(by_t, indent=1)); print(reading); print(s4b["simulation_reading"])
