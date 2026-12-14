"""Add-on A1 (walking sentence) on PIE test, IV-12. Statistics copied from walk_pilot/stage3_analyze.py unchanged:
order-mean s per track; C0 = R0-C2 prompt; T1 = PT-walk if annotated walking else PT-stand; TF = flipped; TS{k} = label of
a same-clip donor (internvl/addons/shuffle_test_seed{k}.json, seed 0 primary). Clip bootstrap B=2000 seed 0 over the 19
test clips; one-sided p; Holm over {T1-C0, T1-TS0}; TF-C0, TS0-C0 and T1-TS1..4 as diagnostics.
  python internvl/addons/a1_analysis.py <model tag> <parquet or jsonl ...>
InternVL parquet: cond R0 & variant C2 -> C0, cond PT & variant walk/stand -> PT-walk/PT-stand.
Qwen-3B check input: walk_pilot/outputs/s4c/s3_test_gpu*.jsonl (cond P0 / PT-walk / PT-stand)."""
import hashlib, json, os, sys
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
HERE = os.path.dirname(os.path.abspath(__file__)); PILOT = os.path.dirname(os.path.dirname(HERE))
B, SEED = 2000, 0
tag, files = sys.argv[1], sys.argv[2:]
fr = [pd.read_parquet(f) if f.endswith(".parquet") else pd.read_json(f, lines=True, dtype={"ped": str, "key": str}) for f in files]
df = pd.concat(fr, ignore_index=True)
if "variant" in df.columns:
    df = df[((df.cond == "R0") & (df.variant == "C2")) | (df.cond == "PT")].copy()
    df["c"] = np.where(df.cond == "R0", "C0", "PT-" + df.variant.astype(str))
else:
    df["c"] = df.cond.replace({"P0": "C0"})
assert not df.nan.astype(bool).any() and df.groupby(["ped", "c"]).size().eq(2).all()
cues = pd.read_csv(os.path.join(PILOT, "seeing_or_reasoning", "cues_test.csv"), usecols=["track_id", "clip", "label", "walking"]).set_index("track_id").sort_index()
S = df.pivot_table(index="ped", columns="c", values="s", aggfunc="mean").loc[cues.index]
assert len(S) == 694 and not S.isna().any().any()
y, clip, walk = cues.label.values.astype(int), cues["clip"].values, cues.walking.values.astype(int)
shuf = lambda k: np.array([int(json.load(open(os.path.join(HERE, f"shuffle_test_seed{k}.json")))["assigned_walking"][t]) for t in cues.index])
pick = lambda lab: np.where(lab == 1, S["PT-walk"].values, S["PT-stand"].values)
C = {"C0": S["C0"].values, "T1": pick(walk), "TF": pick(1 - walk)}
for k in range(5):
    C[f"TS{k}"] = pick(shuf(k))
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
R = dict(model=tag, n=len(S), n_clips=len(uc), auc={k: auc_ci(v) for k, v in C.items()})
fam = {"T1_minus_C0": diff(C["T1"], C["C0"]), "T1_minus_TS": diff(C["T1"], C["TS0"])}
for k, a in zip(fam, holm([v["p_one_sided"] for v in fam.values()])):
    fam[k]["p_holm"] = a
R["primary"] = fam
R["diagnostics"] = dict(TF_minus_C0=diff(C["TF"], C["C0"]), TS_minus_C0=diff(C["TS0"], C["C0"]),
                        T1_minus_TS_seeds_1_4={k: diff(C["T1"], C[f"TS{k}"]) for k in range(1, 5)},
                        share_label_changed_seed0=float((shuf(0) != walk).mean()))
dlt = S["PT-walk"].values - S["PT-stand"].values
R["delta_text_mean"] = {f"walking{w}": float(dlt[walk == w].mean()) for w in (0, 1)}
R["inputs"] = {os.path.relpath(f, PILOT): hashlib.sha256(open(f, "rb").read()).hexdigest() for f in files}
R["script_sha256"] = hashlib.sha256(open(__file__, "rb").read()).hexdigest()
json.dump(R, open(os.path.join(HERE, f"a1_result_{tag}.json"), "w"), indent=1)
print(tag, {k: round(v["auc"], 3) for k, v in R["auc"].items() if not k.startswith("TS") or k == "TS0"})
for k, v in {**fam, "TF_minus_C0": R["diagnostics"]["TF_minus_C0"], "TS_minus_C0": R["diagnostics"]["TS_minus_C0"]}.items():
    print(f"  {k} {v['diff']:+.3f} [{v['ci'][0]:+.3f}, {v['ci'][1]:+.3f}] p={v['p_one_sided']:.4f} holm={v.get('p_holm')}")
