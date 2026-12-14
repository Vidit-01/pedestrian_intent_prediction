"""Walking-evidence pilot, Stage 0 (CPU). See walk_pilot/AGENT_PROMPT.md.

Builds, without reading any crossing label:
  jobs/jobs_R0C2_train.jsonl   frozen R0-C2 prompt (seeing_or_reasoning/src/prompts.py r0_jobs, C2 only), 843 x 2 orders
  jobs/jobs_R0C2_valreplay.jsonl  20 val tracks x 2 orders (code checks only); first 10 = replay check
  data/r0v_cached_c2.json      cached frozen val R0-C2 scores (outputs/r0v) for those 20 tracks
  folds.json                   5 clip-grouped folds, seed 0, balanced by track count
  shuffle_seed{0..4}.json      within-clip walking-label shuffles (derangement of track ids, no self-matches)
  data/overlay_peds.json       12 train tracks (4 per frozen apparent-scale tercile), seeded
  kaggle_ds/                   upload folder for the Kaggle dataset (jobs, samples subset, val frames subset, metadata)
Columns read from cues_train.csv: track_id, clip, walking, box_h_last. The 'label' column is never read.
"""
import json, os, random, sys, tarfile, hashlib
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
SOR = os.path.join(HERE, "..", "seeing_or_reasoning")
sys.path.insert(0, os.path.join(SOR, "src"))
from prompts import r0_jobs  # noqa: E402  frozen builder

SAMPLES = os.path.join(SOR, "outputs", "samples_all")
VAL_DL = os.path.join(HERE, "_dl_val", "pie_val")          # siddheshnadkarni/pid-vlm-pilot-data output (val frames)
EDGES = json.load(open(os.path.join(SOR, "frozen.json")))["tercile_edges_px"]
os.makedirs(os.path.join(HERE, "jobs"), exist_ok=True)
os.makedirs(os.path.join(HERE, "data"), exist_ok=True)
REPORT = {}


def dump(obj, *p):
    json.dump(obj, open(os.path.join(HERE, *p), "w"), indent=1)


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


# ---------------------------------------------------------------- jobs
train_jobs = [j for j in r0_jobs(os.path.join(SAMPLES, "samples_train_S1.jsonl")) if j["variant"] == "C2"]
val_jobs = [j for j in r0_jobs(os.path.join(SAMPLES, "samples_val_S1.jsonl")) if j["variant"] == "C2"]
frozen_val = {json.loads(l)["key"]: json.loads(l) for l in open(os.path.join(SOR, "jobs", "jobs_R0_val.jsonl"))}
mism = [j["key"] for j in val_jobs if frozen_val[j["key"]]["text"] != j["text"]]
assert not mism, mism[:3]
REPORT["val_C2_jobs_regenerated_equal_frozen"] = f"{len(val_jobs)} / {len(val_jobs)} identical text"
assert len(train_jobs) == 843 * 2 and len({j["ped"] for j in train_jobs}) == 843
with open(os.path.join(HERE, "jobs", "jobs_R0C2_train.jsonl"), "w") as f:
    for j in train_jobs:
        f.write(json.dumps(j) + "\n")

val_peds = sorted({j["ped"] for j in val_jobs})
replay = random.Random(0).sample(val_peds, 20)
with open(os.path.join(HERE, "jobs", "jobs_R0C2_valreplay.jsonl"), "w") as f:
    for p in replay:
        for j in val_jobs:
            if j["ped"] == p:
                f.write(json.dumps(j) + "\n")
r0v = pd.read_parquet(os.path.join(SOR, "outputs", "r0v", "scores_R0V_qwen.parquet"))
r0v = r0v[(r0v.variant == "C2") & r0v.ped.isin(replay)]
assert len(r0v) == 40
dump({k: float(s) for k, s in zip(r0v.key, r0v.s)}, "data", "r0v_cached_c2.json")
REPORT["replay_val_tracks"] = dict(n=20, first10_for_replay=replay[:10], all20_for_hook_checks=replay, seed=0)

# ---------------------------------------------------------------- folds (track count balanced, labels unused)
cues = pd.read_csv(os.path.join(SOR, "cues_train.csv"), usecols=["track_id", "clip", "walking", "box_h_last"])
assert len(cues) == 843
clips = cues.groupby("clip").size()
order = sorted(clips.index)
random.Random(0).shuffle(order)
order = sorted(order, key=lambda c: -clips[c])          # stable sort: seeded tie order among equal-size clips
fold_n, fold_of = [0] * 5, {}
for c in order:
    k = min(range(5), key=lambda i: (fold_n[i], i))
    fold_of[c] = k
    fold_n[k] += int(clips[c])
folds = {t: fold_of[c] for t, c in zip(cues.track_id, cues["clip"])}
dump(dict(seed=0, method="clips sorted by size (seeded tie order), each to the fold with fewest tracks",
          clip_fold=fold_of, track_fold=folds, tracks_per_fold=fold_n,
          clips_per_fold=[sum(1 for v in fold_of.values() if v == k) for k in range(5)]), "folds.json")
REPORT["folds"] = dict(tracks_per_fold=fold_n, clips_per_fold=[sum(1 for v in fold_of.values() if v == k) for k in range(5)],
                       n_clips=len(clips))

# ---------------------------------------------------------------- within-clip shuffles (no walking/crossing conditioning)
walk = dict(zip(cues.track_id, cues.walking))
by_clip = {c: sorted(g.track_id) for c, g in cues.groupby("clip")}
elig = {c: t for c, t in by_clip.items() if len(t) >= 2}
REPORT["shuffle"] = dict(eligible_clips=len(elig), eligible_tracks=sum(len(t) for t in elig.values()),
                         ineligible_tracks=843 - sum(len(t) for t in elig.values()), per_seed={})
for seed in range(5):
    rng = random.Random(seed)
    donor = {}
    for c in sorted(elig):
        t = elig[c]
        while True:                                      # rejection-sampled derangement
            p = t[:]
            rng.shuffle(p)
            if all(a != b for a, b in zip(t, p)):
                break
        donor.update(dict(zip(t, p)))
    assigned = {t: int(walk[d]) for t, d in donor.items()}
    diff = sum(assigned[t] != walk[t] for t in donor) / len(donor)
    dump(dict(seed=seed, donor_track=donor, assigned_walking=assigned,
              note="eligible tracks only (clips with >= 2 tracks); WS/TS contrasts use these tracks"),
         f"shuffle_seed{seed}.json")
    REPORT["shuffle"]["per_seed"][seed] = dict(frac_assigned_differs_from_own=round(diff, 4),
                                                n_differs=sum(assigned[t] != walk[t] for t in donor))

# ---------------------------------------------------------------- overlay tracks: 4 per frozen apparent-scale tercile
import numpy as np  # noqa: E402
cues["tercile"] = np.digitize(cues.box_h_last, EDGES)
ov = []
for t in range(3):
    ids = sorted(cues.track_id[cues.tercile == t])
    ov += [dict(ped=p, tercile=t) for p in random.Random(100 + t).sample(ids, 4)]
dump(dict(edges_px=EDGES, peds=ov), "data", "overlay_peds.json")
dump({str(k): int(v) for k, v in cues.tercile.value_counts().sort_index().items()}, "data", "tercile_counts_train.json")
dump(dict(zip(cues.track_id, cues.tercile.astype(int).tolist())), "data", "tercile_train.json")

# ---------------------------------------------------------------- Kaggle dataset folder
DS = os.path.join(HERE, "kaggle_ds")
os.makedirs(DS, exist_ok=True)
import shutil  # noqa: E402
for p in ["jobs/jobs_R0C2_train.jsonl", "jobs/jobs_R0C2_valreplay.jsonl", "data/r0v_cached_c2.json",
          "data/overlay_peds.json", "data/tercile_train.json"]:
    shutil.copy(os.path.join(HERE, p), os.path.join(DS, os.path.basename(p)))
vrows = [json.loads(l) for l in open(os.path.join(SAMPLES, "samples_val_S1.jsonl"))]
vrows = [r for r in vrows if r["ped"] in replay]
with open(os.path.join(DS, "samples_val_replay.jsonl"), "w") as f:
    for r in vrows:
        f.write(json.dumps(r) + "\n")
need = {f"frames/w672/{r['set']}/{r['video']}/{fr:05d}.jpg" for r in vrows for fr in r["frames"]}
src = tarfile.open(os.path.join(VAL_DL, "frames.tar"))
with tarfile.open(os.path.join(DS, "frames_val_replay.tar"), "w") as out:
    got = 0
    for m in src:
        if m.name in need:
            out.addfile(m, src.extractfile(m))
            got += 1
assert got == len(need), (got, len(need))
REPORT["val_frames_subset"] = f"{got} frames for 20 val tracks"
dump(dict(title="walk-pilot-s1", id="siddheshnadkarni242/walk-pilot-s1", licenses=[{"name": "other"}]),
     "kaggle_ds", "dataset-metadata.json")
REPORT["sha256"] = {f: sha(os.path.join(DS, f)) for f in sorted(os.listdir(DS)) if f != "dataset-metadata.json"}
dump(REPORT, "stage0_report.json")
print(json.dumps({k: v for k, v in REPORT.items() if k != "sha256"}, indent=1))
