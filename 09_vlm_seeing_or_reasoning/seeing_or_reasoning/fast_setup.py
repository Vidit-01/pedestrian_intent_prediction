"""Fast PIE setup (v2) — run on a Kaggle CPU notebook with Internet ON.

Stages (run in this order; each is resumable):
  1. --list_only : build S1 samples from annotations only, run the validation checks, write samples.jsonl
  2. (default)   : download only the needed clips one at a time, extract the needed frames, delete clips
  3. --qa N      : write N contact sheets (frames + target box in red + other pedestrians in yellow)
                   -> eyeball them BEFORE building anything else on top.

v2 changes (after external review):
  * Event definition is checked, not assumed. PIE's `crossing_point` is the crossing frame for
    crossers and (per the PIE README) "last frame - 3" for non-crossers; the script verifies this
    per track, falls back to last-3 if missing/invalid, and logs every fallback.
  * Cross-check against PIE's own benchmark sequence generator (pie_data.generate_data_trajectory_sequence,
    seq_type='crossing', which the Kotseruba benchmark calls): event frame per pedestrian must equal the
    last frame of the generator's sequence. Mismatches are printed; >0 mismatches = stop and investigate.
  * Full speed trajectory stored for [f0-30, f1] (47 values) so S3 can use the speed RANGE.
  * Other pedestrians' boxes stored per window frame (AreaMask must avoid them).
  * Frame indexing: 0-based sequential decode, identical to PIE's own extract_and_save_images.

STILL UNTESTED against real PIE data: the first run is a validation run. Read its printout.

Usage (Kaggle):
  !git clone -q https://github.com/aras62/PIE.git
  !cd PIE/annotations && unzip -q -o annotations.zip && unzip -q -o annotations_vehicle.zip && unzip -q -o annotations_attributes.zip
  !pip -q install aria2 2>/dev/null; apt-get -qq install -y aria2
  !python fast_setup.py --pie_root PIE --split val --out /kaggle/working/pie_val --list_only
  !python fast_setup.py --pie_root PIE --split val --out /kaggle/working/pie_val
  !python fast_setup.py --pie_root PIE --split val --out /kaggle/working/pie_val --qa 30
"""
import argparse, json, os, random, subprocess, sys
from collections import Counter, defaultdict

import cv2

URL = "https://data.nvision2.eecs.yorku.ca/PIE_dataset/PIE_clips/{s}/{v}.mp4"
SPLITS = {"train": ["set01", "set02", "set04"], "val": ["set05", "set06"], "test": ["set03"]}
OBS, TTE_MIN, TTE_MAX, PRE, WIDTH = 16, 30, 60, 30, 672


# ---------------------------------------------------------------- stage 1: samples
def event_frame(p, log):
    frames, a = p["frames"], p["attributes"]
    cp = a.get("crossing_point")
    if a["crossing"] == 1:
        if cp in frames:
            return cp, "crossing_point"
        log["crosser_bad_cp"] += 1
        return None, "missing"
    # non-crosser: README says last frame - 3; verify
    exp = frames[-1] - 3
    if cp in frames:
        log[f"noncross_cp_minus_last={cp - frames[-1]}"] += 1
        return cp, "crossing_point"
    log["noncross_fallback_last-3"] += 1
    return (exp if exp in frames else frames[-1]), "fallback"


def build_samples(db, sets, seed=0):
    rng, log, rows = random.Random(seed), Counter(), []
    for s in sets:
        for v, vid in sorted(db[s].items()):
            speed = {int(f): d["OBD_speed"] for f, d in vid["vehicle_annotations"].items()}
            # per-frame boxes of every annotated pedestrian (for AreaMask exclusion)
            by_frame = defaultdict(list)
            for pid, p in vid["ped_annotations"].items():
                for f, b in zip(p["frames"], p["bbox"]):
                    by_frame[f].append((pid, b))
            for pid, p in sorted(vid["ped_annotations"].items()):
                a = p["attributes"]
                if a.get("crossing", -1) == -1:              # irrelevant pedestrians (benchmark excludes)
                    log["skip_irrelevant"] += 1
                    continue
                ev, src = event_frame(p, log)
                if ev is None:
                    continue
                frames, boxes = p["frames"], p["bbox"]
                pos = {f: i for i, f in enumerate(frames)}
                cands = []
                for tte in range(TTE_MIN, TTE_MAX + 1):
                    end = ev - tte
                    i = pos.get(end)
                    if i is None or i < OBS - 1:
                        continue
                    win = frames[i - OBS + 1:i + 1]
                    if win[-1] - win[0] != OBS - 1:            # require contiguous annotation
                        log["noncontiguous_window"] += 1
                        continue
                    cands.append((tte, i))
                if not cands:
                    log["no_valid_window"] += 1
                    continue
                tte, i = rng.choice(cands)
                win = frames[i - OBS + 1:i + 1]
                traj = [speed.get(f) for f in range(win[0] - PRE, win[-1] + 1)]
                rows.append(dict(
                    set=s, video=v, ped=pid, label=int(a["crossing"]), tte=tte,
                    event=ev, event_src=src, f0=win[0], f1=win[-1],
                    boxes=[list(map(float, b)) for b in boxes[i - OBS + 1:i + 1]],
                    others={str(f): [list(map(float, b)) for q, b in by_frame[f] if q != pid] for f in win},
                    speed_traj=traj,                         # 47 values: 30 pre + 16 window (+1 overlap)
                    v0=speed.get(win[0]), v1=speed.get(win[-1]),
                    v_range_win_pre=(max(x for x in traj if x is not None) - min(x for x in traj if x is not None))
                    if any(x is not None for x in traj) else None,
                    speed_missing=sum(x is None for x in traj),
                    intention=a.get("intention_prob"),
                    track_start=frames[0], track_end=frames[-1], track_len=len(frames)))
    return rows, log


def crosscheck_with_pie_generator(pie, split, rows):
    """Event frame must equal the last frame of PIE's own 'crossing' sequence for that pedestrian."""
    opts = {"fstride": 1, "sample_type": "all", "height_rng": [0, float("inf")], "squarify_ratio": 0,
            "data_split_type": "default", "seq_type": "crossing", "min_track_size": 0,
            "random_params": {"ratios": None, "val_data": True, "regen_data": False},
            "kfold_params": {"num_folds": 5, "fold": 1}}
    try:
        seq = pie.generate_data_trajectory_sequence(split, **opts)
    except Exception as e:                                    # API differs -> report, don't guess
        print("!! cross-check could not run:", repr(e)); return
    print("generator keys:", sorted(seq.keys()))
    gen_event = {}
    for imgs, pids in zip(seq["image"], seq["pid"]):
        pid = pids[-1][0] if isinstance(pids[-1], (list, tuple)) else pids[-1]
        gen_event[pid] = int(os.path.splitext(os.path.basename(imgs[-1]))[0])
    ours = {r["ped"]: r["event"] for r in rows}
    common = set(ours) & set(gen_event)
    mism = [p for p in common if ours[p] != gen_event[p]]
    print(f"cross-check: ours={len(ours)} generator={len(gen_event)} common={len(common)} "
          f"event mismatches={len(mism)}  only_ours={len(set(ours)-set(gen_event))} "
          f"only_generator={len(set(gen_event)-set(ours))}")
    for p in mism[:10]:
        print("   mismatch", p, "ours", ours[p], "generator", gen_event[p])


# ---------------------------------------------------------------- stage 2: frames
def extract(rows, out):
    need = defaultdict(set)
    for r in rows:
        need[(r["set"], r["video"])].update(range(r["f0"], r["f1"] + 1))
    for (s, v), fset in sorted(need.items()):
        d = os.path.join(out, "frames", s, v)
        os.makedirs(d, exist_ok=True)
        if all(os.path.exists(f"{d}/{f:05d}.jpg") for f in fset):
            continue
        clip = f"/tmp/{s}_{v}.mp4"
        if not os.path.exists(clip):
            subprocess.run(["aria2c", "-x8", "-s8", "-q", "-d", "/tmp", "-o", os.path.basename(clip),
                            URL.format(s=s, v=v)], check=True)
        cap, f, last, scale = cv2.VideoCapture(clip), 0, max(fset), None
        while f <= last and cap.grab():                       # 0-based sequential, as PIE's extractor
            if f in fset:
                ok, img = cap.retrieve()
                if ok:
                    h, w = img.shape[:2]
                    scale = WIDTH / w
                    img = cv2.resize(img, (WIDTH, round(h * scale)), interpolation=cv2.INTER_AREA)
                    cv2.imwrite(f"{d}/{f:05d}.jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])
            f += 1
        n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); cap.release(); os.remove(clip)
        json.dump({"scale": scale, "clip_frames": n_frames}, open(f"{d}/meta.json", "w"))
        print(s, v, f"{len(fset)} frames, clip has {n_frames}", flush=True)


# ---------------------------------------------------------------- stage 3: QA sheets
def qa(rows, out, n, seed=1):
    rng = random.Random(seed)
    os.makedirs(os.path.join(out, "qa"), exist_ok=True)
    for r in rng.sample(rows, min(n, len(rows))):
        d = os.path.join(out, "frames", r["set"], r["video"])
        sc = json.load(open(f"{d}/meta.json"))["scale"]
        tiles = []
        for k in (0, 5, 10, 15):
            f = r["f0"] + k
            img = cv2.imread(f"{d}/{f:05d}.jpg")
            for b in r["others"][str(f)]:
                cv2.rectangle(img, *[tuple(int(c * sc) for c in p) for p in (b[:2], b[2:])], (0, 255, 255), 1)
            b = r["boxes"][k]
            cv2.rectangle(img, *[tuple(int(c * sc) for c in p) for p in (b[:2], b[2:])], (0, 0, 255), 2)
            cv2.putText(img, f"{r['ped']} f{f} y={r['label']} tte={r['tte']}", (5, 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            tiles.append(img)
        sheet = cv2.vconcat([cv2.hconcat(tiles[:2]), cv2.hconcat(tiles[2:])])
        cv2.imwrite(os.path.join(out, "qa", f"{r['ped']}.jpg"), sheet)


# ---------------------------------------------------------------- main
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pie_root", required=True)
    ap.add_argument("--split", choices=SPLITS, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--list_only", action="store_true")
    ap.add_argument("--qa", type=int, default=0)
    a = ap.parse_args()
    sys.path.insert(0, a.pie_root); sys.path.insert(0, os.path.join(a.pie_root, "utilities"))
    from pie_data import PIE
    pie = PIE(data_path=a.pie_root)
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, "samples.jsonl")

    if a.qa:
        rows = [json.loads(l) for l in open(path)]
        qa(rows, a.out, a.qa); sys.exit()

    db = pie.generate_database()
    rows, log = build_samples(db, SPLITS[a.split])
    with open(path, "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    pos = sum(r["label"] for r in rows)
    vids = {(r["set"], r["video"]) for r in rows}
    print(f"{len(rows)} tracks | {pos} positive ({pos/len(rows):.3f}) | {len(vids)} clips (= bootstrap clusters)")
    print("log:", dict(log))
    print("event_src:", Counter(r["event_src"] for r in rows))
    print("tracks with any missing speed:", sum(r["speed_missing"] > 0 for r in rows))
    crosscheck_with_pie_generator(pie, a.split, rows)
    if not a.list_only:
        extract(rows, a.out)
