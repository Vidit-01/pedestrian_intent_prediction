# ==== pidvlm.py : shared code for the PID-VLM pilot (samples, renderer, prompt) ====
# Tested locally; inlined verbatim into the Kaggle kernels by build_kernels.py.
import json, os, random, zlib
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict

import numpy as np
import cv2

SPLITS = {"train": ["set01", "set02", "set04"], "val": ["set05", "set06"], "test": ["set03"]}
OBS, TTE_MIN, TTE_MAX, PRE = 16, 30, 60, 30
OVERLAP = 0.6                                   # Kotseruba configs_default.yaml: 0.6 for PIE
TTE_STEP = max(1, int((1 - OVERLAP) * OBS))     # = 6 -> TTE in {30,36,...,60}, as action_predict.get_data_sequence
IMG_W, IMG_H = 1920, 1080
SEED = 0

# ------------------------------------------------------------------ prompt (pilot.md §3)
SYSTEM = "You are the perception module of a car with a front-facing camera."
SPEED_TMPL = "Over the last 0.5 seconds, the car's speed changed from {v0:.0f} km/h to {v1:.0f} km/h."
QUESTION = "Will this pedestrian start crossing the road in front of the car within the next 2 seconds?"


def user_text(speed, order, v0=None, v1=None):
    """order 'YN' -> 'Options: Yes / No', 'NY' -> 'Options: No / Yes'."""
    lines = ["The pedestrian of interest is marked with a red box."]
    if speed:
        lines.append(SPEED_TMPL.format(v0=v0, v1=v1))
    lines.append(QUESTION)
    a, b = ("Yes", "No") if order == "YN" else ("No", "Yes")
    lines.append(f"Options: {a} / {b}. Answer with one word.")
    return "\n".join(lines)


# ------------------------------------------------------------------ local annotation parser
# Mirrors PIE.generate_database fields used here. Used only for local testing; on Kaggle the
# official pie_data.PIE.generate_database() is used and compared with this parser.
_CROSS = {"not-crossing": 0, "crossing": 1, "crossing-irrelevant": -1}
_CROSSING = {"not-crossing": 0, "crossing": 1, "irrelevant": -1}


def load_db_local(root, sets):
    db = {}
    for s in sets:
        db[s] = {}
        adir = os.path.join(root, "annotations", s)
        for fn in sorted(os.listdir(adir)):
            if not fn.endswith("_annt.xml"):
                continue
            v = fn.replace("_annt.xml", "")
            tree = ET.parse(os.path.join(adir, fn))
            peds = {}
            for t in tree.findall("./track"):
                if t.get("label") != "pedestrian":
                    continue
                boxes = t.findall("./box")
                pid = boxes[0].find('./attribute[@name="id"]').text
                d = {"frames": [], "bbox": [], "behavior": {"cross": []}}
                for b in boxes:
                    if int(b.get("outside")) == 1:
                        continue
                    d["bbox"].append([float(b.get(k)) for k in ("xtl", "ytl", "xbr", "ybr")])
                    d["frames"].append(int(b.get("frame")))
                    d["behavior"]["cross"].append(_CROSS[b.find('./attribute[@name="cross"]').text])
                peds[pid] = d
            at = ET.parse(os.path.join(root, "annotations_attributes", s, v + "_attributes.xml"))
            for p in at.findall("./pedestrian"):
                a = {}
                for k, val in p.items():
                    if "id" in k:
                        continue
                    try:
                        a[k] = float(val) if k == "intention_prob" else int(val)
                    except ValueError:
                        a[k] = _CROSSING[val] if k == "crossing" else val
                if p.get("id") in peds:
                    peds[p.get("id")]["attributes"] = a
            veh = {}
            for f in ET.parse(os.path.join(root, "annotations_vehicle", s, v + "_obd.xml")).findall("./frame"):
                veh[int(f.get("id"))] = {k: float(x) for k, x in f.attrib.items() if k != "id"}
            db[s][v] = {"ped_annotations": peds, "vehicle_annotations": veh}
    return db


# ------------------------------------------------------------------ samples
def _speed_fields(speed, f0, f1):
    traj = [speed.get(f) for f in range(f0 - PRE, f1 + 1)]       # 30 pre-frames + 16 window = 46 values
    win = [speed.get(f) for f in range(f0, f1 + 1)]
    ok = [x for x in traj if x is not None]
    okw = [x for x in win if x is not None]
    return dict(speed_traj=traj, v0=speed.get(f0), v1=speed.get(f1),
                v_mean=(sum(okw) / len(okw)) if okw else None,
                v_range_win_pre=(max(ok) - min(ok)) if ok else None,
                speed_missing=sum(x is None for x in traj))


def _row(s, v, pid, p, i, by_frame, speed, **extra):
    frames, boxes, a = p["frames"], p["bbox"], p["attributes"]
    win = frames[i:i + OBS]
    r = dict(set=s, video=v, ped=pid, label=int(a["crossing"] > 0), crossing_attr=a["crossing"],
             irrelevant=int(a["crossing"] == -1), f0=win[0], f1=win[-1], frames=win,
             contiguous=int(win[-1] - win[0] == OBS - 1),
             boxes=[list(map(float, b)) for b in boxes[i:i + OBS]],
             others={str(f): [list(map(float, b)) for q, b in by_frame[f] if q != pid] for f in win},
             intention=a.get("intention_prob"), crossing_point=a.get("crossing_point"),
             track_start=frames[0], track_end=frames[-1], track_len=len(frames))
    r.update(_speed_fields(speed, win[0], win[-1]))
    r.update(extra)
    return r


def _video_index(vid):
    speed = {int(f): d["OBD_speed"] for f, d in vid["vehicle_annotations"].items()}
    by_frame = defaultdict(list)
    for pid, p in vid["ped_annotations"].items():
        for f, b in zip(p["frames"], p["bbox"]):
            by_frame[f].append((pid, b))
    return speed, by_frame


def build_s1(db, sets, seed=SEED):
    """Event-anchored windows exactly as Kotseruba's action_predict.get_data_sequence on top of
    pie_data._get_crossing (seq_type='crossing'): track truncated at crossing_point (inclusive), length L;
    window start i in range(L-16-60, L-16-30+1, 6); tte = L-(i+16). Irrelevant pedestrians (crossing=-1)
    are kept with label 0, as in the generator (activities = crossing > 0). Windows with i<0 (which the
    benchmark would slice with negative indices) are dropped and logged. One window per track, seed 0."""
    rng, log, rows = random.Random(seed), Counter(), []
    for s in sets:
        for v, vid in sorted(db[s].items()):
            speed, by_frame = _video_index(vid)
            for pid, p in sorted(vid["ped_annotations"].items()):
                a, frames = p["attributes"], p["frames"]
                cp = a.get("crossing_point")
                if cp not in frames:
                    log["cp_not_in_track"] += 1
                    continue
                if a["crossing"] != 1:     # PIE README: non-crosser crossing_point = last frame - 3 (check)
                    log[f"noncross_cp_minus_last={cp - frames[-1]}"] += 1
                L = frames.index(cp) + 1
                cands = []
                for i in range(L - OBS - TTE_MAX, L - OBS - TTE_MIN + 1, TTE_STEP):
                    if i < 0:
                        log["neg_start_window_dropped"] += 1
                        continue
                    cands.append(i)
                if not cands:
                    log["no_valid_window"] += 1
                    continue
                i = rng.choice(cands)
                row = _row(s, v, pid, p, i, by_frame, speed, tte=L - (i + OBS), event=cp,
                           n_cands=len(cands))
                log["noncontiguous_window"] += 1 - row["contiguous"]
                rows.append(row)
    return rows, log


def build_s2(db, sets, seed=SEED, nbins=10):
    """Phase-matched windows (pilot.md §1, our approximation of Shekh et al.).
    Candidate windows: 16 consecutive annotated frames ending at or before crossing_point and containing
    no frame with behaviour cross == 1. Positives: the latest candidate. r = (end frame - track start) /
    track length (frames). Non-crossers: draw a bin from the positives' r histogram (10 equal bins, seed 0),
    choose uniformly among the track's candidates in that bin; if the drawn bin is empty for this track,
    redraw among the bins where the track has candidates (weights = positives' histogram); drop the track
    if none of its candidate bins has positive mass."""
    log, pos_rows, neg_tracks = Counter(), [], []
    for s in sets:
        for v, vid in sorted(db[s].items()):
            speed, by_frame = _video_index(vid)
            for pid, p in sorted(vid["ped_annotations"].items()):
                a, frames, cross = p["attributes"], p["frames"], p["behavior"]["cross"]
                cp = a.get("crossing_point")
                if cp not in frames:
                    log["cp_not_in_track"] += 1
                    continue
                L = frames.index(cp) + 1
                T = frames[-1] - frames[0] + 1
                cands = []
                for i in range(0, L - OBS + 1):
                    if any(c == 1 for c in cross[i:i + OBS]):
                        continue
                    end = frames[i + OBS - 1]
                    cands.append((i, (end - frames[0]) / T))
                if not cands:
                    log["s2_no_valid_window"] += 1
                    continue
                if a["crossing"] == 1:
                    i, r = cands[-1]
                    pos_rows.append(_row(s, v, pid, p, i, by_frame, speed, r=r, event=cp,
                                         tte=cp - frames[i + OBS - 1], n_cands=len(cands)))
                else:
                    neg_tracks.append((s, v, pid, p, cands, by_frame, speed))
    hist = np.histogram([r["r"] for r in pos_rows], bins=nbins, range=(0, 1))[0].astype(float)
    rng = random.Random(seed)
    rows = list(pos_rows)
    for s, v, pid, p, cands, by_frame, speed in neg_tracks:
        binof = lambda r: min(int(r * nbins), nbins - 1)
        b = rng.choices(range(nbins), weights=hist)[0]
        inb = [c for c in cands if binof(c[1]) == b]
        if not inb:
            avail = sorted({binof(c[1]) for c in cands})
            w = [hist[k] for k in avail]
            if sum(w) == 0:
                log["s2_neg_dropped_no_bin_mass"] += 1
                continue
            b = rng.choices(avail, weights=w)[0]
            inb = [c for c in cands if binof(c[1]) == b]
            log["s2_neg_bin_redrawn"] += 1
        i, r = rng.choice(inb)
        cp = p["attributes"]["crossing_point"]
        rows.append(_row(s, v, pid, p, i, by_frame, speed, r=r, event=cp,
                         tte=cp - p["frames"][i + OBS - 1], n_cands=len(cands)))
    rows.sort(key=lambda r: (r["set"], r["video"], r["ped"]))
    log["s2_pos_r_hist"] = hist.astype(int).tolist()
    return rows, log


def smoke_subset(rows, n=40, frac_pos=0.3, seed=SEED):
    """First n S1 tracks after a seeded shuffle, stratified to ~30% positives."""
    order = list(range(len(rows)))
    random.Random(seed).shuffle(order)
    npos = round(n * frac_pos)
    pos = [k for k in order if rows[k]["label"] == 1][:npos]
    neg = [k for k in order if rows[k]["label"] == 0][:n - len(pos)]
    return sorted(rows[k]["ped"] for k in pos + neg)


# ------------------------------------------------------------------ geometry / renderer
RED = (0, 0, 255)          # BGR
GRAY = 128


def canvas_hw(width):
    return round(IMG_H * width / IMG_W), width     # 672 -> 378, 896 -> 504


def _scale_box(b, sc):
    return [b[0] * sc, b[1] * sc, b[2] * sc, b[3] * sc]


def expand_box(b, f=1.10):
    cx, cy, w, h = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2, b[2] - b[0], b[3] - b[1]
    return [cx - f * w / 2, cy - f * h / 2, cx + f * w / 2, cy + f * h / 2]


def _ibox(b, H, W):
    x1, y1 = max(0, int(np.floor(b[0]))), max(0, int(np.floor(b[1])))
    x2, y2 = min(W, int(np.ceil(b[2]))), min(H, int(np.ceil(b[3])))
    return x1, y1, x2, y2


def fill_ring_mean(img, b, ring):
    """Fill box b (float, canvas px) with the per-channel mean of a `ring`-px band around it."""
    H, W = img.shape[:2]
    x1, y1, x2, y2 = _ibox(b, H, W)
    if x2 <= x1 or y2 <= y1:
        return img
    X1, Y1, X2, Y2 = max(0, x1 - ring), max(0, y1 - ring), min(W, x2 + ring), min(H, y2 + ring)
    m = np.ones((Y2 - Y1, X2 - X1), bool)
    m[y1 - Y1:y2 - Y1, x1 - X1:x2 - X1] = False
    region = img[Y1:Y2, X1:X2]
    mean = region[m].reshape(-1, 3).mean(0) if m.any() else np.full(3, GRAY)
    img[y1:y2, x1:x2] = np.round(mean).astype(np.uint8)
    return img


def draw_box(img, b, color=RED, th=2):
    cv2.rectangle(img, (int(round(b[0])), int(round(b[1]))), (int(round(b[2])), int(round(b[3]))), color, th)
    return img


def _overlap(a, b):
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def area_offsets(row, width, k=3, seed=SEED, margin=3, tries=5000):
    """K seeded per-track offsets (dx, dy) in canvas px. The shifted expanded target box must stay inside the
    frame and must not overlap the (expanded + margin) target box or any other annotated pedestrian box,
    in all 16 frames. Returns (offsets, n_tries_used)."""
    H, W = canvas_hw(width)
    sc = width / IMG_W
    tb = [expand_box(_scale_box(b, sc)) for b in row["boxes"]]
    keep_out = [[[t[0] - margin, t[1] - margin, t[2] + margin, t[3] + margin]] +
                [_scale_box(o, sc) for o in row["others"][str(f)]] for t, f in zip(tb, row["frames"])]
    dx_lo, dx_hi = -min(t[0] for t in tb), W - max(t[2] for t in tb)
    dy_lo, dy_hi = -min(t[1] for t in tb), H - max(t[3] for t in tb)
    if dx_lo > dx_hi or dy_lo > dy_hi:
        return [], 0
    rng = random.Random(zlib.crc32(f"{seed}|{row['ped']}|{width}".encode()))
    out = []
    for n in range(1, tries + 1):
        dx, dy = rng.uniform(dx_lo, dx_hi), rng.uniform(dy_lo, dy_hi)
        ok = True
        for t, ko in zip(tb, keep_out):
            p = [t[0] + dx, t[1] + dy, t[2] + dx, t[3] + dy]
            if any(_overlap(p, q) for q in ko):
                ok = False
                break
        if ok:
            out.append((dx, dy))
            if len(out) == k:
                return out, n
    return out, tries


def render(frames_bgr, row, kind, width, offset=None):
    """frames_bgr: list of 16 canvas-size BGR uint8 images (already resized to `width`).
    kind in {'full','gray','pedmask','areamask'}. Returns list of 16 BGR images."""
    H, W = canvas_hw(width)
    sc = width / IMG_W
    ring = max(1, round(10 * width / 672))
    out = []
    for k, img in enumerate(frames_bgr):
        assert img.shape[:2] == (H, W), (img.shape, H, W)
        tb = _scale_box(row["boxes"][k], sc)
        if kind == "gray":
            out.append(np.full((H, W, 3), GRAY, np.uint8))
            continue
        im = img.copy()
        if kind == "pedmask":
            fill_ring_mean(im, expand_box(tb), ring)
        elif kind == "areamask":
            e = expand_box(tb)
            fill_ring_mean(im, [e[0] + offset[0], e[1] + offset[1], e[2] + offset[0], e[3] + offset[1]], ring)
        elif kind != "full":
            raise ValueError(kind)
        out.append(draw_box(im, tb))
    return out


def load_frames(frame_dir, row, width):
    d = os.path.join(frame_dir, f"w{width}", row["set"], row["video"])
    imgs = [cv2.imread(os.path.join(d, f"{f:05d}.jpg")) for f in row["frames"]]
    missing = [f for f, im in zip(row["frames"], imgs) if im is None]
    if missing:
        raise FileNotFoundError(f"{row['ped']}: missing frames {missing[:5]} in {d}")
    return imgs


def contact_sheet(imgs, cols=4, label=None, scale=0.5):
    th = [cv2.resize(i, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) for i in imgs]
    while len(th) % cols:
        th.append(np.zeros_like(th[0]))
    sheet = cv2.vconcat([cv2.hconcat(th[r:r + cols]) for r in range(0, len(th), cols)])
    if label:
        cv2.putText(sheet, label, (5, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    return sheet


# ------------------------------------------------------------------ scoring jobs
# condition -> (sample set, rendering, speed sentence on?)
CONDITIONS = {
    "C1": ("S1", "full", True), "C2": ("S1", "full", False),
    "C3": ("S1", "gray", True), "C4": ("S1", "gray", False),
    "C5": ("S1", "pedmask", True), "C6": ("S1", "areamask", True),
    "C7": ("S2", "full", True), "C8": ("S2", "full", False),
}


def make_jobs(s1_rows, s2_rows, width, peds=None, k_area=3):
    """One job = (track, condition, area-offset index, order). Grouped per (sample, rendering)."""
    jobs, notes = [], Counter()
    by = {"S1": {r["ped"]: r for r in s1_rows}, "S2": {r["ped"]: r for r in s2_rows}}
    for samp in ("S1", "S2"):
        for ped, row in sorted(by[samp].items()):
            if peds is not None and ped not in peds:
                continue
            offs = None
            for cond, (cs, kind, spd) in CONDITIONS.items():
                if cs != samp:
                    continue
                if spd and (row["v0"] is None or row["v1"] is None):
                    notes[f"{cond}_no_speed"] += 1
                    continue
                if kind == "areamask":
                    if offs is None:
                        offs, _ = area_offsets(row, width, k=k_area)
                    if len(offs) < k_area:
                        notes["C6_short_offsets"] += 1
                    reps = [(j, o) for j, o in enumerate(offs)]
                else:
                    reps = [(-1, None)]
                for j, o in reps:
                    for order in ("YN", "NY"):
                        jobs.append(dict(sample=samp, ped=ped, cond=cond, kind=kind, speed=spd,
                                         area_idx=j, offset=o, order=order))
    return jobs, notes



# ==== data_main.py : Kaggle CPU kernel. Samples + validation checks + frame extraction + QA sheets ====
# Replaces fast_setup.py v2 stages 1-3 (see deviations.md). Videos come from the attached Kaggle dataset
# trnhuminhtr/pedestrian-intention-estimation-pie instead of the York server.
import glob, hashlib, json, os, random, subprocess, sys, time
from collections import Counter

OUT = "/kaggle/working/pie_val"
os.makedirs(OUT, exist_ok=True)
REPORT = {}


def say(*a):
    print(*a, flush=True)


def dump(name, rows):
    with open(os.path.join(OUT, name), "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")


# ---------------------------------------------------------------- 0. PIE repo (official code + annotations)
REPO = "/kaggle/working/PIE"
if not os.path.isdir(REPO):
    subprocess.run(["git", "clone", "-q", "https://github.com/aras62/PIE.git", REPO], check=True)
for z in ("annotations", "annotations_vehicle", "annotations_attributes"):
    if not os.path.isdir(os.path.join(REPO, "annotations", z)):
        subprocess.run(["unzip", "-q", "-o", f"{z}.zip"], cwd=os.path.join(REPO, "annotations"), check=True)
REPORT["pie_repo_commit"] = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True,
                                           text=True).stdout.strip()
# pie_data expects <root>/annotations/setXX, <root>/annotations_vehicle, ... -> root = REPO/annotations
PIE_ROOT = os.path.join(REPO, "annotations")
sys.path.insert(0, os.path.join(REPO, "utilities"))
from pie_data import PIE  # noqa: E402

pie = PIE(data_path=PIE_ROOT)
db = pie.generate_database()

# ---------------------------------------------------------------- 1. local parser == official database?
loc = load_db_local(PIE_ROOT, SPLITS["train"] + SPLITS["val"])
mm = Counter()
for s in loc:
    for v in loc[s]:
        for pid, p in loc[s][v]["ped_annotations"].items():
            q = db[s][v]["ped_annotations"].get(pid)
            if q is None:
                mm["missing_ped"] += 1; continue
            mm["frames"] += p["frames"] != q["frames"]
            mm["bbox"] += p["bbox"] != q["bbox"]
            mm["cross"] += p["behavior"]["cross"] != q["behavior"]["cross"]
            for k in ("crossing", "crossing_point", "intention_prob"):
                mm[k] += p["attributes"].get(k) != q["attributes"].get(k)
        sp = {f: d["OBD_speed"] for f, d in loc[s][v]["vehicle_annotations"].items()}
        sq = {f: d["OBD_speed"] for f, d in db[s][v]["vehicle_annotations"].items()}
        mm["obd_speed"] += sp != sq
REPORT["local_parser_vs_official_mismatches"] = dict(mm)
say("local parser vs official database mismatches:", dict(mm))

# ---------------------------------------------------------------- 2. samples (from the OFFICIAL database)
s1, log1 = build_s1(db, SPLITS["val"])
s2, log2 = build_s2(db, SPLITS["val"])
tr, logt = build_s1(db, SPLITS["train"])
for name, rows, log in (("val_S1", s1, log1), ("val_S2", s2, log2), ("train_S1", tr, logt)):
    pos = sum(r["label"] for r in rows)
    clips = len({(r["set"], r["video"]) for r in rows})
    info = dict(n=len(rows), pos=pos, pos_rate=round(pos / len(rows), 4), clips=clips,
                irrelevant=sum(r["irrelevant"] for r in rows),
                tracks_with_missing_speed=sum(r["speed_missing"] > 0 for r in rows),
                tte=dict(sorted(Counter(r["tte"] for r in rows).items())), log=dict(log))
    REPORT[name] = info
    say(name, json.dumps(info))


# ---------------------------------------------------------------- 3. cross-check with PIE's benchmark generator
def crosscheck(split, rows):
    opts = {"fstride": 1, "sample_type": "all", "height_rng": [0, float("inf")], "squarify_ratio": 0,
            "data_split_type": "default", "seq_type": "crossing", "min_track_size": 16,  # Kotseruba default
            "random_params": {"ratios": None, "val_data": True, "regen_data": False},
            "kfold_params": {"num_folds": 5, "fold": 1}}
    seq = pie.generate_data_trajectory_sequence(split, **opts)
    gen = {}
    for imgs, pids, act in zip(seq["image"], seq["pid"], seq["activities"]):
        pid = pids[-1][0]
        fr = [int(os.path.splitext(os.path.basename(x))[0]) for x in imgs]
        gen[pid] = (fr, act[0][0])
    ours = {r["ped"]: r for r in rows}
    common = set(ours) & set(gen)
    ev_mm = [p for p in common if ours[p]["event"] != gen[p][0][-1]]
    lab_mm = [p for p in common if ours[p]["label"] != gen[p][1]]
    # window check: our window must be one of the benchmark's candidate windows on the generator's sequence
    win_mm, tte_mm = [], []
    for p in common:
        fr = gen[p][0]
        L = len(fr)
        cand = {tuple(fr[i:i + OBS]): L - (i + OBS)
                for i in range(L - OBS - TTE_MAX, L - OBS - TTE_MIN + 1, TTE_STEP) if i >= 0}
        w = tuple(ours[p]["frames"])
        if w not in cand:
            win_mm.append(p)
        elif cand[w] != ours[p]["tte"]:
            tte_mm.append(p)
    only_gen = sorted(set(gen) - set(ours))
    # benchmark would have produced windows for these only via negative slice indices (or none at all)
    only_gen_len = Counter(min(len(gen[p][0]) // 10 * 10, 80) for p in only_gen)
    res = dict(ours=len(ours), generator=len(gen), common=len(common), event_mismatches=len(ev_mm),
               label_mismatches=len(lab_mm), window_not_in_benchmark_candidates=len(win_mm),
               tte_mismatches=len(tte_mm), only_ours=len(set(ours) - set(gen)), only_generator=len(only_gen),
               only_generator_tracklen_hist=dict(only_gen_len), examples=ev_mm[:5] + lab_mm[:5] + win_mm[:5])
    say(f"cross-check [{split}]:", json.dumps(res))
    return res


REPORT["crosscheck_val"] = crosscheck("val", s1)
REPORT["crosscheck_train"] = crosscheck("train", tr)

# ---------------------------------------------------------------- 4. S3 tau rule, smoke subset, outputs
vr = [r["v_range_win_pre"] for r in s1 if r["v_range_win_pre"] is not None]
tau = 2.0
while sum(x < tau for x in vr) / len(s1) < 0.30:
    tau += 1.0
for r in s1:
    r["S3"] = int(r["v_range_win_pre"] is not None and r["v_range_win_pre"] < tau)
REPORT["S3"] = dict(tau_kmh=tau, n=sum(r["S3"] for r in s1), frac=round(sum(r["S3"] for r in s1) / len(s1), 4),
                    pos=sum(r["S3"] * r["label"] for r in s1),
                    excluded_missing_speed=sum(r["v_range_win_pre"] is None for r in s1))
smoke = smoke_subset(s1)
REPORT["smoke"] = dict(n=len(smoke), pos=sum(r["label"] for r in s1 if r["ped"] in smoke), peds=smoke)
say("S3:", REPORT["S3"], "| smoke:", REPORT["smoke"]["n"], REPORT["smoke"]["pos"])
dump("samples_val_S1.jsonl", s1)
dump("samples_val_S2.jsonl", s2)
dump("samples_train_S1.jsonl", tr)
json.dump(smoke, open(os.path.join(OUT, "smoke_peds.json"), "w"))

import csv  # noqa: E402
for name, rows in (("samples_val_S1.csv", s1), ("samples_val_S2.csv", s2)):
    with open(os.path.join(OUT, name), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["track_id", "set", "video", "f0", "f1", "tte", "label", "irrelevant", "v0", "v1",
                    "v_range_win_pre", "S3", "r"])
        for r in rows:
            w.writerow([r["ped"], r["set"], r["video"], r["f0"], r["f1"], r["tte"], r["label"], r["irrelevant"],
                        r["v0"], r["v1"], r["v_range_win_pre"], r.get("S3", ""), r.get("r", "")])

# ---------------------------------------------------------------- 5. frame extraction (from attached clips)
hits = glob.glob("/kaggle/input/**/PIE_clips", recursive=True)
assert hits, "PIE_clips not found under /kaggle/input"
CLIPS = sorted(hits, key=len)[0]
say("clips dir:", CLIPS)
WIDTHS = (672, 896)
need = {}
for r in s1 + s2:
    need.setdefault((r["set"], r["video"]), set()).update(r["frames"])
ext = {}
for (s, v), fset in sorted(need.items()):
    dirs = {w: os.path.join(OUT, "frames", f"w{w}", s, v) for w in WIDTHS}
    for d in dirs.values():
        os.makedirs(d, exist_ok=True)
    if all(os.path.exists(f"{dirs[w]}/{f:05d}.jpg") for w in WIDTHS for f in fset):
        continue
    t0 = time.time()
    cap = cv2.VideoCapture(os.path.join(CLIPS, s, v + ".mp4"))
    n_clip = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    f, last, got = 0, max(fset), 0
    while f <= last and cap.grab():                 # 0-based sequential decode, as PIE's extractor
        if f in fset:
            ok, img = cap.retrieve()
            if ok:
                assert img.shape[:2] == (IMG_H, IMG_W), img.shape
                for w in WIDTHS:
                    h = canvas_hw(w)[0]
                    im = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
                    cv2.imwrite(f"{dirs[w]}/{f:05d}.jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 90])
                got += 1
        f += 1
    cap.release()
    n_ann = int(__import__("xml.etree.ElementTree", fromlist=["x"]).parse(
        os.path.join(PIE_ROOT, "annotations", s, v + "_annt.xml")).find("meta/task/size").text)
    ext[f"{s}/{v}"] = dict(needed=len(fset), written=got, clip_frames=n_clip, annotated_frames=n_ann,
                           secs=round(time.time() - t0))
    say(s, v, ext[f"{s}/{v}"])
REPORT["extraction"] = ext

# ---------------------------------------------------------------- 6. QA sheets (fast_setup style, 30 tracks)
FR = os.path.join(OUT, "frames")
os.makedirs(os.path.join(OUT, "qa"), exist_ok=True)
rng = random.Random(1)
for r in rng.sample(s1, 30):
    imgs = load_frames(FR, r, 672)
    sc = 672 / IMG_W
    tiles = []
    for k in (0, 5, 10, 15):
        im = imgs[k].copy()
        for b in r["others"][str(r["frames"][k])]:
            draw_box(im, [c * sc for c in b], (0, 255, 255), 1)
        draw_box(im, [c * sc for c in r["boxes"][k]])
        cv2.putText(im, f"{r['ped']} f{r['frames'][k]} y={r['label']} tte={r['tte']} irr={r['irrelevant']}",
                    (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        tiles.append(im)
    cv2.imwrite(os.path.join(OUT, "qa", f"{r['ped']}.jpg"),
                cv2.vconcat([cv2.hconcat(tiles[:2]), cv2.hconcat(tiles[2:])]))

# ---------------------------------------------------------------- 7. renderer checks on ALL tracks + visual QA
offs_stats = Counter()
area_info = {}
for r in s1:
    offs, ntries = area_offsets(r, 672)
    offs_stats[len(offs)] += 1
    e = expand_box([c * 672 / IMG_W for c in r["boxes"][-1]])
    area_info[r["ped"]] = dict(n=len(offs), tries=ntries, offsets=offs,
                               patch_area_px=round((e[2] - e[0]) * (e[3] - e[1]), 1))
REPORT["areamask_offsets_found"] = dict(offs_stats)
areas = sorted(a["patch_area_px"] for a in area_info.values())
REPORT["areamask_patch_area_px_quartiles"] = [areas[len(areas) // 4], areas[len(areas) // 2], areas[3 * len(areas) // 4]]
mags = sorted((dx * dx + dy * dy) ** 0.5 for a in area_info.values() for dx, dy in a["offsets"])
REPORT["areamask_offset_len_px_quartiles"] = [round(mags[len(mags) // 4]), round(mags[len(mags) // 2]),
                                              round(mags[3 * len(mags) // 4])]
json.dump(area_info, open(os.path.join(OUT, "areamask_offsets_w672.json"), "w"))
say("areamask offsets found per track:", dict(offs_stats), REPORT["areamask_patch_area_px_quartiles"])

os.makedirs(os.path.join(OUT, "contact_sheets"), exist_ok=True)
for r in random.Random(2).sample(s1, 20):
    imgs = load_frames(FR, r, 672)
    offs = area_info[r["ped"]]["offsets"]
    for kind in ("full", "gray", "pedmask", "areamask"):
        if kind == "areamask" and not offs:
            continue
        out = render(imgs, r, kind, 672, offset=offs[0] if kind == "areamask" else None)
        cond = {"full": "C1", "gray": "C3", "pedmask": "C5", "areamask": "C6"}[kind]
        if kind == "areamask":    # outline every offset's patch in cyan (QA only) on top of offset 0 render
            sc = 672 / IMG_W
            for dx, dy in offs:
                for im, b in zip(out, r["boxes"]):
                    e = expand_box([c * sc for c in b])
                    draw_box(im, [e[0] + dx, e[1] + dy, e[2] + dx, e[3] + dy], (255, 255, 0), 1)
        sheet = contact_sheet(out, cols=4, label=f"{r['ped']} {cond} y={r['label']}")
        cv2.imwrite(os.path.join(OUT, "contact_sheets", f"{r['ped']}_{cond}.jpg"), sheet,
                    [cv2.IMWRITE_JPEG_QUALITY, 85])

# ---------------------------------------------------------------- 8. report + hashes
for fn in ("samples_val_S1.jsonl", "samples_val_S2.jsonl", "samples_train_S1.jsonl"):
    REPORT.setdefault("sha256", {})[fn] = hashlib.sha256(open(os.path.join(OUT, fn), "rb").read()).hexdigest()
json.dump(REPORT, open(os.path.join(OUT, "setup_report.json"), "w"), indent=1)
subprocess.run(["rm", "-rf", REPO])          # keep the output small (annotations are re-derivable)
subprocess.run(["tar", "-cf", "frames.tar", "frames"], cwd=OUT, check=True)   # one file instead of ~15k
subprocess.run(["rm", "-rf", os.path.join(OUT, "frames")], check=True)
say("frames.tar MB:", round(os.path.getsize(os.path.join(OUT, "frames.tar")) / 1e6))
say("DONE")
