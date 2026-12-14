"""PIE annotation parsing, segments, WACV'21 evaluation windows, phase-matched negatives and GPS ego plans."""
import glob
import os
import xml.etree.ElementTree as ET
from multiprocessing import Pool

import numpy as np
import pandas as pd

PIE_SPLITS = {"train": ["set01", "set02", "set04"], "val": ["set05", "set06"], "test": ["set03"]}
SET2SPLIT = {s: k for k, v in PIE_SPLITS.items() for s in v}
IMG_W, IMG_H = 1920, 1080
FPS = 30.0


def find_pie_root(base="/kaggle/input"):
    hits = glob.glob(os.path.join(base, "**", "annotations_vehicle"), recursive=True)
    if not hits:
        raise FileNotFoundError("PIE annotations_vehicle not found under " + base)
    return os.path.dirname(sorted(hits, key=len)[0])


def list_videos(root):
    vids = []
    for p in sorted(glob.glob(os.path.join(root, "annotations", "set*", "video_*_annt.xml"))):
        s = os.path.basename(os.path.dirname(p))
        v = os.path.basename(p).replace("_annt.xml", "")
        if os.path.exists(video_path(root, s, v)):
            vids.append((s, v))
    return vids


def video_path(root, s, v):
    return os.path.join(root, "PIE_clips", s, v + ".mp4")


def _parse_video(args):
    root, s, v = args
    tree = ET.parse(os.path.join(root, "annotations", s, v + "_annt.xml")).getroot()
    nframes = int(tree.find("meta/task/size").text)
    rows, vrows = [], []
    for t in tree.findall("track"):
        if t.get("label") == "vehicle":
            for b in t.findall("box"):
                if b.get("outside") != "1":
                    vrows.append((int(b.get("frame")), float(b.get("xtl")), float(b.get("ytl")), float(b.get("xbr")), float(b.get("ybr"))))
            continue
        if t.get("label") != "pedestrian":
            continue
        for b in t.findall("box"):
            if b.get("outside") == "1":
                continue
            a = {x.get("name"): x.text for x in b.findall("attribute")}
            rows.append(
                (
                    a["id"],
                    int(b.get("frame")),
                    float(b.get("xtl")),
                    float(b.get("ytl")),
                    float(b.get("xbr")),
                    float(b.get("ybr")),
                    {"none": 0, "part": 1, "full": 2}.get(a.get("occlusion"), 0),
                    {"not-crossing": 0, "crossing": 1, "crossing-irrelevant": -1}.get(a.get("cross"), -1),
                    1 if a.get("action") == "walking" else 0,
                    1 if a.get("look") == "looking" else 0,
                )
            )
    fr = pd.DataFrame(rows, columns=["pid", "frame", "x1", "y1", "x2", "y2", "occ", "cross", "walk", "look"])
    fr["set"] = s
    fr["video"] = v
    attrs = []
    ap = os.path.join(root, "annotations_attributes", s, v + "_attributes.xml")
    if os.path.exists(ap):
        for p in ET.parse(ap).getroot():
            d = p.attrib
            attrs.append(
                dict(
                    pid=d["id"],
                    crossing=int(d.get("crossing", -1)),
                    crossing_point=int(d.get("crossing_point", -1)),
                    critical_point=int(d.get("critical_point", -1)),
                    intention_prob=float(d.get("intention_prob", "nan")),
                )
            )
    veh = ET.parse(os.path.join(root, "annotations_vehicle", s, v + "_obd.xml")).getroot()
    gps = np.zeros(max(nframes, len(veh)), dtype=np.float64)
    ids = []
    for f in veh:
        i = int(f.get("id"))
        gps[i] = float(f.get("GPS_speed")) / 3.6  # km/h -> m/s
        ids.append(i)
    # forward-fill any missing tail
    last = max(ids)
    gps[last + 1 :] = gps[last]
    vb = {}
    for f, a, b, c, d in vrows:
        vb.setdefault(f, []).append((a, b, c, d))
    return s, v, fr, attrs, gps, nframes, vb


def parse_all(root, videos, workers=4):
    with Pool(workers) as pool:
        res = pool.map(_parse_video, [(root, s, v) for s, v in videos])
    frames, attrs, gps, nfr = [], [], {}, {}
    vehicle_boxes = {}
    for s, v, fr, at, g, n, vb in res:
        vehicle_boxes[(s, v)] = vb
        frames.append(fr)
        for a in at:
            a["set"], a["video"] = s, v
        attrs.extend(at)
        gps[(s, v)] = g
        nfr[(s, v)] = n
    frames = pd.concat(frames, ignore_index=True).sort_values(["pid", "frame"]).reset_index(drop=True)
    peds = frames.groupby("pid").agg(
        set=("set", "first"), video=("video", "first"), start=("frame", "min"), end=("frame", "max"), n=("frame", "size")
    )
    peds["h_med"] = (frames["y2"] - frames["y1"]).groupby(frames["pid"]).median()
    at = pd.DataFrame(attrs).set_index("pid") if attrs else pd.DataFrame()
    peds = peds.join(at[["crossing", "crossing_point", "critical_point", "intention_prob"]], how="left")
    peds["crossing"] = peds["crossing"].fillna(-1).astype(int)
    peds["crossing_point"] = peds["crossing_point"].fillna(-1).astype(int)
    peds["split"] = peds["set"].map(SET2SPLIT)
    nfr["vehicle_boxes"] = vehicle_boxes  # per video: frame -> vehicle boxes (GPS proxy masking only)
    return frames, peds.reset_index(), gps, nfr


# ----------------------------------------------------------------------------------------- segments
def build_segments(frames, peds, seg_len=16, stride=8, crop_margin=2.0, min_side=32.0):
    """Cut every pedestrian track into overlapping segments (16 frames, stride 8) over contiguous runs."""
    side = dict(zip(peds["pid"], np.maximum(crop_margin * peds["h_med"].values, min_side)))
    rows, boxes = [], []
    run_id = 0
    for pid, g in frames.groupby("pid", sort=True):
        f = g["frame"].values
        bx = g[["x1", "y1", "x2", "y2"]].values.astype(np.float32)
        walk = g["walk"].values
        cuts = np.where(np.diff(f) != 1)[0] + 1
        for a, b in zip(np.r_[0, cuts], np.r_[cuts, len(f)]):
            n = b - a
            j = 0
            for st in range(a, b - seg_len + 1, stride):
                rows.append((pid, g["set"].iat[0], g["video"].iat[0], run_id, j, int(f[st]), int(f[st + seg_len - 1]), int(walk[st + seg_len - 1]), side[pid]))
                boxes.append(bx[st : st + seg_len])
                j += 1
            run_id += 1
    segs = pd.DataFrame(rows, columns=["pid", "set", "video", "run", "seq", "start", "end", "walk_end", "crop_side"])
    segs["split"] = segs["pid"].map(dict(zip(peds["pid"], peds["split"])))
    segs.index.name = "seg_id"
    return segs.reset_index(), np.stack(boxes).astype(np.float32)


def sequence_index(segs, Tp=2, H=4, need_future=True):
    """For every segment t with Tp-1 predecessors (and H successors) in the same run: (past ids, future ids)."""
    key = {(r, q): i for i, r, q in zip(segs["seg_id"].values, segs["run"].values, segs["seq"].values)}
    past, fut, pres = [], [], []
    for i, r, q in zip(segs["seg_id"].values, segs["run"].values, segs["seq"].values):
        p = [key.get((r, q - Tp + 1 + k)) for k in range(Tp)]
        if any(x is None for x in p):
            continue
        fu = [key.get((r, q + h)) for h in range(1, H + 1)]
        if need_future and any(x is None for x in fu):
            continue
        past.append(p)
        fut.append(fu)
        pres.append(i)
    return np.array(pres, dtype=np.int64), np.array(past, dtype=np.int64), np.array(fut, dtype=np.int64)


# ----------------------------------------------------------------------------------------- windows
def _present_segment(seg_by_pid, pid, end_frame, Tp):
    """Last segment of this pedestrian ending at or before end_frame, plus Tp-1 predecessors (padded)."""
    g = seg_by_pid.get(pid)
    if g is None:
        return None
    ends, ids, runs, seqs = g
    k = np.searchsorted(ends, end_frame, side="right") - 1
    if k < 0:
        return None
    past = [ids[k]]
    pad = 0
    kk = k
    for _ in range(Tp - 1):
        if kk - 1 >= 0 and runs[kk - 1] == runs[kk] and seqs[kk - 1] == seqs[kk] - 1:
            kk -= 1
            past.insert(0, ids[kk])
        else:
            past.insert(0, past[0])
            pad = 1
    return past, pad


def build_windows(frames, peds, segs, obs_len=16, tte=(30, 60), overlap=0.6, min_track=76, Tp=2):
    """WACV'21 benchmark protocol (Kotseruba et al.): sequences up to the crossing_point event,
    16-frame observations ending 30-60 frames before the event, step int((1-overlap)*obs_len)."""
    step = max(1, int((1 - overlap) * obs_len))
    seg_by_pid = {}
    for pid, g in segs.sort_values(["pid", "end"]).groupby("pid"):
        seg_by_pid[pid] = (g["end"].values, g["seg_id"].values, g["run"].values, g["seq"].values)
    fr_by_pid = {pid: g for pid, g in frames.groupby("pid")}
    rows = []
    for _, p in peds.iterrows():
        if p["crossing"] < 0 or p["crossing_point"] < 0:
            continue
        g = fr_by_pid[p["pid"]]
        g = g[g["frame"] <= p["crossing_point"]]
        L = len(g)
        if L < min_track:
            continue
        f = g["frame"].values
        s0, s1 = L - obs_len - tte[1], L - obs_len - tte[0]
        for i in range(s0, s1 + 1, step):
            e = int(f[i + obs_len - 1])
            ps = _present_segment(seg_by_pid, p["pid"], e, Tp)
            if ps is None:
                continue
            past, pad = ps
            last = g.iloc[i + obs_len - 1]
            rows.append(
                dict(
                    pid=p["pid"], set=p["set"], video=p["video"], split=p["split"], label=int(p["crossing"]),
                    obs_start=int(f[i]), obs_end=e, tte=int(L - (i + obs_len)), track_end=int(p["end"]),
                    t_to_track_end=int(p["end"] - e), present_seg=int(past[-1]), past_segs=list(map(int, past)),
                    pad_past=pad, walk=int(last["walk"]), look=int(last["look"]), kind="standard",
                )
            )
    return pd.DataFrame(rows)


def build_phase_matched(frames, peds, segs, win, split="test", obs_len=16, Tp=2, step=6, bin_w=15, seed=0):
    """Phase-matched negatives (track-end confound control): negatives drawn from non-crossing pedestrians
    so that their time-to-track-end distribution matches the positives'. Positives are the standard ones."""
    rng = np.random.default_rng(seed)
    w = win[win["split"] == split]
    pos = w[w["label"] == 1]
    n_neg = int((w["label"] == 0).sum())
    seg_by_pid = {}
    for pid, g in segs.sort_values(["pid", "end"]).groupby("pid"):
        seg_by_pid[pid] = (g["end"].values, g["seg_id"].values, g["run"].values, g["seq"].values)
    cand = []
    negp = peds[(peds["split"] == split) & (peds["crossing"] == 0)]
    fr_by_pid = {pid: g for pid, g in frames[frames["pid"].isin(negp["pid"])].groupby("pid")}
    for _, p in negp.iterrows():
        g = fr_by_pid.get(p["pid"])
        if g is None or len(g) < obs_len:
            continue
        f = g["frame"].values
        for i in range(0, len(g) - obs_len + 1, step):
            e = int(f[i + obs_len - 1])
            ps = _present_segment(seg_by_pid, p["pid"], e, Tp)
            if ps is None:
                continue
            last = g.iloc[i + obs_len - 1]
            cand.append(
                dict(
                    pid=p["pid"], set=p["set"], video=p["video"], split=split, label=0, obs_start=int(f[i]), obs_end=e,
                    tte=-1, track_end=int(p["end"]), t_to_track_end=int(p["end"] - e), present_seg=int(ps[0][-1]),
                    past_segs=list(map(int, ps[0])), pad_past=ps[1], walk=int(last["walk"]), look=int(last["look"]),
                    kind="phase_matched",
                )
            )
    cand = pd.DataFrame(cand)
    if len(cand) == 0 or len(pos) == 0:
        return pd.concat([pos.assign(kind="phase_matched")], ignore_index=True)
    pb = (pos["t_to_track_end"] // bin_w).values
    cb = (cand["t_to_track_end"] // bin_w).values
    bins, cnt = np.unique(pb, return_counts=True)
    want = np.round(cnt / cnt.sum() * n_neg).astype(int)
    picks = []
    for b, k in zip(bins, want):
        pool = np.where(cb == b)[0]
        if len(pool) == 0:
            # nearest available bin
            nb = np.unique(cb)[np.argmin(np.abs(np.unique(cb) - b))]
            pool = np.where(cb == nb)[0]
        picks.append(rng.choice(pool, size=k, replace=len(pool) < k))
    neg = cand.iloc[np.concatenate(picks)] if picks else cand.iloc[:0]
    return pd.concat([pos.assign(kind="phase_matched"), neg], ignore_index=True)


# ----------------------------------------------------------------------------------------- ego / GPS
def smooth_speed(v, win=15):
    k = np.ones(win) / win
    vp = np.pad(v, (win // 2, win - 1 - win // 2), mode="edge")
    return np.convolve(vp, k, mode="valid")


def ego_tables(gps, lag=0, win=15):
    """Smoothed GPS speed (m/s) and acceleration (m/s^2) per video frame, with an optional global lag shift
    (positive lag = GPS lags the video by `lag` frames, so v_video[f] = v_gps[f + lag])."""
    out = {}
    for k, v in gps.items():
        if lag:
            v = np.r_[v[lag:], np.repeat(v[-1], lag)] if lag > 0 else np.r_[np.repeat(v[0], -lag), v[:lag]]
        vs = smooth_speed(v, win)
        out[k] = (vs.astype(np.float32), (np.gradient(vs) * FPS).astype(np.float32))
    return out


def _at(arr, f):
    return arr[np.clip(f, 0, len(arr) - 1)]


def logged_plans(segs, ego, H=4, stride=8):
    """Logged ego plan for each segment as the present: (speed, accel) at the ends of the H future segments."""
    P = np.zeros((len(segs), H, 2), dtype=np.float32)
    past = np.zeros((len(segs), 2, 2), dtype=np.float32)
    v0 = np.zeros(len(segs), dtype=np.float32)
    dec = np.zeros(len(segs), dtype=np.float32)
    for (s, v), g in segs.groupby(["set", "video"]):
        vs, acc = ego[(s, v)]
        e = g["end"].values
        idx = g.index.values
        for h in range(1, H + 1):
            P[idx, h - 1, 0] = _at(vs, e + stride * h)
            P[idx, h - 1, 1] = _at(acc, e + stride * h)
        past[idx, 0, 0], past[idx, 0, 1] = _at(vs, e - stride), _at(acc, e - stride)
        past[idx, 1, 0], past[idx, 1, 1] = _at(vs, e), _at(acc, e)
        v0[idx] = _at(vs, e)
        # mean acceleration over the past window (Tp=2 segments = 24 frames ending at e)
        cs = np.r_[0, np.cumsum(acc)]
        a0 = np.clip(e - 23, 0, len(acc) - 1)
        a1 = np.clip(e, 0, len(acc) - 1)
        dec[idx] = (cs[a1 + 1] - cs[a0]) / (a1 - a0 + 1)
    return P, past, v0, dec


def decel_plan(v0, d, H=4, stride=8):
    """Counterfactual plan: decelerate at d m/s^2 from v0 (to a stop). d=0 is 'maintain' (constant speed)."""
    tau = stride * np.arange(1, H + 1) / FPS
    v = np.maximum(v0[:, None] - d * tau[None], 0.0)
    a = np.where(v0[:, None] - d * tau[None] > 0, -float(d), 0.0) * np.ones_like(v)
    return np.stack([v, a], -1).astype(np.float32)


PLAN_SCALE = np.array([10.0, 2.0], dtype=np.float32)  # speed /10 m/s, accel /2 m/s^2


def norm_plan(P):
    return P / PLAN_SCALE


def box_features(b16):
    """(…,16,4) x1y1x2y2 (stabilised, full-res) -> 124-d: normalised (cx,cy,w,h) x16 + deltas x15."""
    b = np.asarray(b16, dtype=np.float32)
    cx = (b[..., 0] + b[..., 2]) / 2 / IMG_W
    cy = (b[..., 1] + b[..., 3]) / 2 / IMG_H
    w = (b[..., 2] - b[..., 0]) / IMG_W
    h = (b[..., 3] - b[..., 1]) / IMG_H
    x = np.stack([cx, cy, w, h], -1)
    d = (x[..., 1:, :] - x[..., :-1, :]) * 10.0
    return np.concatenate([x.reshape(*x.shape[:-2], -1), d.reshape(*d.shape[:-2], -1)], -1).astype(np.float32)
