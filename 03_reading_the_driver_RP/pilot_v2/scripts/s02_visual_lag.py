"""Step 0.2 (Kaggle, CPU): visual ego-deceleration vs. OBD / GPS / IMU on 10 clear braking clips.

Visual speed proxy: median Farneback flow magnitude (px/frame at 480x270) in a road region of interest
(rows 55-80 %, columns 15-85 % of the image) with every annotated pedestrian and vehicle box masked.
On a flat road with a fixed camera this is proportional to ego speed, so its derivative is an
ego-acceleration proxy that is independent of the vehicle logger.

Lag convention: corr(a_video[t], a_sensor[t + L]) peaks at L > 0  ->  the sensor lags the video by L frames.
"""
import json
import os
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

FPS = 30
SEED = 42
N_CLIPS = 10
PRE_S, POST_S = 3.0, 4.0           # clip = [onset - 3 s, onset + 4 s]
MIN_DROP_MS = 3.0                  # "clear braking": smoothed OBD speed drops >= 3 m/s within 3 s
MIN_START_MS = 5.0
MAX_LAG = 45
SG_WIN, SG_ORD = 15, 2
SMALL = (480, 270)
ROI_ROWS, ROI_COLS = (0.55, 0.80), (0.15, 0.85)
FIELDS = ["OBD_speed", "GPS_speed", "accX", "accY", "accZ"]

INPUT = Path(os.environ.get("PILOT_INPUT", "/kaggle/input"))
OUT = Path(os.environ.get("PILOT_WORKING", "/kaggle/working"))
(OUT / "clips").mkdir(parents=True, exist_ok=True)


def find_dir(name):
    for p in sorted(INPUT.rglob(name)):
        if p.is_dir() and any(c.name.startswith("set0") for c in p.iterdir()):
            return p
    raise FileNotFoundError(name)


ANN, VEH, CLIPS = find_dir("annotations"), find_dir("annotations_vehicle"), find_dir("PIE_clips")
print("annotations:", ANN, "| vehicle:", VEH, "| clips:", CLIPS)


def vehicle_signals(set_id, vid):
    fr = ET.parse(VEH / set_id / f"{vid}_obd.xml").getroot().findall("./frame")
    return pd.DataFrame({f: [float(x.get(f)) for x in fr] for f in FIELDS},
                        index=[int(x.get("id")) for x in fr]).sort_index()


def boxes_by_frame(set_id, vid, frames):
    root = ET.parse(ANN / set_id / f"{vid}_annt.xml").getroot()
    W = int(root.find("./meta/task/original_size/width").text)
    H = int(root.find("./meta/task/original_size/height").text)
    out = {f: [] for f in frames}
    for t in root.findall("./track"):
        if t.get("label") not in ("pedestrian", "vehicle"):
            continue
        for b in t.findall("./box"):
            f = int(b.get("frame"))
            if f in out and int(b.get("outside")) == 0:
                out[f].append([float(b.get(k)) for k in ("xtl", "ytl", "xbr", "ybr")])
    return out, W, H, int(root.find("./meta/task/size").text)


# ---------------------------------------------------------------- choose clips (OBD-defined braking)
rng = np.random.default_rng(SEED)
cands = []
for set_dir in sorted(VEH.iterdir()):
    for xml in sorted(set_dir.glob("*_obd.xml")):
        vid = xml.name.replace("_obd.xml", "")
        sig = vehicle_signals(set_dir.name, vid)
        v = savgol_filter(sig["OBD_speed"].to_numpy() / 3.6, 31, 2)
        drop = v[:-3 * FPS] - v[3 * FPS:]
        ok = np.flatnonzero((drop >= MIN_DROP_MS) & (v[:-3 * FPS] >= MIN_START_MS))
        ok = ok[(ok > PRE_S * FPS + 5) & (ok < len(v) - (POST_S + 3) * FPS)]
        if len(ok):
            cands.append((set_dir.name, vid, int(ok[0])))   # first qualifying braking event per video
pick = [cands[i] for i in sorted(rng.choice(len(cands), size=min(N_CLIPS, len(cands)), replace=False))]
print(f"{len(cands)} videos with a clear braking event; picked {len(pick)}:", pick)


def visual_speed(set_id, vid, f0, f1):
    frames = list(range(f0, f1))
    boxes, W, H, n_ann = boxes_by_frame(set_id, vid, set(frames))
    cap = cv2.VideoCapture(str(CLIPS / set_id / f"{vid}.mp4"))
    n_vid = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    for _ in range(f0 - 1):                       # sequential decode: exact frame indices (no keyframe seeking)
        cap.grab()
    ok, prev = cap.read()
    prev = cv2.cvtColor(cv2.resize(prev, SMALL), cv2.COLOR_BGR2GRAY)
    sx, sy = SMALL[0] / W, SMALL[1] / H
    r0, r1 = int(ROI_ROWS[0] * SMALL[1]), int(ROI_ROWS[1] * SMALL[1])
    c0, c1 = int(ROI_COLS[0] * SMALL[0]), int(ROI_COLS[1] * SMALL[0])
    speed = []
    for f in frames:
        ok, img = cap.read()
        if not ok:
            speed.append(np.nan)
            continue
        cur = cv2.cvtColor(cv2.resize(img, SMALL), cv2.COLOR_BGR2GRAY)
        flow = cv2.calcOpticalFlowFarneback(prev, cur, None, 0.5, 3, 15, 3, 5, 1.2, 0)
        mag = np.linalg.norm(flow, axis=2)
        mask = np.zeros(mag.shape, bool)
        mask[r0:r1, c0:c1] = True
        for x1, y1, x2, y2 in boxes[f]:
            mask[max(0, int(y1 * sy) - 2):int(y2 * sy) + 3, max(0, int(x1 * sx) - 2):int(x2 * sx) + 3] = False
        speed.append(float(np.median(mag[mask])) if mask.sum() > 200 else np.nan)
        prev = cur
    cap.release()
    return np.array(speed), n_vid, n_ann


def xcorr(a, b, max_lag):
    """Normalised corr(a[t], b[t + L]) for L in [-max_lag, max_lag] on the overlapping, finite samples."""
    out = []
    for L in range(-max_lag, max_lag + 1):
        x, y = (a[: len(a) - L], b[L:]) if L >= 0 else (a[-L:], b[: len(b) + L])
        m = np.isfinite(x) & np.isfinite(y)
        out.append(np.corrcoef(x[m], y[m])[0, 1] if m.sum() > 30 else np.nan)
    return np.array(out)


def accel(x):
    x = pd.Series(x).interpolate(limit_direction="both").to_numpy()
    return savgol_filter(x, SG_WIN, SG_ORD, deriv=1, delta=1.0 / FPS)


lags = np.arange(-MAX_LAG, MAX_LAG + 1)
rows, curves = [], {k: [] for k in ["OBD_speed", "GPS_speed", "accX", "accY", "accZ"]}
for set_id, vid, onset in pick:
    t0 = time.time()
    f0, f1 = onset - int(PRE_S * FPS), onset + int(POST_S * FPS)
    vis, n_vid, n_ann = visual_speed(set_id, vid, f0, f1)
    sig = vehicle_signals(set_id, vid).loc[f0:f1 - 1]
    a_vis = accel(vis)
    series = {"frame": np.arange(f0, f1), "visual_speed_px": vis, "visual_acc": a_vis}
    row = {"set": set_id, "video": vid, "obd_onset_frame": onset, "clip_start": f0, "clip_end": f1 - 1,
           "video_frames": n_vid, "annotation_frames": n_ann, "seconds": round(time.time() - t0, 1)}
    for k in curves:
        raw = sig[k].to_numpy()
        a_s = accel(raw / 3.6) if k.endswith("speed") else savgol_filter(raw, SG_WIN, SG_ORD)
        # accelerometer sign/axis unknown: correlate magnitude-free (absolute corr peak), report sign
        c = xcorr(a_vis, a_s, MAX_LAG)
        if k.startswith("acc"):
            c = c * np.sign(np.nanmean(c[np.abs(lags) <= 10])) if np.isfinite(c).any() else c
        curves[k].append(c)
        i = int(np.nanargmax(c))
        row[f"{k}_lag"] = int(lags[i])
        row[f"{k}_peak_r"] = float(c[i])
        row[f"{k}_r_at_0"] = float(c[MAX_LAG])
        series[f"{k}_acc"] = a_s
        if k.endswith("speed"):
            row[f"{k}_vs_visual_speed_r"] = float(pd.Series(raw).corr(pd.Series(vis)))
    pd.DataFrame(series).to_csv(OUT / "clips" / f"{set_id}_{vid}.csv", index=False)
    rows.append(row)
    print(row, flush=True)

per_clip = pd.DataFrame(rows)
per_clip.to_csv(OUT / "lag_per_clip.csv", index=False)
summary = {"lag_convention": "positive lag = sensor lags video (frames)", "n_clips": len(rows),
           "frame_count_mismatch_clips": int((per_clip["video_frames"] != per_clip["annotation_frames"]).sum())}
for k, cs in curves.items():
    m = np.nanmean(np.vstack(cs), axis=0)
    i = int(np.nanargmax(m))
    width = lags[m >= 0.9 * m[i]]
    summary[k] = {"pooled_peak_lag_frames": int(lags[i]), "pooled_peak_r": float(m[i]),
                  "pooled_r_at_lag0": float(m[MAX_LAG]),
                  "pooled_lags_within_90pct_of_peak": [int(width.min()), int(width.max())],
                  "per_clip_lag_median": float(per_clip[f"{k}_lag"].median()),
                  "per_clip_lag_iqr": [float(per_clip[f"{k}_lag"].quantile(.25)), float(per_clip[f"{k}_lag"].quantile(.75))],
                  "per_clip_peak_r_median": float(per_clip[f"{k}_peak_r"].median()),
                  "pooled_curve": [None if not np.isfinite(x) else round(float(x), 4) for x in m]}
json.dump(summary, open(OUT / "lag_summary.json", "w"), indent=2)
print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "pooled_curve"} if isinstance(v, dict) else v
                  for k, v in summary.items()}, indent=1))
