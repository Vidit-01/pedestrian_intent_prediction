"""Pilot v2, amendment A1 (Kaggle, CPU): road-plane homography visual speed vs GPS/OBD speed on 30 braking clips.

Everything here is fixed by config.json -> step0.A1 (written before this script was run):
  instrument  Shi-Tomasi corners in the road ROI (rows 50-85 %, cols 10-90 %) minus all annotated pedestrian and
              vehicle boxes (+4 px), pyramidal LK to the next frame, RANSAC homography (3 px) at 640x360;
              visual speed = median |H p - p| over a fixed 20x10 grid of ROI points (px/frame).
  lag         speed-level cross-correlation, lags -30..+30; positive lag = sensor lags video.
  pass bar    r(visual, GPS) at lag 0 >= 0.8 in >= 80 % of clips AND width of the 95 % clip-bootstrap interval
              of the pooled peak lag <= 7 frames.
"""
import json
import os
import time
import xml.etree.ElementTree as ET
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

FPS = 30
CLIP_SEED, N_CLIPS = 4242, 30
HALF_S = 10
MIN_DROP_MS, MIN_START_MS = 3.0, 5.0
MAX_LAG = 30
SMALL = (640, 360)
ROI_ROWS, ROI_COLS = (0.50, 0.85), (0.10, 0.90)
BOX_PAD = 4
R0_MIN, SHARE_MIN, WIDTH_MAX = 0.8, 0.8, 7
N_BOOT, BOOT_SEED = 2000, 20261101

INPUT = Path(os.environ.get("PILOT_INPUT", "/kaggle/input"))
OUT = Path(os.environ.get("PILOT_WORKING", "/kaggle/working"))
(OUT / "clips").mkdir(parents=True, exist_ok=True)


def find_dir(name):
    for p in sorted(INPUT.rglob(name)):
        if p.is_dir() and any(c.name.startswith("set0") for c in p.iterdir()):
            return p
    raise FileNotFoundError(name)


ANN, VEH, CLIPS = find_dir("annotations"), find_dir("annotations_vehicle"), find_dir("PIE_clips")


def vehicle(set_id, vid):
    fr = ET.parse(VEH / set_id / f"{vid}_obd.xml").getroot().findall("./frame")
    return pd.DataFrame({k: [float(x.get(k)) for x in fr] for k in ("OBD_speed", "GPS_speed")},
                        index=[int(x.get("id")) for x in fr]).sort_index() / 3.6


def boxes(set_id, vid, frames):
    root = ET.parse(ANN / set_id / f"{vid}_annt.xml").getroot()
    W = int(root.find("./meta/task/original_size/width").text)
    H = int(root.find("./meta/task/original_size/height").text)
    out = {f: [] for f in frames}
    for t in root.findall("./track"):
        if t.get("label") in ("pedestrian", "vehicle"):
            for b in t.findall("./box"):
                f = int(b.get("frame"))
                if f in out and int(b.get("outside")) == 0:
                    out[f].append([float(b.get(k)) for k in ("xtl", "ytl", "xbr", "ybr")])
    return out, W, H


def visual_speed(job):
    set_id, vid, onset = job
    f0, f1 = onset - HALF_S * FPS, onset + HALF_S * FPS
    frames = range(f0, f1)
    bx, W, H = boxes(set_id, vid, set(frames))
    sx, sy = SMALL[0] / W, SMALL[1] / H
    r0, r1 = int(ROI_ROWS[0] * SMALL[1]), int(ROI_ROWS[1] * SMALL[1])
    c0, c1 = int(ROI_COLS[0] * SMALL[0]), int(ROI_COLS[1] * SMALL[0])
    gx, gy = np.meshgrid(np.linspace(c0, c1, 20), np.linspace(r0, r1, 10))
    grid = np.stack([gx.ravel(), gy.ravel()], 1).astype(np.float32).reshape(-1, 1, 2)
    cap = cv2.VideoCapture(str(CLIPS / set_id / f"{vid}.mp4"))
    for _ in range(f0 - 1):                     # sequential decode: exact frame indices
        cap.grab()
    _, prev = cap.read()
    prev = cv2.cvtColor(cv2.resize(prev, SMALL), cv2.COLOR_BGR2GRAY)
    speed, n_inl = [], []
    t0 = time.time()
    for f in frames:
        ok, img = cap.read()
        if not ok:
            speed.append(np.nan); n_inl.append(0)
            continue
        cur = cv2.cvtColor(cv2.resize(img, SMALL), cv2.COLOR_BGR2GRAY)
        mask = np.zeros(cur.shape, np.uint8)
        mask[r0:r1, c0:c1] = 255
        for x1, y1, x2, y2 in bx[f - 1] if (f - 1) in bx else bx[f]:
            mask[max(0, int(y1 * sy) - BOX_PAD):int(y2 * sy) + BOX_PAD,
                 max(0, int(x1 * sx) - BOX_PAD):int(x2 * sx) + BOX_PAD] = 0
        p0 = cv2.goodFeaturesToTrack(prev, maxCorners=400, qualityLevel=0.01, minDistance=7, mask=mask)
        v, k = np.nan, 0
        if p0 is not None and len(p0) >= 12:
            p1, st, _ = cv2.calcOpticalFlowPyrLK(prev, cur, p0, None, winSize=(21, 21), maxLevel=3)
            good = st.ravel() == 1
            if good.sum() >= 12:
                Hm, inl = cv2.findHomography(p0[good], p1[good], cv2.RANSAC, 3.0)
                if Hm is not None:
                    moved = cv2.perspectiveTransform(grid, Hm)
                    v = float(np.median(np.linalg.norm((moved - grid).reshape(-1, 2), axis=1)))
                    k = int(inl.sum())
        speed.append(v); n_inl.append(k)
        prev = cur
    cap.release()
    sig = vehicle(set_id, vid).reindex(range(f0, f1))
    d = pd.DataFrame({"frame": np.arange(f0, f1), "visual_speed_px": speed, "ransac_inliers": n_inl,
                      "gps_ms": sig["GPS_speed"].to_numpy(), "obd_ms": sig["OBD_speed"].to_numpy()})
    d.to_csv(OUT / "clips" / f"{set_id}_{vid}.csv", index=False)
    return set_id, vid, onset, round(time.time() - t0, 1)


def xcorr(a, b):
    out = []
    for L in range(-MAX_LAG, MAX_LAG + 1):
        x, y = (a[: len(a) - L], b[L:]) if L >= 0 else (a[-L:], b[: len(b) + L])
        m = np.isfinite(x) & np.isfinite(y)
        out.append(np.corrcoef(x[m], y[m])[0, 1] if m.sum() > 60 else np.nan)
    return np.array(out)


if __name__ == "__main__":
    cands = []
    for set_dir in sorted(VEH.iterdir()):
        for xml in sorted(set_dir.glob("*_obd.xml")):
            vid = xml.name.replace("_obd.xml", "")
            v = savgol_filter(vehicle(set_dir.name, vid)["OBD_speed"].to_numpy(), 31, 2)
            drop = v[:-3 * FPS] - v[3 * FPS:]
            ok = np.flatnonzero((drop >= MIN_DROP_MS) & (v[:-3 * FPS] >= MIN_START_MS))
            ok = ok[(ok > HALF_S * FPS + 5) & (ok < len(v) - HALF_S * FPS - 5)]
            if len(ok):
                cands.append((set_dir.name, vid, int(ok[0])))
    rng = np.random.default_rng(CLIP_SEED)
    jobs = [cands[i] for i in sorted(rng.choice(len(cands), size=min(N_CLIPS, len(cands)), replace=False))]
    print(f"{len(cands)} candidate videos; {len(jobs)} clips:", jobs, flush=True)
    with Pool(min(4, os.cpu_count() or 1)) as pool:
        for res in pool.imap_unordered(visual_speed, jobs):
            print("done", res, flush=True)

    lags = np.arange(-MAX_LAG, MAX_LAG + 1)
    rows, curves = [], {"gps": [], "obd": []}
    for set_id, vid, onset in jobs:
        d = pd.read_csv(OUT / "clips" / f"{set_id}_{vid}.csv")
        vis = d["visual_speed_px"].interpolate(limit=5, limit_area="inside").to_numpy()
        row = {"set": set_id, "video": vid, "obd_onset_frame": onset,
               "visual_nan_share": float(np.isnan(d["visual_speed_px"]).mean()),
               "median_ransac_inliers": float(d["ransac_inliers"].median())}
        for k in curves:
            c = xcorr(vis, d[f"{k}_ms"].to_numpy())
            curves[k].append(c)
            row[f"{k}_r_lag0"] = float(c[MAX_LAG])
            row[f"{k}_peak_lag"] = int(lags[np.nanargmax(c)]) if np.isfinite(c).any() else None
            row[f"{k}_peak_r"] = float(np.nanmax(c)) if np.isfinite(c).any() else np.nan
        rows.append(row)
    per = pd.DataFrame(rows)
    per.to_csv(OUT / "A1_per_clip.csv", index=False)

    brng = np.random.default_rng(BOOT_SEED)
    summary = {"lag_convention": "positive = sensor lags video (frames)", "n_clips": len(per)}
    for k, cs in curves.items():
        C = np.vstack(cs)
        pooled = np.nanmean(C, axis=0)
        peak = int(lags[np.nanargmax(pooled)])
        boot = []
        for _ in range(N_BOOT):
            m = np.nanmean(C[brng.integers(0, len(C), len(C))], axis=0)
            boot.append(lags[np.nanargmax(m)] if np.isfinite(m).any() else np.nan)
        lo, hi = np.nanpercentile(boot, [2.5, 97.5])
        w90 = lags[pooled >= 0.9 * np.nanmax(pooled)]
        summary[k] = {"pooled_peak_lag_frames": peak, "pooled_peak_r": float(np.nanmax(pooled)),
                      "pooled_r_lag0": float(pooled[MAX_LAG]),
                      "peak_lag_boot95": [float(lo), float(hi)], "peak_width_boot95_frames": float(hi - lo),
                      "width_90pct_of_peak_frames_reported_only": [int(w90.min()), int(w90.max())],
                      "share_clips_r_lag0_ge_0.8": float((per[f"{k}_r_lag0"] >= R0_MIN).mean()),
                      "per_clip_peak_lag_median": float(per[f"{k}_peak_lag"].median()),
                      "pooled_curve": [round(float(x), 4) for x in pooled]}
    g = summary["gps"]
    passed = g["share_clips_r_lag0_ge_0.8"] >= SHARE_MIN and g["peak_width_boot95_frames"] <= WIDTH_MAX
    summary["A1_pass"] = bool(passed)
    summary["A1_pass_components"] = {"share_r0_ge_0.8": g["share_clips_r_lag0_ge_0.8"], "share_min": SHARE_MIN,
                                     "peak_width_boot95": g["peak_width_boot95_frames"], "width_max": WIDTH_MAX}
    if passed:
        lag = g["pooled_peak_lag_frames"]
        summary["rule_0_3_outcome"] = ("GPS (>= 10 Hz and |lag| <= 3)" if abs(lag) <= 3
                                       else "visual ego-motion (GPS |lag| > 3)")
        summary["measured_gps_lag_frames"] = lag
    else:
        summary["rule_0_3_outcome"] = "A1 failed -> A3: GPS provisional, decided by step-3 timing validation"
    json.dump(summary, open(OUT / "A1_summary.json", "w"), indent=2)
    print(json.dumps({k: ({kk: vv for kk, vv in v.items() if kk != "pooled_curve"} if isinstance(v, dict) else v)
                      for k, v in summary.items()}, indent=1))
