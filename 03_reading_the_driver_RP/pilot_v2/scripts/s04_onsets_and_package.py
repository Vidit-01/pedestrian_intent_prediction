"""Pilot v2, Steps 2-3 (Kaggle, CPU): onsets from GPS (primary) and the longitudinal accelerometer (cross-check),
raw + heuristic-flagged onsets, D6 folds, and the blinded annotation package (clips + CSV templates).

All parameters come from config.json (attached next to this script as CONFIG_JSON below; the hash is checked).
No gate is computed here.
"""
import hashlib
import json
import os
import pickle
import shutil
import subprocess
import sys
import time
import zipfile
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from scipy.signal import butter, filtfilt, lfilter, savgol_coeffs, savgol_filter

CONFIG_JSON = r"""@@CONFIG@@"""
CONFIG_SHA = "@@SHA@@"
assert hashlib.sha256(CONFIG_JSON.encode()).hexdigest() == CONFIG_SHA, "config.json hash mismatch"
CFG = json.loads(CONFIG_JSON)
SOURCE_SHIFT = {"gps": int(os.environ.get("GPS_SHIFT_FRAMES", "@@GPS_SHIFT@@"))}

INPUT = Path(os.environ.get("PILOT_INPUT", "/kaggle/input"))
OUT = Path(os.environ.get("PILOT_WORKING", "/kaggle/working"))
TMP = Path(os.environ.get("PILOT_TMP", "/tmp/pilot_v2"))
PKG = OUT / "annotation_package"
for d in (OUT, TMP, PKG, TMP / "clips_attr", TMP / "clips_timing"):
    d.mkdir(parents=True, exist_ok=True)
LOG = open(OUT / "log_step2_3.txt", "a", buffering=1)


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.write(f"[{time.strftime('%H:%M:%S')}] {s}\n")


FPS = CFG["fps"]
ON = CFG["onset"]
EXC_WIN = int(round(ON["heuristic_exclusions"]["window_s"] * FPS))
SG_WIN = int(round(ON["gps"]["savgol_window_s"] * FPS)) | 1
SG_ORD = ON["gps"]["savgol_order"]
SWEEP = [(a, T) for a in ON["a_th_sweep"] for T in ON["T_min_sweep_s"]]
DEFAULT = (ON["a_th_default"], ON["T_min_default_s"])
FLAGGED = set(CFG["data"]["flagged_videos_A4"])
SPLIT_OF = {s: k for k, v in CFG["data"]["splits_official"].items() for s in v}
log("config sha256", CONFIG_SHA, "| GPS shift (frames):", SOURCE_SHIFT["gps"])


# ------------------------------------------------------------------ PIE database (official loader)
def find_dir(name):
    for p in sorted(INPUT.rglob(name)):
        if p.is_dir() and any(c.name.startswith("set0") for c in p.iterdir()):
            return p
    raise FileNotFoundError(name)


def load_db():
    root = TMP / "PIE"
    root.mkdir(exist_ok=True)
    for name in ("annotations", "annotations_attributes", "annotations_vehicle"):
        if not (root / name).exists():
            try:
                os.symlink(find_dir(name), root / name)
            except OSError:                       # e.g. Windows without symlink privilege
                shutil.copytree(find_dir(name), root / name)
    repo = TMP / "PIE_repo"
    if not repo.exists():
        subprocess.run(["git", "clone", "--depth", "1", "https://github.com/aras62/PIE", str(repo)], check=True)
    sys.path.insert(0, str(repo / "utilities"))
    from pie_data import PIE
    return PIE(data_path=str(root), regen_database=True).generate_database()


t0 = time.time()
DB = load_db()
CLIPS_DIR = find_dir("PIE_clips")
log(f"database: {sum(len(v) for v in DB.values())} videos, "
    f"{sum(len(x['ped_annotations']) for v in DB.values() for x in v.values())} pedestrians ({time.time() - t0:.0f} s)")


# ------------------------------------------------------------------ per-video signals
def runs(a, a_th, n_min):
    below = np.nan_to_num(a, nan=0.0) < -a_th
    d = np.diff(np.concatenate([[0], below.astype(np.int8), [0]]))
    s, e = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    return s[(e - s) >= n_min]


def causal_savgol_deriv(v):
    c = savgol_coeffs(SG_WIN, SG_ORD, deriv=1, delta=1.0 / FPS, pos=SG_WIN - 1, use="dot")
    out = np.full(len(v), np.nan)
    if len(v) >= SG_WIN:
        out[SG_WIN - 1:] = sliding_window_view(v, SG_WIN) @ c
    return out


def shift(x, k):
    """x'(t) = x(t + k), edge-padded (positive k = source lags video)."""
    if k == 0:
        return x
    idx = np.clip(np.arange(len(x)) + k, 0, len(x) - 1)
    return x[idx]


BW_B, BW_A = butter(ON["accelerometer"]["order"], ON["accelerometer"]["cutoff_hz"], fs=FPS)
V = {}
for sid in sorted(DB):
    for vid in sorted(DB[sid]):
        vd = DB[sid][vid]
        n = max(int(vd["num_frames"]), max(vd["vehicle_annotations"]) + 1)
        sig = {}
        for k in ("GPS_speed", "OBD_speed", "accX", "accY", "accZ"):
            x = np.full(n, np.nan)
            for f, d in vd["vehicle_annotations"].items():
                x[int(f)] = float(d[k])
            ok = np.isfinite(x)
            sig[k] = np.interp(np.arange(n), np.flatnonzero(ok), x[ok])
        gps = shift(sig["GPS_speed"] / 3.6, SOURCE_SHIFT["gps"])
        obd = sig["OBD_speed"] / 3.6
        red, lead = np.zeros(n, bool), np.zeros(n, bool)
        W, H = float(vd["width"]), float(vd["height"])
        for o in vd["traffic_annotations"].values():
            if o["obj_class"] == "traffic_light" and o["obj_type"] == 0:
                for f, s in zip(o["frames"], o["state"]):
                    if s in (1, 2) and f < n:
                        red[f] = True
            elif o["obj_class"] == "vehicle" and o["obj_type"] in (0, 1, 2):
                for f, b in zip(o["frames"], o["bbox"]):
                    if 0.35 <= 0.5 * (b[0] + b[2]) / W <= 0.65 and (b[3] - b[1]) / H >= 0.10 and f < n:
                        lead[f] = True
        k = np.ones(EXC_WIN + 1)
        V[sid, vid] = {
            "n": n, "W": W, "H": H,
            "gps_v": savgol_filter(gps, SG_WIN, SG_ORD, mode="interp"),
            "gps_a": savgol_filter(gps, SG_WIN, SG_ORD, deriv=1, delta=1.0 / FPS, mode="interp"),
            "gps_a_online": causal_savgol_deriv(gps), "gps_raw": gps,
            "obd_a": savgol_filter(obd, SG_WIN, SG_ORD, deriv=1, delta=1.0 / FPS, mode="interp"),
            "obd_v": savgol_filter(obd, SG_WIN, SG_ORD, mode="interp"),
            "acc_raw": {ax: sig[ax] for ax in ("accX", "accY", "accZ")},
            "flag_signal": np.convolve(red.astype(float), k)[:n] > 0,
            "flag_lead": np.convolve(lead.astype(float), k)[:n] > 0,
        }

# ---- accelerometer axis / scale calibration (A2; vehicle annotations only)
calib = {}
for ax in ("accX", "accY", "accZ"):
    xs, ys = [], []
    for v in V.values():
        m = v["gps_v"] >= ON["stationary_speed_ms"]
        x = filtfilt(BW_B, BW_A, v["acc_raw"][ax])[m]
        y = v["gps_a"][m]
        if len(x) > 30:
            xs.append(x - x.mean()); ys.append(y - y.mean())
    x, y = np.concatenate(xs), np.concatenate(ys)
    slope = float((x * y).sum() / (x * x).sum())
    r2 = float(1 - ((y - slope * x) ** 2).sum() / (y ** 2).sum())
    calib[ax] = {"slope": slope, "r2": r2}
AX = max(calib, key=lambda a: calib[a]["r2"])
SLOPE = calib[AX]["slope"]
log("accelerometer calibration:", calib, "-> longitudinal axis", AX)
for v in V.values():
    m = v["gps_v"] >= ON["stationary_speed_ms"]
    raw = v["acc_raw"][AX]
    off_lp, on_lp = filtfilt(BW_B, BW_A, raw), lfilter(BW_B, BW_A, raw)
    b = (v["gps_a"][m].mean() - SLOPE * off_lp[m].mean()) if m.sum() > 30 else -SLOPE * np.median(off_lp)
    v["acc_a"] = SLOPE * off_lp + b
    v["acc_a_online"] = SLOPE * on_lp + b       # per-video offset is a whole-video constant (documented)
    del v["acc_raw"]


# ------------------------------------------------------------------ onsets
def detect(starts, lo, hi, vmov, excl):
    s = starts[(starts >= lo) & (starts <= hi)]
    s = s[vmov[s] >= ON["min_speed_at_onset_ms"]]
    return s, excl[s]


rows, raw_onsets = [], []
for sid in sorted(DB):
    for vid in sorted(DB[sid]):
        v = V[sid, vid]
        excl = v["flag_signal"] | v["flag_lead"]
        R = {}
        for src, a, a_on in (("gps", v["gps_a"], v["gps_a_online"]), ("acc", v["acc_a"], v["acc_a_online"]),
                             ("obd", v["obd_a"], None)):
            for cell in SWEEP:
                R[src, cell] = runs(a, cell[0], max(1, int(round(cell[1] * FPS))))
            if a_on is not None:
                nd = max(1, int(round(DEFAULT[1] * FPS)))
                R[src, "online"] = runs(a_on, DEFAULT[0], nd) + nd - 1     # firing frame
        for pid, p in sorted(DB[sid][vid]["ped_annotations"].items()):
            fr = p["frames"]
            cp = p["attributes"]["crossing_point"]
            if cp not in fr:
                continue
            lo, hi = fr[0], cp
            row = {"ped_id": pid, "set_id": sid, "vid_id": vid, "video": f"{sid}/{vid}", "split": SPLIT_OF[sid],
                   "label": int(p["attributes"]["crossing"] > 0), "t_appear": lo, "t_event": cp, "t_track_end": fr[-1],
                   "flagged_video_A4": f"{sid}/{vid}" in FLAGGED, "v_appear_gps": float(v["gps_v"][lo]),
                   "v_appear_obd": float(v["obd_v"][lo])}
            stationary = row["v_appear_gps"] < ON["stationary_speed_ms"]
            for src in ("gps", "acc", "obd"):
                for cell in SWEEP:
                    s, ex = detect(R[src, cell], lo, hi, v["gps_v"], excl)
                    tag = f"a{cell[0]}_T{cell[1]}"
                    row[f"{src}_raw__{tag}"] = float(s[0]) if len(s) and not stationary else np.nan
                    row[f"{src}_rules__{tag}"] = float(s[~ex][0]) if (~ex).any() and not stationary else np.nan
                    if src == "gps" and cell == DEFAULT and not stationary:
                        for f in s:
                            raw_onsets.append({"onset_id": f"{pid}__{int(f):05d}", "ped_id": pid, "set_id": sid,
                                               "vid_id": vid, "split": row["split"], "label": row["label"],
                                               "frame": int(f), "flag_signal": bool(v["flag_signal"][f]),
                                               "flag_lead": bool(v["flag_lead"][f]),
                                               "heuristic_excluded": bool(excl[f]),
                                               "flagged_video_A4": row["flagged_video_A4"]})
                if (src, "online") in R:
                    f = R[src, "online"]
                    f = f[(f >= lo) & (f <= hi)]
                    f = f[v["gps_v"][f] >= ON["min_speed_at_onset_ms"]]
                    row[f"{src}_online_raw"] = float(f[0]) if len(f) and not stationary else np.nan
                    fe = f[~excl[f]]
                    row[f"{src}_online_rules"] = float(fe[0]) if len(fe) and not stationary else np.nan
            for basis in ("raw", "rules"):
                cells = [row[f"gps_{basis}__a{a}_T{T}"] for a, T in SWEEP]
                d = row[f"gps_{basis}__a{DEFAULT[0]}_T{DEFAULT[1]}"]
                row[f"t_r_default_{basis}"] = d
                row[f"t_r_lo_{basis}"] = np.nanmin(cells) if np.isfinite(d) else np.nan
                row[f"t_r_hi_{basis}"] = np.nanmax(cells) if np.isfinite(d) else np.nan
                row[f"stratum_{basis}"] = ("stationary" if stationary else
                                           "reacting" if np.isfinite(d) else "non-reacting")
                row[f"online_delay_{basis}"] = row[f"gps_online_{basis}"] - d
            rows.append(row)

ON_DF = pd.DataFrame(rows)
RAW = pd.DataFrame(raw_onsets)

# D6 folds: track level, stratified by label x set
rng = np.random.default_rng(CFG["D6_cross_validation"]["seed"])
ON_DF["fold"] = -1
for _, g in ON_DF.groupby(["label", "set_id"]):
    idx = rng.permutation(g.index.to_numpy())
    ON_DF.loc[idx, "fold"] = np.arange(len(idx)) % CFG["D6_cross_validation"]["folds"]
RAW = RAW.merge(ON_DF[["ped_id", "fold"]], on="ped_id")
ON_DF.to_parquet(OUT / "onsets_v2.parquet", index=False)
RAW.to_parquet(OUT / "raw_onsets_v2.parquet", index=False)
log(f"onsets_v2.parquet: {ON_DF.shape} | raw GPS onsets (default cell): {len(RAW)}")


# ------------------------------------------------------------------ step 2.3 report
def q(x):
    x = pd.Series(x).dropna()
    return {"n": int(len(x)), "median": float(x.median()) if len(x) else None,
            "iqr": [float(x.quantile(.25)), float(x.quantile(.75))] if len(x) else None}


rep = {"accelerometer_calibration": calib, "longitudinal_axis": AX, "gps_shift_frames": SOURCE_SHIFT["gps"]}
for scope, df in (("primary_excl_A4", ON_DF[~ON_DF["flagged_video_A4"]]), ("all_videos", ON_DF)):
    cr = df[df["label"] == 1]
    mov = cr[cr["v_appear_gps"] >= ON["stationary_speed_ms"]]
    both = mov[mov["gps_raw__a0.7_T0.3"].notna() & mov["acc_raw__a0.7_T0.3"].notna()]
    diff = both["acc_raw__a0.7_T0.3"] - both["gps_raw__a0.7_T0.3"]
    rep[scope] = {
        "crossing_tracks": int(len(cr)),
        "stationary_share_of_crossers": float((cr["v_appear_gps"] < ON["stationary_speed_ms"]).mean()),
        "moving_ego_crossers": int(len(mov)),
        "share_moving_crossers_with_raw_gps_onset": float(mov["t_r_default_raw"].notna().mean()),
        "share_moving_crossers_after_rules": float(mov["t_r_default_rules"].notna().mean()),
        "share_moving_crossers_with_raw_acc_onset": float(mov["acc_raw__a0.7_T0.3"].notna().mean()),
        "share_moving_crossers_with_raw_obd_onset_legacy": float(mov["obd_raw__a0.7_T0.3"].notna().mean()),
        "by_split_raw": mov.groupby("split")["t_r_default_raw"].apply(lambda s: float(s.notna().mean())).to_dict(),
        "by_split_rules": mov.groupby("split")["t_r_default_rules"].apply(lambda s: float(s.notna().mean())).to_dict(),
        "causal_delay_frames_raw": q(df["online_delay_raw"]),
        "causal_delay_frames_rules": q(df["online_delay_rules"]),
        "acc_vs_gps_onset_agreement": {"n_tracks_both": int(len(both)), "median_abs_diff_frames": float(diff.abs().median()) if len(diff) else None,
                                       "share_within_3_frames": float((diff.abs() <= 3).mean()) if len(diff) else None,
                                       "median_signed_acc_minus_gps": float(diff.median()) if len(diff) else None},
    }
json.dump(rep, open(OUT / "step2_report.json", "w"), indent=2)
log(json.dumps(rep, indent=1))

# ------------------------------------------------------------------ step 3: samples
AN = CFG["annotation"]
r_a = np.random.default_rng(AN["sample_a_seed"])
exc = RAW[RAW["heuristic_excluded"]]
A = exc.iloc[np.sort(r_a.choice(len(exc), size=min(AN["sample_a_heuristic_excluded"], len(exc)), replace=False))]
B = RAW[RAW["split"] == "test"]
tr = RAW[RAW["split"] == "train"]
r_c = np.random.default_rng(AN["sample_c_seed"])
sizes = tr.groupby(["set_id", "label"]).size()
alloc = np.floor(sizes / sizes.sum() * AN["sample_c_train_stratified"]).astype(int)
alloc[(sizes / sizes.sum() * AN["sample_c_train_stratified"] - alloc).sort_values(ascending=False).index[
    : AN["sample_c_train_stratified"] - alloc.sum()]] += 1
C = pd.concat([g.iloc[np.sort(r_c.choice(len(g), size=min(len(g), alloc[k]), replace=False))]
               for k, g in tr.groupby(["set_id", "label"])])
key = RAW.copy()
key["in_a_excluded_sample"] = key["onset_id"].isin(A["onset_id"])
key["in_b_test_all"] = key["onset_id"].isin(B["onset_id"])
key["in_c_train_sample"] = key["onset_id"].isin(C["onset_id"])
key["in_d_optional_rest"] = ~(key["in_a_excluded_sample"] | key["in_b_test_all"] | key["in_c_train_sample"])
key["clip_file"] = "attr/" + key["onset_id"] + ".mp4"
key.to_csv(PKG / "attribution_key_DO_NOT_SHOW_ANNOTATORS.csv", index=False)
log(f"samples: a={len(A)} b={len(B)} c={len(C)} optional d={int(key['in_d_optional_rest'].sum())}")

r_t = np.random.default_rng(AN["timing_subset"]["seed"])
mov_all = ON_DF[(ON_DF["v_appear_gps"] >= ON["stationary_speed_ms"]) & ~ON_DF["flagged_video_A4"]]


def strat(df, n, rng):
    sizes = df.groupby("set_id").size()
    al = np.floor(sizes / sizes.sum() * n).astype(int)
    al[(sizes / sizes.sum() * n - al).sort_values(ascending=False).index[: n - al.sum()]] += 1
    return pd.concat([g.iloc[np.sort(rng.choice(len(g), size=min(len(g), al[k]), replace=False))]
                      for k, g in df.groupby("set_id")])


T_on = strat(mov_all[mov_all["t_r_default_raw"].notna()], 80, r_t)
T_off = strat(mov_all[mov_all["t_r_default_raw"].isna()], 20, r_t)
TIM = pd.concat([T_on, T_off]).sample(frac=1.0, random_state=AN["timing_subset"]["seed"])
TIM = TIM.assign(clip_start=(TIM["t_appear"] - FPS).clip(lower=0), clip_end=TIM["t_event"] + FPS,
                 clip_file="timing/" + TIM["ped_id"] + ".mp4")
TIM[["ped_id", "set_id", "vid_id", "split", "label", "t_appear", "t_event", "clip_start", "clip_end", "clip_file",
     "t_r_default_raw", "acc_raw__a0.7_T0.3"]].to_csv(PKG / "timing_key_DO_NOT_SHOW_ANNOTATORS.csv", index=False)

# blinded templates (two annotators; shuffled; no flags, no class, no detector frame shown)
order = key.sample(frac=1.0, random_state=101)
cols = ["onset_id", "clip_file", "label", "nonped_reason", "notes"]
for ann in ("A", "B"):
    order[~order["in_d_optional_rest"]].assign(label="", nonped_reason="", notes="")[cols].to_csv(
        PKG / f"attribution_annotator_{ann}.csv", index=False)
    order[order["in_d_optional_rest"]].assign(label="", nonped_reason="", notes="")[cols].to_csv(
        PKG / f"attribution_optional_d_annotator_{ann}.csv", index=False)
    TIM.assign(onset_frame="", notes="")[["ped_id", "clip_file", "clip_start", "clip_end", "onset_frame", "notes"]] \
        .to_csv(PKG / f"timing_annotator_{ann}.csv", index=False)


# ------------------------------------------------------------------ step 3: clips (one sequential decode per video)
def render_video(job):
    (sid, vid), attr_jobs, tim_jobs = job
    vd = DB[sid][vid]
    peds = vd["ped_annotations"]
    W, H = vd["width"], vd["height"]
    out_wh = (960, 540)
    sx, sy = out_wh[0] / W, out_wh[1] / H
    spans = [(int(r["frame"] - 2 * FPS), int(r["frame"] + FPS), r["ped_id"],
              TMP / "clips_attr" / f"{r['onset_id']}.mp4") for r in attr_jobs]
    spans += [(int(r["clip_start"]), int(r["clip_end"]), r["ped_id"], TMP / "clips_timing" / f"{r['ped_id']}.mp4")
              for r in tim_jobs]
    if not spans:
        return sid, vid, 0
    box_of = {pid: dict(zip(p["frames"], p["bbox"])) for pid, p in peds.items()}
    start_at = defaultdict(list)
    for s in spans:
        start_at[max(0, s[0])].append(s)
    last = max(s[1] for s in spans)
    cap = cv2.VideoCapture(str(CLIPS_DIR / sid / f"{vid}.mp4"))
    active, f = [], 0
    while f <= last:
        ok, img = cap.read()
        if not ok:
            break
        for s in start_at.get(f, []):
            active.append([s, cv2.VideoWriter(str(s[3]), cv2.VideoWriter_fourcc(*"mp4v"), FPS, out_wh)])
        if active:
            small = cv2.resize(img, out_wh)
            for s, wr in active:
                fr = small.copy()
                b = box_of[s[2]].get(f)
                if b is not None:
                    cv2.rectangle(fr, (int(b[0] * sx), int(b[1] * sy)), (int(b[2] * sx), int(b[3] * sy)), (0, 255, 0), 2)
                cv2.putText(fr, f"frame {f:05d}", (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4)
                cv2.putText(fr, f"frame {f:05d}", (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
                wr.write(fr)
            for item in [a for a in active if a[0][1] <= f]:
                item[1].release()
                active.remove(item)
        f += 1
    for _, wr in active:
        wr.release()
    cap.release()
    return sid, vid, len(spans)


jobs = []
if os.environ.get("PILOT_SKIP_CLIPS") == "1":
    log("PILOT_SKIP_CLIPS=1: clip rendering skipped (local test)")
    sys.exit(0)
for (sid, vid) in sorted(V):
    aj = key[(key["set_id"] == sid) & (key["vid_id"] == vid)][["onset_id", "ped_id", "frame"]].to_dict("records")
    tj = TIM[(TIM["set_id"] == sid) & (TIM["vid_id"] == vid)][["ped_id", "clip_start", "clip_end"]].to_dict("records")
    if aj or tj:
        jobs.append(((sid, vid), aj, tj))
t0 = time.time()
with Pool(min(4, os.cpu_count() or 1)) as pool:
    for res in pool.imap_unordered(render_video, jobs):
        log("clips", res, f"{time.time() - t0:.0f} s")

for sub, zname in (("clips_attr", "clips_attribution.zip"), ("clips_timing", "clips_timing.zip")):
    with zipfile.ZipFile(PKG / zname, "w", zipfile.ZIP_STORED) as zf:
        for p in sorted((TMP / sub).glob("*.mp4")):
            zf.write(p, f"{'attr' if sub == 'clips_attr' else 'timing'}/{p.name}")
    log(zname, f"{(PKG / zname).stat().st_size / 1e9:.2f} GB")
log("done")
