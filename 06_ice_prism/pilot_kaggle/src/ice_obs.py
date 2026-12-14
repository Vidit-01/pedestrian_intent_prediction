"""Gate 1 (pilot.md): observational feasibility on PIE / JAAD, using structured features only (no video).

Event states here are RULE-BASED PROXIES derived from the datasets' existing per-frame annotations (action, look, cross),
not independently annotated events; inter-annotator agreement cannot be measured from these data.
"""
import glob
import json
import os
import xml.etree.ElementTree as ET
from multiprocessing import Pool

import numpy as np

PIE_SPLITS = {"train": ("set01", "set02", "set04"), "val": ("set05", "set06"), "test": ("set03",)}
L, H_FRAMES, STRIDE, STEP = 16, 45, 6, 5
K = H_FRAMES // STEP
N_EV = 5
EVENT_NAMES = ("waiting", "assessing", "preparing", "initiating", "crossing")
INIT_FRAMES = 15


# ------------------------------------------------------------------------------------------ parsing
def _tracks(path):
    """Pedestrian tracks with behaviour labels: {pid: list of (frame, x1,y1,x2,y2, occ, walk, look, cross)}."""
    root = ET.parse(path).getroot()
    out = {}
    for t in root.findall("track"):
        if t.get("label") != "pedestrian":
            continue
        for b in t.findall("box"):
            if b.get("outside") == "1":
                continue
            a = {x.get("name"): x.text for x in b.findall("attribute")}
            pid = a["id"]
            cross = {"not-crossing": 0, "crossing": 1, "crossing-irrelevant": -1}.get(a.get("cross"), -1)
            out.setdefault(pid, []).append((int(b.get("frame")), float(b.get("xtl")), float(b.get("ytl")), float(b.get("xbr")), float(b.get("ybr")), {"none": 0, "part": 1, "full": 2}.get(a.get("occlusion"), 0), int(a.get("action") == "walking"), int(a.get("look") == "looking"), cross))
    return {p: np.array(sorted(v), np.float32) for p, v in out.items()}


def _attrs(path, keys):
    if not os.path.exists(path):
        return {}
    res = {}
    for p in ET.parse(path).getroot():
        d = p.attrib
        res[d["id"]] = {k: d.get(k, "") for k in keys}
    return res


def _pie_video(a):
    root, s, v = a
    tr = _tracks(os.path.join(root, "annotations", s, v + "_annt.xml"))
    at = _attrs(os.path.join(root, "annotations_attributes", s, v + "_attributes.xml"), ("crossing", "intention_prob", "signalized", "intersection", "num_lanes"))
    veh = ET.parse(os.path.join(root, "annotations_vehicle", s, v + "_obd.xml")).getroot()
    g = np.zeros(max(int(f.get("id")) for f in veh) + 2)
    for f in veh:
        g[int(f.get("id"))] = float(f.get("GPS_speed")) / 3.6
    vs = np.convolve(np.pad(g, (7, 7), mode="edge"), np.ones(15) / 15, mode="valid")
    ego = np.stack([vs / 10.0, np.gradient(vs) * 30.0 / 2.0], 1).astype(np.float32)
    return dict(video=f"{s}/{v}", tracks=tr, attrs=at, ego=ego, split=[k for k, x in PIE_SPLITS.items() if s in x][0])


def load_pie(root, workers=4):
    vids = []
    for p in sorted(glob.glob(os.path.join(root, "annotations", "set*", "video_*_annt.xml"))):
        vids.append((root, os.path.basename(os.path.dirname(p)), os.path.basename(p).replace("_annt.xml", "")))
    with Pool(workers) as pool:
        return pool.map(_pie_video, vids)


def _jaad_video(a):
    root, v, split, labels = a
    tr = _tracks(os.path.join(root, "annotations", v + ".xml"))
    at = _attrs(os.path.join(root, "annotations_attributes", v + "_attributes.xml"), ("crossing", "signalized", "intersection", "num_lanes", "designated"))
    veh = ET.parse(os.path.join(root, "annotations_vehicle", v + "_vehicle.xml")).getroot()
    n = max(int(f.get("id")) for f in veh) + 2
    ego = np.zeros((n, len(labels)), np.float32)
    for f in veh:
        ego[int(f.get("id")), labels.index(f.get("action"))] = 1.0
    ego[n - 1] = ego[n - 2]
    return dict(video=v, tracks={p: t for p, t in tr.items() if p.endswith("b")}, attrs=at, ego=ego, split=split)


def load_jaad(root, workers=4):
    split = {}
    for k in ("train", "val", "test"):
        for v in open(os.path.join(root, "split_ids", "default", k + ".txt")).read().split():
            split[v] = k
    labels = set()
    for p in glob.glob(os.path.join(root, "annotations_vehicle", "*.xml")):
        labels |= {f.get("action") for f in ET.parse(p).getroot()}
    labels = sorted(labels)
    with Pool(workers) as pool:
        return pool.map(_jaad_video, [(root, v, s, labels) for v, s in split.items()]), labels


# ------------------------------------------------------------------------------------------ events and windows
def proxy_events(t):
    """5-class proxy from (walk, look, cross). -1 = unknown (fully occluded or crossing-irrelevant)."""
    walk, look, cross, occ = t[:, 6], t[:, 7], t[:, 8], t[:, 5]
    ev = np.where(cross == 1, 4, np.where(walk == 1, 2, np.where(look == 1, 1, 0))).astype(np.int64)
    onset = np.where((cross[1:] == 1) & (cross[:-1] != 1))[0] + 1
    for o in onset:
        ev[o : o + INIT_FRAMES] = np.where(cross[o : o + INIT_FRAMES] == 1, 3, ev[o : o + INIT_FRAMES])
    ev[(cross == -1) | (occ == 2)] = -1
    return ev


def _static(at, ds):
    sig = {"n/a": 0.0, "NS": 0.0, "S": 0.5, "CS": 1.0, "PS": 1.0, "TS": 1.0}.get(at.get("signalized", ""), 0.0)
    inter = 0.0 if at.get("intersection", "") in ("midblock", "no", "") else 1.0
    try:
        lanes = float(at.get("num_lanes", 0)) / 6.0
    except ValueError:
        lanes = 0.0
    return np.array([sig, inter, lanes], np.float32)


def build_windows(videos, ds):
    """Observation windows ending at t (no crossing observed in the window or crossing-irrelevant frames); target: crossing onset within 1.5 s."""
    rows, X_ped, X_int, X_stat, Ev, Fut_ev, Fut_box, Ego_f, Y = [], [], [], [], [], [], [], [], []
    audit = dict(tracks=0, peds_with_attrs=0, frames=0, ev_counts=np.zeros(N_EV + 1, np.int64))
    for vid in videos:
        ego = vid["ego"]
        for pid, t in vid["tracks"].items():
            at = vid["attrs"].get(pid)
            audit["tracks"] += 1
            if at is None or int(at.get("crossing", -1)) < 0:
                continue
            audit["peds_with_attrs"] += 1
            f = t[:, 0].astype(np.int64)
            if len(f) < L + H_FRAMES or (np.diff(f) != 1).any():
                continue
            ev = proxy_events(t)
            audit["frames"] += len(f)
            audit["ev_counts"] += np.bincount(ev + 1, minlength=N_EV + 1)
            cx, cy, w, h = (t[:, 1] + t[:, 3]) / 2 / 1920, (t[:, 2] + t[:, 4]) / 2 / 1080, (t[:, 3] - t[:, 1]) / 1920, (t[:, 4] - t[:, 2]) / 1080
            cross = t[:, 8]
            walk, look = t[:, 6], t[:, 7]
            dh = np.gradient(h)
            dx, dy = np.gradient(cx), np.gradient(cy)
            ttc = np.clip(h / np.maximum(dh, 1e-5), 0, 400) / 400  # looming-based proxy; dimensionless, noisy
            ego_tr = ego[np.clip(f, 0, len(ego) - 1)]
            for i in range(L - 1, len(f) - H_FRAMES, STRIDE):
                obs = range(i - L + 1, i + 1)
                if (cross[list(obs)] != 0).any() or (cross[i + 1 : i + 1 + H_FRAMES] == -1).any():
                    continue
                y = int((cross[i + 1 : i + 1 + H_FRAMES] == 1).any())
                ii = np.arange(i - L + 1, i + 1)
                X_ped.append(np.stack([cx[ii], cy[ii], w[ii], h[ii], dx[ii] * 50, dy[ii] * 50, dh[ii] * 50, walk[ii], look[ii], t[ii, 5] / 2], 1))
                X_int.append(np.concatenate([ego_tr[ii], ttc[ii, None]], 1))
                X_stat.append(_static(at, ds))
                fi = i + STEP * np.arange(1, K + 1)
                Fut_ev.append(ev[fi])
                Ev.append(ev[ii])
                Fut_box.append(np.stack([cx[fi] - cx[i], cy[fi] - cy[i]], 1))
                Ego_f.append(ego_tr[fi])
                Y.append(y)
                onset = np.where(cross[i + 1 : i + 1 + H_FRAMES] == 1)[0]
                rows.append((vid["split"], vid["video"], pid, i, int(onset[0]) + 1 if len(onset) else -1, float(at.get("intention_prob", np.nan) or np.nan) if at.get("intention_prob") not in ("", None) else np.nan))
    return dict(split=np.array([r[0] for r in rows]), video=np.array([r[1] for r in rows]), pid=np.array([r[2] for r in rows]), onset=np.array([r[4] for r in rows]), prob=np.array([r[5] for r in rows], np.float32),
                ped=np.array(X_ped, np.float32), inter=np.array(X_int, np.float32), stat=np.array(X_stat, np.float32), ev=np.array(Ev, np.int64), fut_ev=np.array(Fut_ev, np.int64), fut_box=np.array(Fut_box, np.float32), ego_f=np.array(Ego_f, np.float32), y=np.array(Y, np.float32)), audit
