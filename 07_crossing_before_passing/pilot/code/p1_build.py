"""P1: person-period landmark datasets (PIE, JAAD), WACV windows, phase-matched pool."""
import numpy as np, pandas as pd, os, math, collections
from common import *

JAAD_SPLIT = r"C:\Users\Siddhesh\OneDrive\Desktop\Sweden\Siddhesh\data\JAAD\split_ids\default"
cfg = load_cfg()
PIE_SPLIT = {s: k for k, v in cfg["splits"]["pie"].items() for s in v}
J_SPLIT = {}
for k in ["train", "val", "test"]:
    for line in open(os.path.join(JAAD_SPLIT, k + ".txt")):
        if line.strip():
            J_SPLIT[line.strip()] = k

FEATS = ["cx", "cy", "w", "h", "dcx", "dcy", "dh", "ego_v", "ego_a"]   # index 0-6 = F1, 7-8 = ego


def frame_feats(t):
    b = t["bbox"].astype(np.float64); W, Hh = t["W"], t["H"]
    cx = (b[:, 0] + b[:, 2]) / 2 / W; cy = (b[:, 1] + b[:, 3]) / 2 / Hh; w = (b[:, 2] - b[:, 0]) / W; h = (b[:, 3] - b[:, 1]) / Hh
    dcx = np.gradient(cx) * 10; dcy = np.gradient(cy) * 10
    dh = np.gradient(h) / np.maximum(h, 1e-3) * 10
    if t["ds"] == "pie":
        sp = t["speed"][t["frames"]].astype(np.float64)
        sp_prev = t["speed"][np.maximum(t["frames"] - 5, 0)].astype(np.float64)
        ac = (sp - sp_prev) / (5 / 30.0)
    else:
        sp = np.zeros(len(cx)); ac = np.zeros(len(cx))
    return np.stack([cx, cy, w, h, dcx, dcy, dh, sp, ac], 1).astype(np.float32)


def split_of(t):
    return PIE_SPLIT[t["set"]] if t["ds"] == "pie" else J_SPLIT.get(t["video"], "none")


def build(ds):
    d = load_tracks()[ds]
    X, meta = [], []
    gaps = 0
    for t in d:
        sp = split_of(t)
        if sp == "none":
            continue
        K, f_ev = type_track(t, os.environ.get("TYPING", "rep"))
        fr = t["frames"]
        if len(fr) > 1 and (np.diff(fr) > 1).any():
            gaps += 1
        F = frame_feats(t)
        key = f"{t['video']}_{t['pid']}"
        s_idx = OBS - 1
        while s_idx < len(fr) and fr[s_idx] < f_ev:
            dt = f_ev - fr[s_idx]
            tb = math.ceil(dt / BIN)
            if K in (1, 2):
                if tb <= H:
                    T, delta, nobs = tb, K, tb - 1
                else:
                    T, delta, nobs = H, 0, H
            else:   # censored at track end
                full = int(dt // BIN)
                if full >= H:
                    T, delta, nobs = H, 0, H
                else:
                    T, delta, nobs = full, 0, full
            if not (delta == 0 and nobs == 0):
                X.append(F[s_idx - OBS + 1:s_idx + 1]); meta.append(dict(ds=ds, split=sp, key=key, video=t["video"], s_frame=int(fr[s_idx]), K_track=K, T=T, delta=delta,
                                                                      nobs=nobs, t_since=int(fr[s_idx] - fr[0]), cens_reason=end_reason(t) if K == 0 else ""))
            s_idx += LM_STRIDE
    X = np.stack(X); m = pd.DataFrame(meta)
    print(ds, "landmarks", len(m), "tracks w/ frame gaps", gaps)
    return X, m


def build_windows_pie():
    """WACV windows (TTE 30-60, obs 16, overlap 0.6) and phase pool (negatives, all windows with TTE >= 30)."""
    d = load_tracks()["pie"]
    X, meta = [], []
    olap = int((1 - 0.6) * OBS)
    for t in d:
        fr = t["frames"]; cp = int(t["crossing_point"])
        if cp not in set(fr.tolist()):
            continue
        end_idx = int(np.where(fr == cp)[0][0]); L = end_idx + 1
        F = frame_feats(t); label = int(t["crossing"] > 0); sp = split_of(t); key = f"{t['video']}_{t['pid']}"
        full_end = len(fr) - 1
        # WACV windows
        if L >= OBS + 30:
            st0 = max(0, L - OBS - 60); st1 = L - OBS - 30
            for st in range(st0, st1 + 1, olap):
                X.append(F[st:st + OBS]); meta.append(dict(kind="std", split=sp, key=key, y=label, r=full_end - (st + OBS - 1), tte=L - 1 - (st + OBS - 1), cross=t["crossing"]))
        # phase pool: negatives only, every window ending >= 30 frames before the (last-2) 'event'
        if label == 0:
            for st in range(0, L - OBS - 30 + 1, olap):
                X.append(F[st:st + OBS]); meta.append(dict(kind="pool", split=sp, key=key, y=0, r=full_end - (st + OBS - 1), tte=L - 1 - (st + OBS - 1), cross=t["crossing"]))
    return np.stack(X), pd.DataFrame(meta)


if __name__ == "__main__":
    out = {}
    for ds in ["pie", "jaad"]:
        X, m = build(ds)
        np.save(os.path.join(WORK, f"pp_{ds}_X.npy"), X); m.to_parquet(os.path.join(ROOT, f"pp_{ds}.parquet"))
        out[ds] = m
    Xw, mw = build_windows_pie()
    np.save(os.path.join(WORK, "win_pie_X.npy"), Xw); mw.to_parquet(os.path.join(ROOT, "windows_pie.parquet"))
    L = []
    for ds in ["pie", "jaad"]:
        m = out[ds]
        L.append(f"\n== {ds}: landmarks {len(m)}, pedestrians {m.key.nunique()}")
        L.append(m.groupby("split").agg(n=("T", "size"), peds=("key", "nunique"), cross=("delta", lambda x: (x == 1).sum()), passed=("delta", lambda x: (x == 2).sum()),
                                        cens_all=("delta", lambda x: (x == 0).sum())).to_string())
        L.append("censoring before horizon (track-end censoring, T<H): " + str(((m.delta == 0) & (m["T"] < H)).sum()))
        L.append("landmarks per pedestrian: median %.1f mean %.1f" % (m.groupby("key").size().median(), m.groupby("key").size().mean()))
    L.append("\n== WACV windows / pool")
    L.append(mw.groupby(["kind", "split", "y"]).size().to_string())
    L.append("WACV std: pedestrians per split/label")
    L.append(mw[mw.kind == "std"].groupby(["split", "y"]).key.nunique().to_string())
    s = mw[mw.kind == "std"]
    L.append("r (frames from window end to full track end), std windows: crossers median %.0f [%.0f,%.0f], non-crossers median %.0f [%.0f,%.0f]" % (
        s[s.y == 1].r.median(), s[s.y == 1].r.min(), s[s.y == 1].r.max(), s[s.y == 0].r.median(), s[s.y == 0].r.min(), s[s.y == 0].r.max()))
    # crossers dropped by the WACV window rule
    d = load_tracks()["pie"]
    drop = sum(1 for t in d if t["crossing"] == 1 and (np.where(t["frames"] == t["crossing_point"])[0][0] + 1) < OBS + 30)
    L.append(f"PIE crossers with fewer than {OBS+30} frames up to onset (silently dropped by WACV windows): {drop} of 519")
    open(os.path.join(WORK, "p1_summary.txt"), "w").write("\n".join(L)); print("\n".join(L))
