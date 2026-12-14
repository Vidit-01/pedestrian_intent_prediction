import os, pickle, json, hashlib
import numpy as np
ROOT = r"C:\Users\Siddhesh\OneDrive\Desktop\Sweden\Final\pilot"
WORK = os.path.join(ROOT, "work"); RES = os.path.join(ROOT, "results"); FINAL = os.path.dirname(ROOT)
os.makedirs(WORK, exist_ok=True); os.makedirs(RES, exist_ok=True)

BIN = 6          # frames per bin (0.2 s)
H = 20           # horizon bins (4 s)
OBS = 16         # observation frames
LM_STRIDE = 15   # landmark spacing
FPS = 30


def load_tracks():
    return pickle.load(open(os.path.join(WORK, "tracks.pkl"), "rb"))


def load_cfg():
    return json.load(open(os.path.join(ROOT, "pilot_config.json")))


def at_border(box, W, Hh, m):
    return bool(box[0] <= m * W or box[2] >= (1 - m) * W or box[1] <= m * Hh or box[3] >= (1 - m) * Hh)


def end_reason(t, m=0.03):
    """Heuristic reason why a track ends (priority: border > clip_end > occluded > interior)."""
    if at_border(t["bbox"][-1], t["W"], t["H"], m):
        return "border"
    if t["frames"][-1] >= t["nframes"] - 1 - 2:
        return "clip_end"
    if (t["occ"][-3:] == 2).all():
        return "occluded"
    return "interior"


def ego_speed_at(t, f):
    if t["ds"] != "pie":
        return np.nan
    return float(t["speed"][min(f, len(t["speed"]) - 1)])


def type_track(t, variant="main", m=0.03, spd_thr=5.0, irrelevant="pass"):
    """Return (K, event_frame). K: 1 cross, 2 pass, 0 censored. event_frame = frame id of the outcome.
    variants: main | 2b (no speed condition) | 2c (box centre leaves central corridor first)."""
    fr = t["frames"]; end_f = int(fr[-1])
    crossing = t["crossing"]
    # ---- crossing onset
    onset = None
    if t["ds"] == "pie":
        if crossing == 1:
            onset = int(t["crossing_point"])
    else:
        if t["beh"] and crossing == 1:
            onset = int(t["crossing_point"]) if t["crossing_point"] in set(fr.tolist()) else None
        if onset is None and t["beh"] and crossing == 1:   # crossing_point missing: re-derive from per-frame cross labels
            idx = np.where(t["cross_f"] == 1)[0]
            if len(idx):
                onset = int(fr[idx[0]])
    # ---- pass candidates
    pass_f = None
    reason = end_reason(t, m)
    if variant == "rep":      # repaired rule after G0: border exit = pass for every non-crossing track, no speed condition, irrelevant typed by end rule
        if reason == "border":
            pass_f = end_f
    elif crossing == -1 and irrelevant == "pass":
        pass_f = end_f
    elif reason == "border":
        if t["ds"] == "pie" and variant != "2b":
            if ego_speed_at(t, end_f) > spd_thr:
                pass_f = end_f
        else:
            pass_f = end_f
    if variant == "2c":
        cx = (t["bbox"][:, 0] + t["bbox"][:, 2]) / 2 / t["W"]
        inside = (cx >= 0.25) & (cx <= 0.75)
        seen_in = np.maximum.accumulate(inside)
        ex = np.where(seen_in & ~inside)[0]
        if len(ex):
            f_ex = int(fr[ex[0]])
            pass_f = f_ex if pass_f is None else min(pass_f, f_ex)
    if onset is not None and (pass_f is None or onset <= pass_f):
        return 1, onset
    if pass_f is not None:
        return 2, pass_f
    return 0, end_f
