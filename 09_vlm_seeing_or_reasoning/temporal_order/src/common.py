"""Shared loaders for the temporal-readout feasibility experiment (CPU only).
Paths are relative to the pilot root (VLM/PID_vlm_audit/pilot)."""
import glob, hashlib, json, os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
TO = os.path.dirname(HERE)
P = os.path.dirname(TO)
SOR = os.path.join(P, "seeing_or_reasoning")
PM = os.path.join(P, "scr", "outputs", "pm")
RES = os.path.join(TO, "results")
CACHE = os.path.join(TO, "cache")
os.makedirs(RES, exist_ok=True); os.makedirs(CACHE, exist_ok=True)
LAYERS = [4, 9, 14, 18, 23, 27, 32, 36]
SOURCES = ["ENC"] + [f"VIS@{l}" for l in LAYERS]
SEEDS = [0, 1, 2, 3, 4]
PERM_SEED = 20261214


def jl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")]


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def cues(split):
    """Rows sorted by (clip, track_id), the order used throughout the study."""
    return pd.read_csv(os.path.join(SOR, f"cues_{split}.csv"), keep_default_na=False).sort_values(["clip", "track_id"]).reset_index(drop=True)


def s1_samples(split):
    return {r["ped"]: r for r in jl(os.path.join(SOR, "outputs", "samples_all", f"samples_{split}_S1.jsonl"))}


def pm_windows():
    return {r["ped"]: r for r in jl(os.path.join(PM, "pm_windows_test.jsonl"))}


def person_index(dirs):
    """{ped: (file, row)} for the person-view ENC/VIS rows (question-independent; first occurrence, PR condition)."""
    idx = {}
    for d in dirs:
        for p in sorted(glob.glob(os.path.join(d, "*.npz"))):
            z = np.load(p, allow_pickle=True)
            for i, k in enumerate(z["vis_keys"]):
                ped, cond, cue, view, _ = str(k).split("|")
                if cond == "PR" and view == "person" and ped not in idx:
                    idx[ped] = (p, i)
    return idx


def load_person(idx, peds, vis=True):
    """ENC [N,8,2048] and (optionally) VIS [N,8 layers,8 groups,2048], fp16 -> float32."""
    N = len(peds)
    enc = np.zeros((N, 8, 2048), np.float32)
    visa = np.zeros((N, 8, 8, 2048), np.float32) if vis else None
    byf = {}
    for a, ped in enumerate(peds):
        f, i = idx[ped]
        byf.setdefault(f, []).append((a, i))
    for f, lst in byf.items():
        z = np.load(f, allow_pickle=True)
        E = z["ENC"]; V = z["VIS"] if vis else None
        for a, i in lst:
            enc[a] = E[i]
            if vis:
                visa[a] = V[i]
    return enc, visa


def g6_seq(boxes, W=1920.0, Hh=1080.0):
    """Per-frame box motion (cx, cy, w, h, dcx, dh), as in cuegraph/cg_data.py."""
    b = np.asarray(boxes, float)
    cx = (b[:, 0] + b[:, 2]) / 2; cy = (b[:, 1] + b[:, 3]) / 2
    w = b[:, 2] - b[:, 0]; h = b[:, 3] - b[:, 1]
    dcx = np.r_[0, np.diff(cx)]; dh = np.r_[0, np.diff(h)]
    return np.stack([cx / W, cy / Hh, w / W, h / Hh, dcx / W, dh / Hh], 1).astype(np.float32)


def fixed_perms(n=32, seed=PERM_SEED):
    rng = np.random.default_rng(seed)
    out, seen = [], set()
    while len(out) < n:
        p = tuple(int(x) for x in rng.permutation(8))
        if p not in seen:
            seen.add(p); out.append(p)
    return np.array(out)
