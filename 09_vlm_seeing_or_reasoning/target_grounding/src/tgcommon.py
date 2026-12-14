"""Shared helpers (CPU only). Paths relative to the pilot root."""
import glob, hashlib, json, os, sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
TG = os.path.dirname(HERE)
P = os.path.dirname(TG)
import importlib.util
_sp = importlib.util.spec_from_file_location("to_common", os.path.join(P, "temporal_order", "src", "common.py"))
_to = importlib.util.module_from_spec(_sp); _sp.loader.exec_module(_to)
jl, sha256, cues, s1_samples, pm_windows, LAYERS, SEEDS = _to.jl, _to.sha256, _to.cues, _to.s1_samples, _to.pm_windows, _to.LAYERS, _to.SEEDS
SOR = os.path.join(P, "seeing_or_reasoning")
PM = os.path.join(P, "scr", "outputs", "pm")
RES = os.path.join(TG, "results"); CACHE = os.path.join(TG, "cache"); LOGS = os.path.join(TG, "logs")
for d in (RES, CACHE, LOGS):
    os.makedirs(d, exist_ok=True)
VL = [4, 9, 14, 18, 23, 27]                       # eligible-by-prior LM layers (VIS@32/36 dropped, TO-01)
VSRC = ["ENC"] + [f"VIS@{l}" for l in VL]          # pooled-vision sources, order of the tie rule
ANCHORS = ["3_10_634", "3_10_671", "3_10_678", "3_11_714", "3_15_828", "3_15_836", "3_16_937", "3_3_308", "3_5_407", "3_5_409"]
WORDER = [f"Q@{l}" for l in (27, 23, 18, 14, 9, 4)] + ["ENC"] + [f"VIS@{l}" for l in (27, 23, 18, 14, 9, 4)]   # walking-candidate tie order


def pm_cues():
    return pd.read_csv(os.path.join(PM, "cues", "cues_test.csv"), keep_default_na=False).set_index("track_id")


def load_pooled(dirs, peds=None):
    """{ped: dict(person=[7,2048], scene=[7,2048], q=[6,2048])} — group-mean of ENC and VIS@VL (float32), and the walking-pass
    person-view Q states at VL. First occurrence of a visual row per (ped, view); Q from the PR|walking|person|YN pass."""
    want = None if peds is None else set(peds)
    out = {}
    for d in dirs:
        for p in sorted(glob.glob(os.path.join(d, "*.npz"))):
            z = np.load(p, allow_pickle=True)
            vk = [str(k).split("|") for k in z["vis_keys"]]
            sel = [i for i, k in enumerate(vk) if k[1] == "PR" and k[3] in ("person", "scene") and (want is None or k[0] in want)
                   and k[3] not in out.get(k[0], {})]
            if sel:
                E, V = z["ENC"], z["VIS"]
                for i in sel:
                    ped, _, _, view, _ = vk[i]
                    v = np.concatenate([E[i].astype(np.float32).mean(0, keepdims=True),
                                        V[i][[LAYERS.index(l) for l in VL]].astype(np.float32).mean(1)], 0)
                    out.setdefault(ped, {})[view] = v
            qk = [str(k).split("|") for k in z["keys"]]
            qs = [i for i, k in enumerate(qk) if k[1] == "PR" and k[2] == "walking" and k[3] == "person" and k[4] == "YN"
                  and (want is None or k[0] in want) and "q" not in out.get(k[0], {})]
            if qs:
                Q = z["Q"]
                for i in qs:
                    out.setdefault(qk[i][0], {})["q"] = Q[i][[LAYERS.index(l) for l in VL]].astype(np.float32)
    return out


def stack(pool, peds, key):
    return np.stack([pool[p][key] for p in peds])
