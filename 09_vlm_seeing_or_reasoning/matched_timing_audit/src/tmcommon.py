import glob, importlib.util, json, os
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); MT = os.path.dirname(HERE); P = os.path.dirname(MT)
_sp = importlib.util.spec_from_file_location("to_common", os.path.join(P, "temporal_order", "src", "common.py"))
_to = importlib.util.module_from_spec(_sp); _sp.loader.exec_module(_to)
jl, sha256, cues, s1_samples, pm_windows, g6_seq, LAYERS, SEEDS = _to.jl, _to.sha256, _to.cues, _to.s1_samples, _to.pm_windows, _to.g6_seq, _to.LAYERS, _to.SEEDS
PM = os.path.join(P, "scr", "outputs", "pm"); SOR = os.path.join(P, "seeing_or_reasoning")
TAG = os.environ.get("MT_TAG", "q3b")      # q3b = the Qwen-3B run (unchanged paths); q7b, i2b, i8b = extracted checkpoints (subfolders)
RES = os.path.join(MT, "results") if TAG == "q3b" else os.path.join(MT, "results", TAG)
CACHE = os.path.join(MT, "cache") if TAG == "q3b" else os.path.join(MT, "cache", TAG)
LOGS = os.path.join(MT, "logs"); Q3B_RES = os.path.join(MT, "results")
EXT = os.path.join(MT, "extract", "outputs")      # downloaded kernel outputs: EXT/<tag>/{A,B}/features/<split>/*.npz
L7 = [3, 7, 11, 14, 18, 21, 25, 28]; VL_EXT = [3, 7, 11, 14, 18, 21]      # relative-depth analogues of the 3B VIS@4..27
for d in (RES, CACHE, LOGS): os.makedirs(d, exist_ok=True)
VL = [4, 9, 14, 18, 23, 27]; SRC = ["ENC"] + [f"VIS@{l}" for l in VL]
ANCHORS = ["3_10_634", "3_10_671", "3_10_678", "3_11_714", "3_15_828", "3_15_836", "3_16_937", "3_3_308", "3_5_407", "3_5_409"]


def load_groups(dirs, view, peds=None):
    """{ped: [7 sources, 8 groups, 2048] float32} for one view (ENC then VIS@VL), first PR occurrence per ped."""
    want = None if peds is None else set(peds); out = {}
    for d in dirs:
        for p in sorted(glob.glob(os.path.join(d, "*.npz"))):
            z = np.load(p, allow_pickle=True); vk = [str(k).split("|") for k in z["vis_keys"]]
            sel = [i for i, k in enumerate(vk) if k[1] == "PR" and k[3] == view and (want is None or k[0] in want) and k[0] not in out]
            if not sel: continue
            E, V = z["ENC"], z["VIS"]
            for i in sel:
                out[vk[i][0]] = np.concatenate([E[i].astype(np.float32)[None], V[i][[LAYERS.index(l) for l in VL]].astype(np.float32)], 0)
    return out
