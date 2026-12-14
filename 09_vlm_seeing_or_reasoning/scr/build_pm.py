"""Build the two Kaggle kernels of the SCR phase-matched follow-up (prereg_scr_pm.md). Nothing about the model,
prompts, views, renderer, crops or scoring changes: every piece is the frozen code, inlined verbatim.

  1. pid-vlm-scr-pm-data (CPU): frames (w672, as pid-vlm-pilot-data-test) + person/scene crops (as
     pid-vlm-sor-crops-test) for the 494 re-windowed non-crossers + 10 anchor crossers (unchanged S1 windows).
  2. pid-vlm-scr-pm-pass (GPU, T4 x2): probe/src/probe_kernel.py unchanged, with this job list:
     per track 5 PR passes (order YN, frozen views, hooked; visual states for the 3 primaries, as the probe run),
     5 P passes (order NY, frozen views) and R0-C2 (full view, no speed) YN + NY. Anchors carry the cached S1 scores.

  python scr/build_pm.py --user <account> [--push data|pass]
"""
import argparse, base64, gzip, hashlib, json, os, subprocess, sys

import numpy as np
import pandas as pd

H = os.path.dirname(os.path.abspath(__file__)); P = os.path.dirname(H); SOR = os.path.join(P, "seeing_or_reasoning")
sys.path[:0] = [os.path.join(SOR, "src"), os.path.join(P, "src")]
from prompts import perception_prompt  # noqa: E402
from pidvlm import user_text  # noqa: E402

PM = os.path.join(H, "outputs", "pm")
MODEL_ID, MODEL_REV = "Qwen/Qwen2.5-VL-3B-Instruct", "66285546d2b821cf421d4f5eb2576359d3770cd3"
LAYERS = [4, 9, 14, 18, 23, 27, 32, 36]
FROZEN_VIEW = json.load(open(os.path.join(SOR, "frozen.json")))["best_view"]
PASSES = [("walking", True), ("signal", True), ("crosswalk", True), ("looking", False), ("intersection", False)]
N_ANCHOR, N_CHECK_NEW, CAP_H, DET = 10, 10, 8.0, 3
SAMPLES_FILE = "samples_test_PM.jsonl"

ap = argparse.ArgumentParser(); ap.add_argument("--user", required=True); ap.add_argument("--push", choices=["data", "pass"])
A = ap.parse_args()

# ---------------------------------------------------------------- rows: 494 new windows + 10 anchor crossers
WSHA = open(os.path.join(PM, "pm_windows_test.sha256")).read().split()[0]
assert hashlib.sha256(open(os.path.join(PM, "pm_windows_test.jsonl"), "rb").read()).hexdigest() == WSHA
pm = [json.loads(l) for l in open(os.path.join(PM, "samples", "samples_test_S1.jsonl"))]
s1 = {}
for l in open(os.path.join(SOR, "outputs", "samples_all", "samples_test_S1.jsonl")):
    r = json.loads(l); s1[r["ped"]] = r
new = [r for r in pm if r["f1"] != s1[r["ped"]]["f1"]]
assert len(new) == 494 and all(r["label"] == 0 for r in new)
crossers = sorted(p for p, r in s1.items() if r["label"] == 1)
anchors = sorted(np.random.default_rng(0).choice(crossers, N_ANCHOR, replace=False).tolist())
rows = sorted(new, key=lambda r: r["ped"]) + [s1[p] for p in anchors]
assert len({r["ped"] for r in rows}) == len(rows)
blob = "".join(json.dumps(r) + "\n" for r in rows).encode()
SSHA = hashlib.sha256(blob).hexdigest()
open(os.path.join(PM, SAMPLES_FILE), "wb").write(blob)

# ---------------------------------------------------------------- jobs
cached = pd.concat([pd.read_parquet(os.path.join(SOR, "outputs", f"t_td3{x}", f"scores_TD3{x}_qwen.parquet")) for x in "abc"]
                   + [pd.read_parquet(os.path.join(SOR, "outputs", "t_tr0", "scores_TR0_qwen.parquet"))]).set_index("key").s.to_dict()
rng = np.random.default_rng(1)
check = set(anchors) | set(rng.choice(sorted(r["ped"] for r in new), N_CHECK_NEW, replace=False).tolist())
role = {r["ped"]: "new" for r in new} | {p: "anchor" for p in anchors}
jobs = []
for r in rows:
    ped = r["ped"]
    for cue, primary in PASSES:
        view = FROZEN_VIEW[cue]
        jobs.append(dict(key=f"{ped}|PR|{cue}|{view}|YN", ped=ped, split="test_pm", role=role[ped], cond="PR", cue=cue, view=view,
                         order="YN", kind="video", primary=primary, store_vis=primary, check=ped in check,
                         text=perception_prompt(cue, "YN"), ck=f"{ped}|P|{cue}|{view}|YN"))
        jobs.append(dict(key=f"{ped}|P|{cue}|{view}|NY", ped=ped, split="test_pm", role=role[ped], cond="P", cue=cue, view=view,
                         order="NY", kind="video", primary=False, store_vis=False, check=ped in check,
                         text=perception_prompt(cue, "NY"), ck=f"{ped}|P|{cue}|{view}|NY"))
    for order in ("YN", "NY"):
        jobs.append(dict(key=f"{ped}|R0|C2|full|{order}", ped=ped, split="test_pm", role=role[ped], cond="R0", variant="C2",
                         cue="C2", view="full", order=order, kind="video", primary=False, store_vis=False, check=ped in check,
                         text=user_text(False, order, r["v0"], r["v1"]), ck=f"{ped}|R0|C2|full|{order}"))
for j in jobs:
    ck = j.pop("ck")
    if j["role"] == "anchor":
        j["s_cached"] = float(cached[ck])
assert len({j["key"] for j in jobs}) == len(jobs) == 12 * len(rows)
jl = "".join(json.dumps(j) + "\n" for j in jobs)
JSHA = hashlib.sha256(jl.encode()).hexdigest()
man = dict(windows_sha256=WSHA, samples_file=SAMPLES_FILE, samples_sha256=SSHA, n_rows=len(rows), n_new=len(new),
           anchors=anchors, check_tracks=sorted(check), n_jobs=len(jobs), jobs_sha256=JSHA, layers=LAYERS, cap_h=CAP_H,
           det_tracks_per_gpu=DET, model=MODEL_ID, revision=MODEL_REV, views=FROZEN_VIEW, user=A.user)
open(os.path.join(PM, "jobs_PM.jsonl"), "w", encoding="utf-8").write(jl)
json.dump(man, open(os.path.join(PM, "manifest_PM.json"), "w"), indent=1)
print({k: v for k, v in man.items() if k not in ("anchors", "check_tracks")})

# ---------------------------------------------------------------- kernel 1: data (CPU)
pidvlm = open(os.path.join(P, "src", "pidvlm.py"), encoding="utf-8").read()
data_k = open(os.path.join(P, "probe", "data_kernels", "pid-vlm-pilot-data-test", "script.py"), encoding="utf-8").read()
crops_k = open(os.path.join(P, "probe", "data_kernels", "pid-vlm-sor-crops-test", "script.py"), encoding="utf-8").read()
# frozen frame-decode loop (data kernel) and crop code (crops kernel), taken verbatim from the kernels that made the S1 inputs
dec = data_k[data_k.index("hits = glob.glob(\"/kaggle/input/**/PIE_clips\""):data_k.index("FR = os.path.join(OUT, \"frames\")")]
crop = crops_k[crops_k.index("def crop_geometry(r, factor):"):crops_k.index("# QA sheets")]
crop = crop.replace("os.path.join(OUT, \"crops\"", "os.path.join(\"/kaggle/working\", \"crops\"")
dec = dec.replace("for r in s1:", "for r in rows:")
main = f'''
# ==== SCR phase-matched data kernel (scr/build_pm.py). Rows embedded; frames + crops with the frozen code. ====
import base64, glob, gzip, hashlib, json, os, random, subprocess, tarfile, time
from collections import Counter
OUT = "/kaggle/working/pie_pm"
os.makedirs(OUT, exist_ok=True)
REPORT = {{}}
VIEWS = {{"person": (2.0, 336), "scene": (6.0, 672)}}
def say(*a):
    print(*a, flush=True)
blob = gzip.decompress(base64.b64decode("{base64.b64encode(gzip.compress(blob)).decode()}"))
assert hashlib.sha256(blob).hexdigest() == "{SSHA}", "DATA GATE: embedded rows sha256"
open(os.path.join(OUT, "{SAMPLES_FILE}"), "wb").write(blob)
rows = [json.loads(l) for l in blob.decode().splitlines()]
say(len(rows), "rows")
'''
crop_part = ("clips_dir = sorted(glob.glob(\"/kaggle/input/**/PIE_clips\", recursive=True), key=len)[0]\n"
             "REPORT_C = {\"views\": {k: dict(factor=f, long_side=l) for k, (f, l) in VIEWS.items()}, \"tracks\": {}}\n"
             + crop.replace("REPORT = {\"views\": {k: dict(factor=f, long_side=l) for k, (f, l) in VIEWS.items()}, \"tracks\": {}}\n", "")
                   .replace("REPORT[\"tracks\"]", "REPORT_C[\"tracks\"]").replace("REPORT[\"validity\"]", "REPORT_C[\"validity\"]")
                   .replace("REPORT[\"size_summary\"]", "REPORT_C[\"size_summary\"]"))
tail = '''
REPORT["crops_validity"] = REPORT_C["validity"]; REPORT["crops_size_summary"] = REPORT_C["size_summary"]
assert REPORT["all_frames_written"] and REPORT_C["validity"]["ok"], "DATA GATE: frames or crops incomplete"
with tarfile.open("/kaggle/working/crops.tar", "w") as tf:
    tf.add("/kaggle/working/crops", arcname="crops")
subprocess.run(["rm", "-rf", "/kaggle/working/crops"], check=True)
subprocess.run(["tar", "-cf", "frames.tar", "frames"], cwd=OUT, check=True)
subprocess.run(["rm", "-rf", os.path.join(OUT, "frames")], check=True)
json.dump(REPORT, open(os.path.join(OUT, "setup_report.json"), "w"), indent=1)
say("DONE", json.dumps({k: v for k, v in REPORT.items() if k != "extraction"}))
'''
script = pidvlm + "\n" + main + dec + "\n" + crop_part + tail
kd = os.path.join(H, "kernels", "pid-vlm-scr-pm-data")
os.makedirs(kd, exist_ok=True)
open(os.path.join(kd, "script.py"), "w", encoding="utf-8").write(script)
json.dump({"id": f"{A.user}/pid-vlm-scr-pm-data", "title": "pid-vlm-scr-pm-data", "code_file": "script.py", "language": "python",
           "kernel_type": "script", "is_private": True, "enable_gpu": False, "enable_internet": True,
           "dataset_sources": ["trnhuminhtr/pedestrian-intention-estimation-pie"], "competition_sources": [], "kernel_sources": [],
           "model_sources": []}, open(os.path.join(kd, "kernel-metadata.json"), "w"), indent=1)

# ---------------------------------------------------------------- kernel 2: passes (GPU) = probe kernel, unchanged
b64 = base64.b64encode(gzip.compress(jl.encode())).decode()
sor = open(os.path.join(SOR, "src", "sor_score.py"), encoding="utf-8").read()
fn = sor[sor.index("def load_model(dev):"):sor.index("def worker(k):")]
cfg = (f'RUN_TAG = "PM"\nMODEL_ID = "{MODEL_ID}"\nMODEL_REV = "{MODEL_REV}"\nFAMILY = "qwen"\nWIDTH = 672\n'
       f'IVL_SIZE = 448\nSAMPLES_FILE = "{SAMPLES_FILE}"\nSAMPLES_SHA256 = "{SSHA}"\n'
       f'LAYERS = {LAYERS}\nSMOKE = False\nMAX_SCORING_H = {CAP_H}\nN_DET_TRACKS = {DET}\n'
       f'JOBS_B64 = "{b64}"\n')


def code(src):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": src.splitlines(keepends=True)}


nb = {"nbformat": 4, "nbformat_minor": 5,
      "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}, "language_info": {"name": "python"}},
      "cells": [code(cfg), code(pidvlm), code("import torch, time, os, json\n" + fn),
                code(open(os.path.join(P, "probe", "src", "probe_kernel.py"), encoding="utf-8").read())]}
kp = os.path.join(H, "kernels", "pid-vlm-scr-pm-pass")
os.makedirs(kp, exist_ok=True)
json.dump(nb, open(os.path.join(kp, "pid-vlm-scr-pm-pass.ipynb"), "w", encoding="utf-8"), indent=1)
json.dump({"id": f"{A.user}/pid-vlm-scr-pm-pass", "title": "pid-vlm-scr-pm-pass", "code_file": "pid-vlm-scr-pm-pass.ipynb",
           "language": "python", "kernel_type": "notebook", "is_private": True, "enable_gpu": True, "enable_internet": True,
           "dataset_sources": [], "kernel_sources": [f"{A.user}/pid-vlm-scr-pm-data"], "competition_sources": [], "model_sources": [],
           "machine_shape": "NvidiaTeslaT4"}, open(os.path.join(kp, "kernel-metadata.json"), "w"), indent=1)
print("wrote", kd, kp)
if A.push == "data":
    subprocess.run([sys.executable, "-m", "kaggle", "kernels", "push", "-p", kd], check=True)
elif A.push == "pass":
    subprocess.run([sys.executable, "-m", "kaggle", "kernels", "push", "-p", kp, "--accelerator", "NvidiaTeslaT4"], check=True)
