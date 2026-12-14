"""Build the layer-wise probe extraction kernels (frozen Qwen2.5-VL-3B, read-only hooks). Frozen: prereg_probe.md (1fbbf16).
Usage: python probe/build_probe.py --run SMOKE|VAL|JAAD|TRAIN|TEST --user <account> [--push]
Runs:
  SMOKE  10 PIE val tracks (seed 0) x 5 passes, visual states stored for every pass, hooked vs unhooked on every pass.
  VAL / TRAIN / TEST  all PIE tracks of that split; JAAD  JAAD test (206) + val (27).
         5 passes per track (P-walk, P-sig, P-cw primary with ENC/VIS/Q; P-look, P-int Q only, PR-04), order YN.
         Hooked vs unhooked on all passes of 20 random tracks per split (seed 1); cached-score delta on every pass.
Prompts: seeing_or_reasoning/src/prompts.py perception_prompt(cue, "YN"), unchanged. Views: frozen best_view.
Scoring: sor_score.py load_model ... set_determinism verbatim (D14 fp32 head, D24 determinism, frozen NaN retry).
Data: <user>/<data kernel> (frames + samples, sha256 gate) and the matching crops kernel output."""
import argparse, base64, gzip, hashlib, json, os, subprocess, sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
PILOT = os.path.dirname(HERE)
SOR = os.path.join(PILOT, "seeing_or_reasoning")
JAAD = os.path.join(PILOT, "jaad")
sys.path.insert(0, os.path.join(SOR, "src"))
from prompts import perception_prompt  # noqa: E402

MODEL_ID, MODEL_REV = "Qwen/Qwen2.5-VL-3B-Instruct", "66285546d2b821cf421d4f5eb2576359d3770cd3"
LAYERS = [4, 9, 14, 18, 23, 27, 32, 36]          # 36 decoder layers; 1-based, output of layer L
FROZEN_VIEW = json.load(open(os.path.join(SOR, "frozen.json")))["best_view"]
PASSES = [("walking", True), ("signal", True), ("crosswalk", True), ("looking", False), ("intersection", False)]
SA = os.path.join(SOR, "outputs", "samples_all")
SO = os.path.join(SOR, "outputs")
JK = os.path.join(JAAD, "data", "kaggle_data")
SPLIT = {
    "SMOKE": dict(splits={"val": os.path.join(SA, "samples_val_S1.jsonl")}, samples=os.path.join(SA, "samples_val_S1.jsonl"),
                  data="pid-vlm-pilot-data", crops="pid-vlm-sor-crops",
                  cached=[os.path.join(SO, "d3_qwen", "v1", "D3_qwen", "scores_D3_qwen.parquet")], n_tracks=10, cap=1.0, det_tracks=2),
    "VAL": dict(splits={"val": os.path.join(SA, "samples_val_S1.jsonl")}, samples=os.path.join(SA, "samples_val_S1.jsonl"),
                data="pid-vlm-pilot-data", crops="pid-vlm-sor-crops",
                cached=[os.path.join(SO, "d3_qwen", "v1", "D3_qwen", "scores_D3_qwen.parquet")], cap=1.1, det_tracks=5),
    "TRAIN": dict(splits={"train": os.path.join(SA, "samples_train_S1.jsonl")}, samples=os.path.join(SA, "samples_train_S1.jsonl"),
                  data="pid-vlm-pilot-data-train", crops="pid-vlm-sor-crops-train",
                  cached=[os.path.join(SO, f"KP{x}_qwen", f"scores_KP{x}_qwen.parquet") for x in "abcd"], cap=3.6, det_tracks=5),
    "TEST": dict(splits={"test": os.path.join(SA, "samples_test_S1.jsonl")}, samples=os.path.join(SA, "samples_test_S1.jsonl"),
                 data="pid-vlm-pilot-data-test", crops="pid-vlm-sor-crops-test",
                 cached=[os.path.join(SO, f"t_td3{x}", f"scores_TD3{x}_qwen.parquet") for x in "abc"], cap=3.2, det_tracks=5),
    "JAAD": dict(splits={"jaad_test": os.path.join(JK, "samples_jaad_test_S1.jsonl"), "jaad_val": os.path.join(JK, "samples_jaad_val_S1.jsonl")},
                 samples=os.path.join(JAAD, "data", "kag_check", "rd", "samples_jaad_all_S1.jsonl"), data="pid-vlm-jaad-data", crops=None,
                 cached=[os.path.join(JAAD, "outputs", f"jx{x}", f"scores_JX{x}_qwen.parquet") for x in "123"], cap=1.5, det_tracks=5),
}
# PR-10: JAADR = the JAAD tracks with no pass in outputs/jaad (GPU 0 of JAAD v2 died of CUDA OOM). Same jobs, same check tracks.
SPLIT["JAADR"] = dict(SPLIT["JAAD"], rerun_of="jaad", cap=1.0, det_tracks=3)
# PR-12: fresh-process repeats (user decision 10 Dec): the 10 tracks the skipped end-of-run determinism check would have used
# (first 5 per GPU = first 10 sorted tracks) plus every pass with |s - cached| > 2e-2; all scored hooked AND unhooked.
SPLIT["REPRO_TRAIN"] = dict(SPLIT["TRAIN"], repro_of="train", cap=1.0, det_tracks=2)
SPLIT["REPRO_TEST"] = dict(SPLIT["TEST"], repro_of="test", cap=1.0, det_tracks=2)

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True, choices=list(SPLIT))
ap.add_argument("--user", required=True)
ap.add_argument("--push", action="store_true")
A = ap.parse_args()
C = SPLIT[A.run]
smoke = A.run == "SMOKE"

samples_path = C["samples"]
split_of = {}
for sp, f in C["splits"].items():
    for l in open(f):
        split_of[json.loads(l)["ped"]] = sp
all_rows = {json.loads(l)["ped"] for l in open(samples_path)}
assert set(split_of) <= all_rows, "split tracks missing from the samples file"
peds = sorted(split_of)
if smoke:
    peds = sorted(np.random.default_rng(0).choice(peds, C["n_tracks"], replace=False).tolist())
check = set(peds) if smoke else set()
if not smoke:
    rng = np.random.default_rng(1)
    for sp in C["splits"]:
        ps = sorted(p for p in peds if split_of[p] == sp)
        check |= set(rng.choice(ps, min(20, len(ps)), replace=False).tolist())
if C.get("rerun_of"):
    import glob as _g
    have = {json.loads(l)["ped"] for f in _g.glob(os.path.join(HERE, "outputs", C["rerun_of"], "passes_g*.jsonl")) for l in open(f)}
    peds = [p for p in peds if p not in have]
    print("rerun: tracks already extracted", len(have), "-> to run", len(peds))
cached = pd.concat([pd.read_parquet(p) for p in C["cached"]]).set_index("key").s.to_dict()

jobs = []
for ped in peds:
    for cue, primary in PASSES:
        view = FROZEN_VIEW[cue]
        j = dict(key=f"{ped}|PR|{cue}|{view}|YN", ped=ped, split=split_of[ped], cond="PR", cue=cue, view=view, order="YN",
                 kind="video", primary=primary, store_vis=bool(smoke or primary), check=ped in check,
                 text=perception_prompt(cue, "YN"))
        ck = f"{ped}|P|{cue}|{view}|YN"
        if ck in cached:
            j["s_cached"] = float(cached[ck])
        jobs.append(j)
if C.get("repro_of"):
    det_peds = set(peds[:10])
    pp = pd.read_parquet(os.path.join(HERE, "outputs", C["repro_of"], f"passes_{C['repro_of'].upper()}.parquet"))
    mism = set(pp.key[pp.d_cached > 2e-2])
    jobs = [dict(j, check=True) for j in jobs if j["ped"] in det_peds or j["key"] in mism]
    peds = sorted({j["ped"] for j in jobs})
    check = set(peds)
    print("repro:", len(det_peds), "det tracks,", len(mism), "mismatched passes ->", len(jobs), "jobs,", len(peds), "tracks")
assert len({j["key"] for j in jobs}) == len(jobs)
assert all("s_cached" in j for j in jobs), "cached native score missing for some pass"
jl = "".join(json.dumps(j) + "\n" for j in jobs)
os.makedirs(os.path.join(HERE, "jobs"), exist_ok=True)
open(os.path.join(HERE, "jobs", f"jobs_{A.run}.jsonl"), "w", encoding="utf-8").write(jl)
man_p = os.path.join(HERE, "jobs", "manifest.json")
M = json.load(open(man_p)) if os.path.exists(man_p) else {}
M[A.run] = dict(splits={sp: sum(split_of[p] == sp for p in peds) for sp in C["splits"]}, n=len(jobs), n_peds=len(peds),
                peds=peds if smoke else None, n_check_tracks=len(check),
                sha256=hashlib.sha256(jl.encode()).hexdigest(), layers=LAYERS, user=A.user, cap_h=C["cap"],
                samples_file=os.path.basename(samples_path),
                samples_sha256=hashlib.sha256(open(samples_path, "rb").read()).hexdigest(),
                n_with_cached=sum("s_cached" in j for j in jobs))
json.dump(M, open(man_p, "w"), indent=1)
print(A.run, {k: v for k, v in M[A.run].items() if k != "peds"})

b64 = base64.b64encode(gzip.compress(jl.encode())).decode()
sor = open(os.path.join(SOR, "src", "sor_score.py"), encoding="utf-8").read()
fn = sor[sor.index("def load_model(dev):"):sor.index("def worker(k):")]   # frozen load_model + scoring functions, verbatim
cfg = (f'RUN_TAG = "{A.run}"\nMODEL_ID = "{MODEL_ID}"\nMODEL_REV = "{MODEL_REV}"\nFAMILY = "qwen"\nWIDTH = 672\n'
       f'IVL_SIZE = 448\nSAMPLES_FILE = "{os.path.basename(samples_path)}"\nSAMPLES_SHA256 = "{M[A.run]["samples_sha256"]}"\n'
       f'LAYERS = {LAYERS}\nSMOKE = {smoke}\nMAX_SCORING_H = {C["cap"]}\nN_DET_TRACKS = {C["det_tracks"]}\n'
       f'JOBS_B64 = "{b64}"\n')


def code(src):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": src.splitlines(keepends=True)}


slug = f"pid-vlm-probe-{A.run.lower().replace('_', '-')}"
nb = {"nbformat": 4, "nbformat_minor": 5,
      "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                   "language_info": {"name": "python"}},
      "cells": [code(cfg), code(open(os.path.join(PILOT, "src", "pidvlm.py"), encoding="utf-8").read()),
                code("import torch, time, os, json\n" + fn),
                code(open(os.path.join(HERE, "src", "probe_kernel.py"), encoding="utf-8").read())]}
kdir = os.path.join(HERE, "kernels", f"{slug}-{A.user}")
os.makedirs(kdir, exist_ok=True)
json.dump(nb, open(os.path.join(kdir, f"{slug}.ipynb"), "w", encoding="utf-8"), indent=1)
meta = {"id": f"{A.user}/{slug}", "title": slug, "code_file": f"{slug}.ipynb", "language": "python",
        "kernel_type": "notebook", "is_private": True, "enable_gpu": True, "enable_internet": True,
        "dataset_sources": [], "kernel_sources": [f"{A.user}/{C['data']}"] + ([f"{A.user}/{C['crops']}"] if C["crops"] else []),
        "competition_sources": [], "model_sources": [], "machine_shape": "NvidiaTeslaT4"}
json.dump(meta, open(os.path.join(kdir, "kernel-metadata.json"), "w"), indent=1)
print("wrote", kdir)
if A.push:
    subprocess.run([sys.executable, "-m", "kaggle", "kernels", "push", "-p", kdir, "--accelerator", "NvidiaTeslaT4"],
                   check=True)
