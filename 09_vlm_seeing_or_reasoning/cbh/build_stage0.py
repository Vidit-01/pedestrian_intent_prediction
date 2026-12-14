"""CBH Stage 0 smoke kernels (brief: cbh/AGENT_PROMPT.md). Nothing here touches PIE test or JAAD test.
Usage: python cbh/build_stage0.py --run J3B|P7B --user <account> [--push]
  J3B  Qwen2.5-VL-3B on 10 JAAD train tracks (seed 0): the probe-study kernel (probe/src/probe_kernel.py) unchanged,
       the probe layers, the frozen 3B views, 5 passes per track (order YN), hooked vs unhooked on every pass.
       Data: <user>/pid-vlm-jaad-data (frames + crops + samples_jaad_all_S1.jsonl, the probe JAAD run's sha256 gate).
  P7B  Qwen2.5-VL-7B on 10 PIE val tracks (the probe SMOKE tracks): cbh/src/cbh7b_kernel.py (7B load path + the probe
       hooks verbatim, CB-01), all 26 location/layer/feature combinations at the 7B layer map (CB-02), the frozen 7B
       views, hooked vs unhooked on every pass, determinism on 2 tracks.
       Data: <user>/pid-vlm-pilot-data + <user>/pid-vlm-sor-crops (val)."""
import argparse, base64, gzip, hashlib, json, os, subprocess, sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
PILOT = os.path.dirname(HERE)
SOR = os.path.join(PILOT, "seeing_or_reasoning")
JAAD = os.path.join(PILOT, "jaad")
PROBE = os.path.join(PILOT, "probe")
sys.path.insert(0, os.path.join(SOR, "src"))
from prompts import perception_prompt  # noqa: E402

M3 = ("Qwen/Qwen2.5-VL-3B-Instruct", "66285546d2b821cf421d4f5eb2576359d3770cd3")
M7 = ("Qwen/Qwen2.5-VL-7B-Instruct", "cc594898137f460bfe9f0759e9844b3ce807cfb5")
L3 = [4, 9, 14, 18, 23, 27, 32, 36]                                  # 36 decoder layers (probe study)
L7 = [round(L * 28 / 36) for L in L3]                                 # CB-02: same relative depth, 28 layers
assert L7 == [3, 7, 11, 14, 18, 21, 25, 28], L7
PASSES = [("walking", True), ("signal", True), ("crosswalk", True), ("looking", False), ("intersection", False)]
SA = os.path.join(SOR, "outputs", "samples_all")
RUNS = {
    "J3B": dict(model=M3, layers=L3, views=json.load(open(os.path.join(SOR, "frozen.json")))["best_view"],
                split_file=os.path.join(JAAD, "data", "kaggle_data", "samples_jaad_train_S1.jsonl"),
                samples=os.path.join(JAAD, "data", "kag_check", "rd", "samples_jaad_all_S1.jsonl"),
                cached=[os.path.join(JAAD, "outputs", f"jx{x}", f"scores_JX{x}_qwen.parquet") for x in "12"],
                sources=["pid-vlm-jaad-data"], kernel=os.path.join(PROBE, "src", "probe_kernel.py"), cap=1.0, det=2),
    "P7B": dict(model=M7, layers=L7, views=json.load(open(os.path.join(PILOT, "scale_7b", "frozen_7b.json")))["best_view"],
                split_file=os.path.join(SA, "samples_val_S1.jsonl"), samples=os.path.join(SA, "samples_val_S1.jsonl"),
                cached=[os.path.join(PILOT, "scale_7b", "val_rushabh", "outputs", "merged", "scores_V7_D3.parquet")],
                sources=["pid-vlm-pilot-data", "pid-vlm-sor-crops"], kernel=os.path.join(HERE, "src", "cbh7b_kernel.py"),
                cap=1.5, det=2),
}

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True, choices=list(RUNS))
ap.add_argument("--user", required=True)
ap.add_argument("--push", action="store_true")
A = ap.parse_args()
C = RUNS[A.run]

pool = sorted(json.loads(l)["ped"] for l in open(C["split_file"]))
peds = sorted(np.random.default_rng(0).choice(pool, 10, replace=False).tolist())
allrows = {json.loads(l)["ped"] for l in open(C["samples"])}
assert set(peds) <= allrows
cached = pd.concat([pd.read_parquet(p) for p in C["cached"]]).set_index("key").s.to_dict()
jobs = []
for ped in peds:
    for cue, primary in PASSES:
        view = C["views"][cue]
        j = dict(key=f"{ped}|PR|{cue}|{view}|YN", ped=ped, split=A.run, cond="PR", cue=cue, view=view, order="YN",
                 kind="video", primary=primary, store_vis=True, check=True, text=perception_prompt(cue, "YN"))
        ck = f"{ped}|P|{cue}|{view}|YN"
        assert ck in cached, ck
        j["s_cached"] = float(cached[ck])
        jobs.append(j)
jl = "".join(json.dumps(j) + "\n" for j in jobs)
ssha = hashlib.sha256(open(C["samples"], "rb").read()).hexdigest()
os.makedirs(os.path.join(HERE, "jobs"), exist_ok=True)
open(os.path.join(HERE, "jobs", f"jobs_S0_{A.run}.jsonl"), "w", encoding="utf-8").write(jl)
man_p = os.path.join(HERE, "jobs", "manifest.json")
M = json.load(open(man_p)) if os.path.exists(man_p) else {}
M[f"S0_{A.run}"] = dict(model=C["model"], layers=C["layers"], views=C["views"], peds=peds, n=len(jobs),
                        sha256=hashlib.sha256(jl.encode()).hexdigest(), samples_file=os.path.basename(C["samples"]),
                        samples_sha256=ssha, user=A.user, cap_h=C["cap"])
json.dump(M, open(man_p, "w"), indent=1)
print(A.run, {k: v for k, v in M[f"S0_{A.run}"].items() if k != "peds"})

b64 = base64.b64encode(gzip.compress(jl.encode())).decode()
sor = open(os.path.join(SOR, "src", "sor_score.py"), encoding="utf-8").read()
cfg = (f'RUN_TAG = "S0_{A.run}"\nMODEL_ID = "{C["model"][0]}"\nMODEL_REV = "{C["model"][1]}"\nFAMILY = "qwen"\n'
       f'WIDTH = 672\nIVL_SIZE = 448\nSAMPLES_FILE = "{os.path.basename(C["samples"])}"\nSAMPLES_SHA256 = "{ssha}"\n'
       f'LAYERS = {C["layers"]}\nSMOKE = True\nMAX_SCORING_H = {C["cap"]}\nN_DET_TRACKS = {C["det"]}\n'
       f'JOBS_B64 = "{b64}"\n')
if A.run == "J3B":                                   # probe study, unchanged
    cells = [cfg, open(os.path.join(PILOT, "src", "pidvlm.py"), encoding="utf-8").read(),
             "import torch, time, os, json\n" + sor[sor.index("def load_model(dev):"):sor.index("def worker(k):")],
             open(C["kernel"], encoding="utf-8").read()]
else:
    pk = open(os.path.join(PROBE, "src", "probe_kernel.py"), encoding="utf-8").read()
    hooks = pk[pk.index("class Grab:"):pk.index("def run_pass_safe(")]
    # CB-04: with the model split over two GPUs, decoder layers on cuda:1 receive hidden states on cuda:1 while the
    # video-token index lives on cuda:0; move the index to the layer's device (read-only, values unchanged)
    assert hooks.count('h[self.cur["pos"]]') == 1
    hooks = hooks.replace('h[self.cur["pos"]]', 'h[self.cur["pos"].to(h.device)]')
    cells = [cfg, open(os.path.join(PILOT, "src", "pidvlm.py"), encoding="utf-8").read(),
             "import torch, time, os, json\n" + sor[sor.index("def tok_of(proc):"):sor.index("def worker(k):")],
             open(C["kernel"], encoding="utf-8").read()]
    k = cells[3]
    cut = k.index("grab = Grab(model)")                # the hook code must exist before Grab(model) is called
    cells[3] = k[:cut] + "import numpy as np\n" + hooks + "\n" + k[cut:]


def code(src):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": src.splitlines(keepends=True)}


slug = f"pid-vlm-cbh-s0-{A.run.lower()}"
nb = {"nbformat": 4, "nbformat_minor": 5,
      "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                   "language_info": {"name": "python"}},
      "cells": [code(c) for c in cells]}
kdir = os.path.join(HERE, "kernels", f"{slug}-{A.user}")
os.makedirs(kdir, exist_ok=True)
json.dump(nb, open(os.path.join(kdir, f"{slug}.ipynb"), "w", encoding="utf-8"), indent=1)
meta = {"id": f"{A.user}/{slug}", "title": slug, "code_file": f"{slug}.ipynb", "language": "python",
        "kernel_type": "notebook", "is_private": True, "enable_gpu": True, "enable_internet": True,
        "dataset_sources": [], "kernel_sources": [f"{A.user}/{s}" for s in C["sources"]],
        "competition_sources": [], "model_sources": [], "machine_shape": "NvidiaTeslaT4"}
json.dump(meta, open(os.path.join(kdir, "kernel-metadata.json"), "w"), indent=1)
print("wrote", kdir)
if A.push:
    subprocess.run([sys.executable, "-m", "kaggle", "kernels", "push", "-p", kdir, "--accelerator", "NvidiaTeslaT4"],
                   check=True)
