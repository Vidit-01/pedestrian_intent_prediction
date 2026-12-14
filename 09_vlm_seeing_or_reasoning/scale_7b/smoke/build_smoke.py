"""Build the Qwen2.5-VL-7B Kaggle smoke-test notebooks (sessions a and b; identical code, separate sessions).
Usage: python build_smoke.py [--push]
Tracks: PIE val, 5 crossers + 5 non-crossers, numpy default_rng(0) over the ped ids sorted within each class.
Jobs (frozen, unchanged text): perception on the frozen view per cue (jobs_D3.jsonl), R2 oracle sp1/sp0 (jobs_C.jsonl),
R0 C1/C2 (jobs_R0_val.jsonl), both answer orders. R4(a) prompts are built in-kernel from the 7B perception, by lookup
in a table of every cue combination rendered locally with the frozen prompts.text_prompt."""
import argparse, base64, gzip, hashlib, itertools, json, os, subprocess, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PILOT = os.path.dirname(os.path.dirname(HERE))
SOR = os.path.join(PILOT, "seeing_or_reasoning")
sys.path.insert(0, os.path.join(SOR, "src"))
from prompts import text_prompt  # noqa: E402

USER = "siddheshnadkarni"
MODEL_ID, MODEL_REV = "Qwen/Qwen2.5-VL-7B-Instruct", "cc594898137f460bfe9f0759e9844b3ce807cfb5"

ap = argparse.ArgumentParser()
ap.add_argument("--push", action="store_true")
A = ap.parse_args()

rows = [json.loads(l) for l in open(os.path.join(SOR, "outputs", "samples_all", "samples_val_S1.jsonl"))]
rng = np.random.default_rng(0)
pick = []
for lab in (1, 0):
    ids = sorted(r["ped"] for r in rows if r["label"] == lab)
    pick += sorted(rng.choice(ids, 5, replace=False).tolist())
R = {r["ped"]: r for r in rows}
best = json.load(open(os.path.join(SOR, "frozen.json")))["best_view"]

jobs = []
for j in map(json.loads, open(os.path.join(SOR, "jobs", "jobs_D3.jsonl"))):
    if j["ped"] in pick and j["view"] == best[j["cue"]]:
        jobs.append(j)
for j in map(json.loads, open(os.path.join(SOR, "jobs", "jobs_C.jsonl"))):
    if j["ped"] in pick and j["cond"] == "R2" and j["variant"] == "oracle":
        jobs.append(j)
for j in map(json.loads, open(os.path.join(SOR, "jobs", "jobs_R0_val.jsonl"))):
    if j["ped"] in pick:
        jobs.append(j)
r4 = {}
for pid in pick:
    for w, l, i, c in itertools.product((0, 1), (0, 1), (0, 1), (0, 1, 2)):
        for sp in (1, 0):
            for o in ("YN", "NY"):
                r4[f"{pid}|{w}{l}{i}{c}|sp{sp}|{o}"] = text_prompt(dict(walking=w, looking=l, intersection=i, control=c),
                                                                   bool(sp), o, R[pid]["v0"], R[pid]["v1"])
# check the R4 table against the frozen val D5 prompts for the same tracks
d5 = [j for j in map(json.loads, open(os.path.join(SOR, "jobs", "jobs_D5.jsonl"))) if j["ped"] in pick]
for j in d5:
    c = j["cues"]
    assert r4[f"{j['ped']}|{c['walking']}{c['looking']}{c['intersection']}{c['control']}|sp{int(j['speed'])}|{j['order']}"] == j["text"]
from collections import Counter  # noqa: E402
counts = dict(Counter(j["cond"] for j in jobs))
assert counts == {"P": 100, "R2": 40, "R0": 40}, counts

os.makedirs(os.path.join(HERE, "jobs"), exist_ok=True)
jl = "".join(json.dumps(j) + "\n" for j in jobs)
open(os.path.join(HERE, "jobs", "jobs_S7_smoke.jsonl"), "w", encoding="utf-8", newline="\n").write(jl)
json.dump(r4, open(os.path.join(HERE, "jobs", "r4_table.json"), "w"), indent=0)
json.dump(dict(tracks=pick, labels={p: R[p]["label"] for p in pick}, counts=counts, n_r4_table=len(r4),
               d5_texts_checked=len(d5), jobs_sha256=hashlib.sha256(jl.encode()).hexdigest()),
          open(os.path.join(HERE, "jobs", "smoke_manifest.json"), "w"), indent=1)
print("tracks", pick, counts, "R4 table", len(r4), "D5 texts checked", len(d5))

b64 = lambda s: base64.b64encode(gzip.compress(s.encode())).decode()
sor = open(os.path.join(SOR, "src", "sor_score.py"), encoding="utf-8").read()
fn = sor[sor.index("def tok_of(proc):"):sor.index("def worker(k):")]       # frozen scoring functions, verbatim


def code(src):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": src.splitlines(keepends=True)}


for sess in ("a", "b"):
    slug = f"pid-vlm-7b-smoke-{sess}"
    cfg = (f'SESSION = "{sess}"\nMODEL_ID = "{MODEL_ID}"\nMODEL_REV = "{MODEL_REV}"\nFAMILY = "qwen"\nWIDTH = 672\n'
           f'IVL_SIZE = 448\nTOP5_TRACKS = {json.dumps(pick[:2] + pick[5:6])}\n'
           f'JOBS_B64 = "{b64(jl)}"\nR4_B64 = "{b64(json.dumps(r4))}"\n')
    nb = {"nbformat": 4, "nbformat_minor": 5,
          "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                       "language_info": {"name": "python"}},
          "cells": [code(cfg), code(open(os.path.join(PILOT, "src", "pidvlm.py"), encoding="utf-8").read()),
                    code("import torch, time, os, json\n" + fn),
                    code(open(os.path.join(HERE, "smoke7b_kernel.py"), encoding="utf-8").read())]}
    kdir = os.path.join(HERE, "kernels", slug)
    os.makedirs(kdir, exist_ok=True)
    json.dump(nb, open(os.path.join(kdir, f"{slug}.ipynb"), "w", encoding="utf-8"), indent=1)
    meta = {"id": f"{USER}/{slug}", "title": slug, "code_file": f"{slug}.ipynb", "language": "python",
            "kernel_type": "notebook", "is_private": True, "enable_gpu": True, "enable_internet": True,
            "dataset_sources": [], "kernel_sources": [f"{USER}/pid-vlm-pilot-data", f"{USER}/pid-vlm-sor-crops"],
            "competition_sources": [], "model_sources": [], "machine_shape": "NvidiaTeslaT4"}
    json.dump(meta, open(os.path.join(kdir, "kernel-metadata.json"), "w"), indent=1)
    print("wrote", kdir)
    if A.push:
        subprocess.run([sys.executable, "-m", "kaggle", "kernels", "push", "-p", kdir, "--accelerator", "NvidiaTeslaT4"],
                       check=True)
