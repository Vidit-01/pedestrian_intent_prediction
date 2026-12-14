"""Build Qwen2.5-VL-7B PIE val notebooks for the rushabh26 Kaggle account (S7-12..).
Usage: python build_run7b.py --run V7_D3a [--user rushabh26|yashdave12] [--push]
Runs (frozen val job files, text unchanged):
  V7_D3a  perception jobs_D3.jsonl, first half of the sorted val ped ids  + all of jobs_C.jsonl (R2 + flips)
  V7_D3b  perception jobs_D3.jsonl, second half
  V7_D5   R4(a) on 7B perception: jobs/jobs_D5_7b.jsonl (written locally after D3, see S7 log)
  V7_R0V  R0 C1/C2 jobs_R0_val.jsonl
Jobs are embedded in the notebook (gzip + base64, as S7-08). Data: kernel outputs rushabh26/pid-vlm-pilot-data and
rushabh26/pid-vlm-sor-crops (rebuilt from the unchanged val scripts, checked against siddheshnadkarni's build)."""
import argparse, base64, gzip, hashlib, json, os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
PILOT = os.path.dirname(os.path.dirname(HERE))
SOR = os.path.join(PILOT, "seeing_or_reasoning")
MODEL_ID, MODEL_REV = "Qwen/Qwen2.5-VL-7B-Instruct", "cc594898137f460bfe9f0759e9844b3ce807cfb5"   # S7-01
CAP_H = {"V7_D3a": 4.6, "V7_D3b": 4.3, "V7_D5": 0.5, "V7_R0V": 2.8}                              # GPU quota guard

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True, choices=list(CAP_H))
ap.add_argument("--push", action="store_true")
ap.add_argument("--user", default="rushabh26")
A = ap.parse_args()
USER = A.user


def load(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")]


d3 = load(os.path.join(SOR, "jobs", "jobs_D3.jsonl"))
peds = sorted({j["ped"] for j in d3})
half = set(peds[:(len(peds) + 1) // 2])
if A.run == "V7_D3a":
    jobs = [j for j in d3 if j["ped"] in half] + load(os.path.join(SOR, "jobs", "jobs_C.jsonl"))
elif A.run == "V7_D3b":
    jobs = [j for j in d3 if j["ped"] not in half]
elif A.run == "V7_D5":
    jobs = load(os.path.join(HERE, "jobs", "jobs_D5_7b.jsonl"))
else:
    jobs = load(os.path.join(SOR, "jobs", "jobs_R0_val.jsonl"))
assert len({j["key"] for j in jobs}) == len(jobs)
jl = "".join(json.dumps(j) + "\n" for j in jobs)
os.makedirs(os.path.join(HERE, "jobs"), exist_ok=True)
man = os.path.join(HERE, "jobs", "manifest.json")
M = json.load(open(man)) if os.path.exists(man) else {}
M[A.run] = dict(n=len(jobs), n_peds=len({j["ped"] for j in jobs}), sha256=hashlib.sha256(jl.encode()).hexdigest(),
                cap_h=CAP_H[A.run])
json.dump(M, open(man, "w"), indent=1)
print(A.run, M[A.run])

b64 = base64.b64encode(gzip.compress(jl.encode())).decode()
sor = open(os.path.join(SOR, "src", "sor_score.py"), encoding="utf-8").read()
fn = sor[sor.index("def tok_of(proc):"):sor.index("def worker(k):")]       # frozen scoring functions, verbatim
cfg = (f'RUN_TAG = "{A.run}"\nMODEL_ID = "{MODEL_ID}"\nMODEL_REV = "{MODEL_REV}"\nFAMILY = "qwen"\nWIDTH = 672\n'
       f'IVL_SIZE = 448\nDETERMINISM_N = 10\nMAX_SCORING_H = {CAP_H[A.run]}\nJOBS_B64 = "{b64}"\n')


def code(src):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": src.splitlines(keepends=True)}


slug = f"pid-vlm-7b-{A.run.lower().replace('_', '-')}"
nb = {"nbformat": 4, "nbformat_minor": 5,
      "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                   "language_info": {"name": "python"}},
      "cells": [code(cfg), code(open(os.path.join(PILOT, "src", "pidvlm.py"), encoding="utf-8").read()),
                code("import torch, time, os, json\n" + fn),
                code(open(os.path.join(HERE, "run7b_kernel.py"), encoding="utf-8").read())]}
kdir = os.path.join(HERE, "kernels", slug if USER == "rushabh26" else f"{slug}-{USER}")
os.makedirs(kdir, exist_ok=True)
json.dump(nb, open(os.path.join(kdir, f"{slug}.ipynb"), "w", encoding="utf-8"), indent=1)
video = any(j["kind"] == "video" for j in jobs)
crops = any(j.get("view") in ("person", "scene") for j in jobs)
meta = {"id": f"{USER}/{slug}", "title": slug, "code_file": f"{slug}.ipynb", "language": "python",
        "kernel_type": "notebook", "is_private": True, "enable_gpu": True, "enable_internet": True,
        "dataset_sources": [],
        "kernel_sources": ([f"{USER}/pid-vlm-pilot-data"] if video else []) + ([f"{USER}/pid-vlm-sor-crops"] if crops else []),
        "competition_sources": [], "model_sources": [], "machine_shape": "NvidiaTeslaT4"}
json.dump(meta, open(os.path.join(kdir, "kernel-metadata.json"), "w"), indent=1)
print("wrote", kdir, "notebook MB", round(os.path.getsize(os.path.join(kdir, f"{slug}.ipynb")) / 1e6, 2))
if A.push:
    subprocess.run([sys.executable, "-m", "kaggle", "kernels", "push", "-p", kdir, "--accelerator", "NvidiaTeslaT4"],
                   check=True)
