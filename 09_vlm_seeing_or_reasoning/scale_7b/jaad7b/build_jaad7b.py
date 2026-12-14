"""Build Qwen2.5-VL-7B JAAD notebooks (S7-27). Same scorer as the 7B PIE runs (scale_7b/val_rushabh/run7b_kernel.py,
unchanged), SAMPLES_FILE = samples_jaad_all_S1.jsonl (S1 train/val/test + phase-matched test windows, one file, as the 3B
JX/JR4/JPM runs). Data: <user>/pid-vlm-jaad-data (frames.tar, crops.tar), rebuilt with the unchanged data notebook.
Usage: python build_jaad7b.py --run J7a --user sumeetnadkarni [--cap H] [--push]
  J7a   test perception half a (jaad/jobs/jobs_JP_test_a.jsonl) + 7B train perception, first half of sorted peds
  J7b   test perception half b + 7B train perception, second half
  J7c   val (jobs_JV_val) + test R0/R2/cue-flip (jobs_JR0R2_test) + phase-matched R0 (jobs_JPM_test)
  J7R4  R4 on 7B perception, test + val (jobs/jobs_J7R4_test.jsonl + jobs/jobs_J7R4_val.jsonl, built by jobs7b.py r4)"""
import argparse, base64, gzip, hashlib, json, os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
S7 = os.path.dirname(HERE)
PILOT = os.path.dirname(S7)
SOR = os.path.join(PILOT, "seeing_or_reasoning")
JJ = os.path.join(PILOT, "jaad", "jobs")
MJ = os.path.join(HERE, "jobs")
MODEL_ID, MODEL_REV = "Qwen/Qwen2.5-VL-7B-Instruct", "cc594898137f460bfe9f0759e9844b3ce807cfb5"   # S7-01
CAP_H = {"J7a": 9.0, "J7b": 9.0, "J7c": 8.0, "J7R4": 3.0}


def load(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")]


ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True, choices=list(CAP_H))
ap.add_argument("--user", required=True)
ap.add_argument("--cap", type=float)
ap.add_argument("--push", action="store_true")
A = ap.parse_args()
CAP = A.cap if A.cap is not None else CAP_H[A.run]

tr = load(os.path.join(MJ, "jobs_J7base_train.jsonl"))
peds = sorted({j["ped"] for j in tr})
half = set(peds[:len(peds) // 2])
if A.run == "J7a":
    src = ["jaad/jobs/jobs_JP_test_a.jsonl", "scale_7b/jaad7b/jobs/jobs_J7base_train.jsonl[first half]"]
    jobs = load(os.path.join(JJ, "jobs_JP_test_a.jsonl")) + [j for j in tr if j["ped"] in half]
elif A.run == "J7b":
    src = ["jaad/jobs/jobs_JP_test_b.jsonl", "scale_7b/jaad7b/jobs/jobs_J7base_train.jsonl[second half]"]
    jobs = load(os.path.join(JJ, "jobs_JP_test_b.jsonl")) + [j for j in tr if j["ped"] not in half]
elif A.run == "J7c":
    src = ["jaad/jobs/jobs_JV_val.jsonl", "jaad/jobs/jobs_JR0R2_test.jsonl", "jaad/jobs/jobs_JPM_test.jsonl"]
    jobs = sum((load(os.path.join(JJ, f)) for f in ("jobs_JV_val.jsonl", "jobs_JR0R2_test.jsonl", "jobs_JPM_test.jsonl")), [])
else:
    src = ["scale_7b/jaad7b/jobs/jobs_J7R4_test.jsonl", "scale_7b/jaad7b/jobs/jobs_J7R4_val.jsonl"]
    jobs = load(os.path.join(MJ, "jobs_J7R4_test.jsonl")) + load(os.path.join(MJ, "jobs_J7R4_val.jsonl"))
assert len({j["key"] for j in jobs}) == len(jobs), "duplicate keys"
jl = "".join(json.dumps(j) + "\n" for j in jobs)
man = os.path.join(MJ, "manifest.json")
M = json.load(open(man)) if os.path.exists(man) else {}
M[A.run] = dict(sources=src, n=len(jobs), n_peds=len({j["ped"] for j in jobs}),
                sha256=hashlib.sha256(jl.encode()).hexdigest(), cap_h=CAP, user=A.user)
json.dump(M, open(man, "w"), indent=1)
print(A.run, M[A.run])

b64 = base64.b64encode(gzip.compress(jl.encode())).decode()
sor = open(os.path.join(SOR, "src", "sor_score.py"), encoding="utf-8").read()
fn = sor[sor.index("def tok_of(proc):"):sor.index("def worker(k):")]       # frozen scoring functions, verbatim
cfg = (f'RUN_TAG = "{A.run}"\nMODEL_ID = "{MODEL_ID}"\nMODEL_REV = "{MODEL_REV}"\nFAMILY = "qwen"\nWIDTH = 672\n'
       f'IVL_SIZE = 448\nDETERMINISM_N = 10\nMAX_SCORING_H = {CAP}\nSAMPLES_FILE = "samples_jaad_all_S1.jsonl"\n'
       f'JOBS_B64 = "{b64}"\n')


def code(s):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.splitlines(keepends=True)}


slug = f"pid-vlm-7b-jaad-{A.run.lower()}"
nb = {"nbformat": 4, "nbformat_minor": 5,
      "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                   "language_info": {"name": "python"}},
      "cells": [code(cfg), code(open(os.path.join(PILOT, "src", "pidvlm.py"), encoding="utf-8").read()),
                code("import torch, time, os, json\n" + fn),
                code(open(os.path.join(S7, "val_rushabh", "run7b_kernel.py"), encoding="utf-8").read())]}
kdir = os.path.join(HERE, "kernels", f"{slug}-{A.user}")
os.makedirs(kdir, exist_ok=True)
json.dump(nb, open(os.path.join(kdir, f"{slug}.ipynb"), "w", encoding="utf-8"), indent=1)
video = any(j["kind"] == "video" for j in jobs)
meta = {"id": f"{A.user}/{slug}", "title": slug, "code_file": f"{slug}.ipynb", "language": "python",
        "kernel_type": "notebook", "is_private": True, "enable_gpu": True, "enable_internet": True,
        "dataset_sources": [], "kernel_sources": [f"{A.user}/pid-vlm-jaad-data"] if video else [],
        "competition_sources": [], "model_sources": [], "machine_shape": "NvidiaTeslaT4"}
json.dump(meta, open(os.path.join(kdir, "kernel-metadata.json"), "w"), indent=1)
print("wrote", kdir)
if A.push:
    subprocess.run([sys.executable, "-m", "kaggle", "kernels", "push", "-p", kdir, "--accelerator", "NvidiaTeslaT4"], check=True)
