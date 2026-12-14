"""Build Qwen2.5-VL-7B PIE TEST notebooks (S7-25). Run only after freeze_addendum_7b.md / frozen_7b.json are committed.
Usage: python build_test7b.py --run T7_D3a --user yashdave12 [--cap H] [--keys missing_keys.json --tag T7_R0r] [--push]
Runs (frozen test job files from seeing_or_reasoning/jobs, model-independent, the same ones the 3B test used):
  T7_D3a/b/c  perception jobs_D3_test_{a,b,c}.jsonl          (video, all views)
  T7_C        R2 + cue flips jobs_C_test.jsonl                (text only, no data inputs)
  T7_R0       R0 C1/C2 jobs_R0_test.jsonl                     (video, full view)
  T7_D5       R4(a) on 7B test perception: scale_7b/val_rushabh/study7b/jobs/jobs_D5_test.jsonl
              (written by the unchanged analysis.py perception --split test with frozen_7b.json)
--keys restricts a run to the keys in a missing_keys.json (remainder after a time-guard stop); give it a new --tag.
Kernel code = scale_7b/val_rushabh/run7b_kernel.py (unchanged) with SAMPLES_FILE = samples_test_S1.jsonl.
Data: <user>/pid-vlm-pilot-data-test and <user>/pid-vlm-sor-crops-test (yashdave12 rebuild verified exact, S7-17)."""
import argparse, base64, gzip, hashlib, json, os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
S7 = os.path.dirname(HERE)
PILOT = os.path.dirname(S7)
SOR = os.path.join(PILOT, "seeing_or_reasoning")
VAL = os.path.join(S7, "val_rushabh")
MODEL_ID, MODEL_REV = "Qwen/Qwen2.5-VL-7B-Instruct", "cc594898137f460bfe9f0759e9844b3ce807cfb5"   # S7-01
FILES = {"T7_D3a": os.path.join(SOR, "jobs", "jobs_D3_test_a.jsonl"),
         "T7_D3b": os.path.join(SOR, "jobs", "jobs_D3_test_b.jsonl"),
         "T7_D3c": os.path.join(SOR, "jobs", "jobs_D3_test_c.jsonl"),
         "T7_C": os.path.join(SOR, "jobs", "jobs_C_test.jsonl"),
         "T7_R0": os.path.join(SOR, "jobs", "jobs_R0_test.jsonl"),
         "T7_D5": os.path.join(VAL, "study7b", "jobs", "jobs_D5_test.jsonl")}
CAP_H = {"T7_D3a": 9.0, "T7_D3b": 9.0, "T7_D3c": 9.0, "T7_C": 2.6, "T7_R0": 8.0, "T7_D5": 1.2}   # GPU quota guard

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True, choices=list(FILES))
ap.add_argument("--user", required=True)
ap.add_argument("--cap", type=float)
ap.add_argument("--keys")
ap.add_argument("--tag")
ap.add_argument("--push", action="store_true")
A = ap.parse_args()
TAG = A.tag or A.run
CAP = A.cap if A.cap is not None else CAP_H[A.run]
assert not A.keys or A.tag, "--keys needs a new --tag"

jobs = [json.loads(l) for l in open(FILES[A.run], encoding="utf-8")]
if A.keys:
    keep = set(json.load(open(A.keys)))
    jobs = [j for j in jobs if j["key"] in keep]
    assert len(jobs) == len(keep), "missing keys not all in the job file"
assert len({j["key"] for j in jobs}) == len(jobs)
jl = "".join(json.dumps(j) + "\n" for j in jobs)
os.makedirs(os.path.join(HERE, "jobs"), exist_ok=True)
man = os.path.join(HERE, "jobs", "manifest.json")
M = json.load(open(man)) if os.path.exists(man) else {}
M[TAG] = dict(source=os.path.relpath(FILES[A.run], PILOT).replace("\\", "/"), n=len(jobs),
              n_peds=len({j["ped"] for j in jobs}), sha256=hashlib.sha256(jl.encode()).hexdigest(),
              source_sha256=hashlib.sha256(open(FILES[A.run], "rb").read()).hexdigest(), cap_h=CAP, user=A.user)
json.dump(M, open(man, "w"), indent=1)
print(TAG, M[TAG])

b64 = base64.b64encode(gzip.compress(jl.encode())).decode()
sor = open(os.path.join(SOR, "src", "sor_score.py"), encoding="utf-8").read()
fn = sor[sor.index("def tok_of(proc):"):sor.index("def worker(k):")]       # frozen scoring functions, verbatim
cfg = (f'RUN_TAG = "{TAG}"\nMODEL_ID = "{MODEL_ID}"\nMODEL_REV = "{MODEL_REV}"\nFAMILY = "qwen"\nWIDTH = 672\n'
       f'IVL_SIZE = 448\nDETERMINISM_N = 10\nMAX_SCORING_H = {CAP}\nSAMPLES_FILE = "samples_test_S1.jsonl"\n'
       f'JOBS_B64 = "{b64}"\n')


def code(src):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": src.splitlines(keepends=True)}


slug = f"pid-vlm-7b-{TAG.lower().replace('_', '-')}"
nb = {"nbformat": 4, "nbformat_minor": 5,
      "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                   "language_info": {"name": "python"}},
      "cells": [code(cfg), code(open(os.path.join(PILOT, "src", "pidvlm.py"), encoding="utf-8").read()),
                code("import torch, time, os, json\n" + fn),
                code(open(os.path.join(VAL, "run7b_kernel.py"), encoding="utf-8").read())]}
kdir = os.path.join(HERE, "kernels", f"{slug}-{A.user}")
os.makedirs(kdir, exist_ok=True)
json.dump(nb, open(os.path.join(kdir, f"{slug}.ipynb"), "w", encoding="utf-8"), indent=1)
video = any(j["kind"] == "video" for j in jobs)
crops = any(j.get("view") in ("person", "scene") for j in jobs)
meta = {"id": f"{A.user}/{slug}", "title": slug, "code_file": f"{slug}.ipynb", "language": "python",
        "kernel_type": "notebook", "is_private": True, "enable_gpu": True, "enable_internet": True,
        "dataset_sources": [],
        "kernel_sources": ([f"{A.user}/pid-vlm-pilot-data-test"] if video else [])
                          + ([f"{A.user}/pid-vlm-sor-crops-test"] if crops else []),
        "competition_sources": [], "model_sources": [], "machine_shape": "NvidiaTeslaT4"}
json.dump(meta, open(os.path.join(kdir, "kernel-metadata.json"), "w"), indent=1)
print("wrote", kdir, "notebook MB", round(os.path.getsize(os.path.join(kdir, f"{slug}.ipynb")) / 1e6, 2))
if A.push:
    subprocess.run([sys.executable, "-m", "kaggle", "kernels", "push", "-p", kdir, "--accelerator", "NvidiaTeslaT4"],
                   check=True)
