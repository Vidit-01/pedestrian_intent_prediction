"""InternVL Stage 0 smoke (AGENT_PROMPT.md): 10 PIE val tracks (the CBH Stage 0 tracks), per track
  P   perception, every cue x every candidate view x both orders (frozen jobs_D3.jsonl)       20 video
  R0  C1, C2 x both orders (frozen jobs_R0_val.jsonl)                                           4 video
  PT  A1 walking sentence: R0-C2 text + "The pedestrian is walking." / "... standing still."    4 video
      (inserted before "\nWill this pedestrian", as walk_pilot/src/walk_t_main.py)
  R2  oracle + cue-flip variants (frozen jobs_C.jsonl)                                         24 text
  R4  R4(a) text with the 3B's perceived cues (frozen jobs_D5.jsonl) - text-path check only     4 text
Determinism subset (det=True), first 5 tracks: P walking/signal full, R0, R2 oracle sp1, R4 = 12 passes per track.
Usage: python internvl/build_stage0.py --model 8B|2B --user yashdave12 [--push]"""
import argparse, base64, gzip, hashlib, json, os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
PILOT = os.path.dirname(HERE)
SOR = os.path.join(PILOT, "seeing_or_reasoning")
SAMPLES = os.path.join(SOR, "outputs", "samples_all", "samples_val_S1.jsonl")
MODELS = {"8B": dict(id="OpenGVLab/InternVL3-8B", rev="853e3a797a661694b1b8ece0cb72dc2b23e3dac9", ngpu=2, gpu0=10, cap=2.5),
          "2B": dict(id="OpenGVLab/InternVL3-2B", rev="899155015275a9b7338c7f4677e19c784e0e5a21", ngpu=1, gpu0=0, cap=1.5)}
PEDS = ['5_1_1739', '5_1_1746', '6_1_1754', '6_2_1779', '6_2_1804', '6_3_1815', '6_5_1864', '6_7_1895', '6_9_1943',
        '6_9_1944']                                       # = cbh/jobs/jobs_S0_P7B.jsonl (seed-0 draw from PIE val)
Q = "\nWill this pedestrian"
SENT = {"walk": "The pedestrian is walking.", "stand": "The pedestrian is standing still."}

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True, choices=list(MODELS))
ap.add_argument("--user", default="yashdave12")
ap.add_argument("--push", action="store_true")
A = ap.parse_args()
M = MODELS[A.model]


def load(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")]


P = set(PEDS)
det_peds = set(sorted(PEDS)[:5])
jobs = []
for j in load(os.path.join(SOR, "jobs", "jobs_D3.jsonl")):
    if j["ped"] in P:
        jobs.append(dict(j, jtype=f"P-{j['view']}", det=j["cue"] in ("walking", "signal") and j["view"] == "full"))
for j in load(os.path.join(SOR, "jobs", "jobs_R0_val.jsonl")):
    if j["ped"] in P:
        jobs.append(dict(j, jtype=f"R0-{j['variant']}", det=True))
        if j["variant"] == "C2":
            assert j["text"].count(Q) == 1
            for w in ("walk", "stand"):
                jobs.append(dict(j, key=f"{j['ped']}|PT|{w}|full|{j['order']}", cond="PT", variant=w, jtype=f"PT-{w}",
                                 det=False, text=j["text"].replace(Q, "\n" + SENT[w] + Q, 1)))
for j in load(os.path.join(SOR, "jobs", "jobs_C.jsonl")):
    if j["ped"] in P:
        jobs.append(dict(j, jtype="R2", det=j["variant"] == "oracle" and j["speed"]))
for j in load(os.path.join(SOR, "jobs", "jobs_D5.jsonl")):
    if j["ped"] in P:
        jobs.append(dict(j, jtype="R4", det=True))
for j in jobs:
    j["det"] = bool(j["det"] and j["ped"] in det_peds)
assert len({j["key"] for j in jobs}) == len(jobs) == 560 and len({j["ped"] for j in jobs}) == 10, len(jobs)

jl = "".join(json.dumps(j) + "\n" for j in jobs)
os.makedirs(os.path.join(HERE, "jobs"), exist_ok=True)
open(os.path.join(HERE, "jobs", f"jobs_S0_{A.model}.jsonl"), "w", encoding="utf-8").write(jl)
ssha = hashlib.sha256(open(SAMPLES, "rb").read()).hexdigest()
man = os.path.join(HERE, "jobs", "manifest.json")
MAN = json.load(open(man)) if os.path.exists(man) else {}
MAN[f"S0_{A.model}"] = dict(model=M["id"], revision=M["rev"], n=len(jobs), n_det=sum(j["det"] for j in jobs),
                            sha256=hashlib.sha256(jl.encode()).hexdigest(), samples_file="samples_val_S1.jsonl",
                            samples_sha256=ssha, user=A.user, cap_h=M["cap"])
json.dump(MAN, open(man, "w"), indent=1)
print(MAN[f"S0_{A.model}"])

sor = open(os.path.join(SOR, "src", "sor_score.py"), encoding="utf-8").read()
cfg = (f'RUN_TAG = "S0_IVL{A.model}"\nMODEL_ID = "{M["id"]}"\nMODEL_REV = "{M["rev"]}"\nFAMILY = "internvl"\n'
       f'WIDTH = 672\nIVL_SIZE = 448\nSAMPLES_FILE = "samples_val_S1.jsonl"\nSAMPLES_SHA256 = "{ssha}"\n'
       f'N_GPU_MODEL = {M["ngpu"]}\nGPU0_LAYERS = {M["gpu0"]}\nN_DET_TRACKS = 5\nMAX_SCORING_H = {M["cap"]}\n'
       f'JOBS_B64 = "{base64.b64encode(gzip.compress(jl.encode())).decode()}"\n')
script = "\n\n".join([cfg, open(os.path.join(PILOT, "src", "pidvlm.py"), encoding="utf-8").read(),
                      "import torch, time, os, json\n" + sor[sor.index("def tok_of(proc):"):sor.index("def worker(k):")],
                      open(os.path.join(HERE, "src", "ivl_kernel.py"), encoding="utf-8").read()])
compile(script, "ivl_run.py", "exec")
src_b64 = base64.b64encode(gzip.compress(script.encode())).decode()
driver = f'''import base64, gzip, json, os, subprocess, sys
SRC = "{src_b64}"
TMP = "/kaggle/tmp"
try:
    os.makedirs(TMP + "/hf", exist_ok=True)
except OSError:
    TMP = "/tmp"; os.makedirs(TMP + "/hf", exist_ok=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==4.51.3", "accelerate==1.6.0"], check=True)
if subprocess.run([sys.executable, "-c", "import timm, einops"]).returncode:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "timm", "einops"], check=True)
open(TMP + "/ivl_run.py", "w").write(gzip.decompress(base64.b64decode(SRC)).decode())
env = dict(os.environ, HF_HOME=TMP + "/hf", CUBLAS_WORKSPACE_CONFIG=":4096:8")
for mode in ("main", "fresh"):
    env["IVL_MODE"] = mode
    p = subprocess.Popen([sys.executable, TMP + "/ivl_run.py"], env=env, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True)
    for line in p.stdout:
        print(line, end="", flush=True)
    rc = p.wait()
    print(mode, "exit code", rc, flush=True)
    if rc:
        raise SystemExit(f"{{mode}} failed")
a = {{json.loads(l)["key"]: json.loads(l)["s"] for l in open("/kaggle/working/scores_main.jsonl")}}
b = {{json.loads(l)["key"]: json.loads(l)["s"] for l in open("/kaggle/working/scores_fresh.jsonl")}}
d = {{k: abs(a[k] - b[k]) for k in b if k in a}}
json.dump(dict(n=len(d), max_abs_ds=max(d.values()), worst=sorted(d.items(), key=lambda x: -x[1])[:5]),
          open("/kaggle/working/det_fresh_session.json", "w"), indent=1)
print("fresh-process determinism max |ds| =", max(d.values()), "over", len(d), flush=True)
print("ALL DONE")
'''
nb = {"nbformat": 4, "nbformat_minor": 5,
      "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                   "language_info": {"name": "python"}},
      "cells": [{"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                 "source": driver.splitlines(keepends=True)}]}
slug = f"pid-vlm-ivl-s0-{A.model.lower()}"
kdir = os.path.join(HERE, "kernels", f"{slug}-{A.user}")
os.makedirs(kdir, exist_ok=True)
json.dump(nb, open(os.path.join(kdir, f"{slug}.ipynb"), "w", encoding="utf-8"), indent=1)
open(os.path.join(kdir, "ivl_run.py.txt"), "w", encoding="utf-8").write(script)       # local copy for review
meta = {"id": f"{A.user}/{slug}", "title": slug, "code_file": f"{slug}.ipynb", "language": "python",
        "kernel_type": "notebook", "is_private": True, "enable_gpu": True, "enable_internet": True,
        "dataset_sources": [], "kernel_sources": [f"{A.user}/pid-vlm-pilot-data", f"{A.user}/pid-vlm-sor-crops"],
        "competition_sources": [], "model_sources": [], "machine_shape": "NvidiaTeslaT4"}
json.dump(meta, open(os.path.join(kdir, "kernel-metadata.json"), "w"), indent=1)
print("wrote", kdir)
if A.push:
    subprocess.run([sys.executable, "-m", "kaggle", "kernels", "push", "-p", kdir, "--accelerator", "NvidiaTeslaT4"],
                   check=True)
