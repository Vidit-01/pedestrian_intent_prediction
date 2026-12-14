"""Build the extraction kernels for the matched window-timing audit (Qwen2.5-VL-7B, InternVL3-2B, InternVL3-8B).
  python matched_timing_audit/extract/build_extract.py --model Q7B|I2B|I8B --part A|B --user <account> [--smoke] [--push]
Part A = PIE train (843 tracks). Part B = PIE val (239) + standard test (694) + phase-matched PM windows (494 re-sampled + 10 anchors).
Jobs per track: walking pass on the 'person' view, signal pass on the 'scene' view (YN), i.e. exactly the two passes the Qwen-3B audit
cache uses. Frozen code: prompts.py perception_prompt, sor_score.py tok_of..set_determinism verbatim, probe hooks (Qwen) verbatim."""
import argparse, base64, gzip, hashlib, json, os, subprocess, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); MT = os.path.dirname(HERE); PILOT = os.path.dirname(MT)
SOR = os.path.join(PILOT, "seeing_or_reasoning"); PROBE = os.path.join(PILOT, "probe")
sys.path.insert(0, os.path.join(SOR, "src"))
from prompts import perception_prompt  # noqa: E402

L7 = [3, 7, 11, 14, 18, 21, 25, 28]            # = round(L*28/36) for the 3B probe layers [4,9,14,18,23,27,32,36] (CBH CB-02)
MODELS = {
    "Q7B": dict(id="Qwen/Qwen2.5-VL-7B-Instruct", rev="cc594898137f460bfe9f0759e9844b3ce807cfb5", family="qwen", ngpu=2, gpu0=0),
    "I2B": dict(id="OpenGVLab/InternVL3-2B", rev="899155015275a9b7338c7f4677e19c784e0e5a21", family="internvl", ngpu=1, gpu0=0),
    "I8B": dict(id="OpenGVLab/InternVL3-8B", rev="853e3a797a661694b1b8ece0cb72dc2b23e3dac9", family="internvl", ngpu=2, gpu0=10),
}
SA = os.path.join(SOR, "outputs", "samples_all")
PM = os.path.join(PILOT, "scr", "outputs", "pm")
SPL = {"train": dict(file=os.path.join(SA, "samples_train_S1.jsonl"), data="pid-vlm-pilot-data-train", crops="pid-vlm-sor-crops-train"),
       "val": dict(file=os.path.join(SA, "samples_val_S1.jsonl"), data="pid-vlm-pilot-data", crops="pid-vlm-sor-crops"),
       "test": dict(file=os.path.join(SA, "samples_test_S1.jsonl"), data="pid-vlm-pilot-data-test", crops="pid-vlm-sor-crops-test"),
       "pm": dict(file=os.path.join(PM, "samples_test_PM.jsonl"), data="pid-vlm-scr-pm-data", crops="pid-vlm-scr-pm-data")}
PARTS = {"A": ["train"], "B": ["val", "test", "pm"]}
PASSES = [("walking", "person"), ("signal", "scene")]
CAP_H = 10.5

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True, choices=list(MODELS)); ap.add_argument("--part", required=True, choices=list(PARTS))
ap.add_argument("--user", required=True); ap.add_argument("--smoke", action="store_true"); ap.add_argument("--push", action="store_true")
A = ap.parse_args(); M = MODELS[A.model]

jobs, splits_cfg, counts = [], {}, {}
anchors = set(json.load(open(os.path.join(PM, "manifest_PM.json")))["anchors"])
for sp in PARTS[A.part]:
    c = SPL[sp]
    peds = sorted(json.loads(l)["ped"] for l in open(c["file"]))
    if A.smoke:
        peds = peds[:6]
    rng = np.random.default_rng(1)
    chk = set(rng.choice(peds, min(20, len(peds)), replace=False).tolist()) | (anchors if sp == "pm" else set())
    if A.smoke:
        chk = set(peds)
    for p in peds:
        for cue, view in PASSES:
            jobs.append(dict(key=f"{p}|PR|{cue}|{view}|YN", ped=p, split=sp, cond="PR", cue=cue, view=view, order="YN", kind="video",
                             store_vis=True, check=p in chk, text=perception_prompt(cue, "YN")))
    counts[sp] = len(peds)
    splits_cfg[sp] = dict(samples_file=os.path.basename(c["file"]), sha256=hashlib.sha256(open(c["file"], "rb").read()).hexdigest(),
                          data=c["data"], crops=c["crops"])
jl = "".join(json.dumps(j) + "\n" for j in jobs)
tag = f"MT_{A.model}_{A.part}" + ("_SMOKE" if A.smoke else "")
man_p = os.path.join(HERE, "jobs_manifest.json")
MAN = json.load(open(man_p)) if os.path.exists(man_p) else {}
MAN[tag] = dict(model=M["id"], revision=M["rev"], layers=L7, n_jobs=len(jobs), tracks=counts, jobs_sha256=hashlib.sha256(jl.encode()).hexdigest(),
                splits=splits_cfg, user=A.user, cap_h=CAP_H)
json.dump(MAN, open(man_p, "w"), indent=1); print(tag, MAN[tag])

sor = open(os.path.join(SOR, "src", "sor_score.py"), encoding="utf-8").read()
pk = open(os.path.join(PROBE, "src", "probe_kernel.py"), encoding="utf-8").read()
tail = pk[pk.index("def feats_of("):pk.index("def save_shard(")]          # feats_of, nonfinite, run_pass, run_pass_safe (verbatim)
if M["family"] == "qwen":
    hooks = pk[pk.index("class Grab:"):pk.index("def feats_of(")]
    assert hooks.count('h[self.cur["pos"]]') == 1
    hooks = hooks.replace('h[self.cur["pos"]]', 'h[self.cur["pos"].to(h.device)]')      # CB-04, read-only
else:
    hooks = open(os.path.join(HERE, "ivl_hooks.py"), encoding="utf-8").read()
kern = open(os.path.join(HERE, "mt_extract_kernel.py"), encoding="utf-8").read().replace("# @@HOOKS@@", "import numpy as np\n" + hooks + "\n" + tail)
cfg = (f'RUN_TAG = "{tag}"\nMODEL_ID = "{M["id"]}"\nMODEL_REV = "{M["rev"]}"\nFAMILY = "{M["family"]}"\nWIDTH = 672\nIVL_SIZE = 448\n'
       f'LAYERS = {L7}\nSMOKE = {A.smoke}\nMAX_SCORING_H = {CAP_H}\nN_DET_TRACKS = {2 if A.smoke else 3}\n'
       f'N_GPU_MODEL = {M["ngpu"]}\nGPU0_LAYERS = {M["gpu0"]}\nMT_SPLITS = {json.dumps(splits_cfg)}\n'
       f'JOBS_B64 = "{base64.b64encode(gzip.compress(jl.encode())).decode()}"\n')
script = "\n\n".join([cfg, open(os.path.join(PILOT, "src", "pidvlm.py"), encoding="utf-8").read(),
                      "import torch, time, os, json\n" + sor[sor.index("def tok_of(proc):"):sor.index("def worker(k):")], kern])
compile(script, "mt_run.py", "exec")
src_b64 = base64.b64encode(gzip.compress(script.encode())).decode()
driver = f'''import base64, gzip, os, subprocess, sys
SRC = "{src_b64}"
TMP = "/tmp"
os.makedirs(TMP + "/hf", exist_ok=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==4.51.3", "accelerate==1.6.0"], check=True)
if subprocess.run([sys.executable, "-c", "import timm, einops"]).returncode:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "timm", "einops"], check=True)
open(TMP + "/mt_run.py", "w").write(gzip.decompress(base64.b64decode(SRC)).decode())
env = dict(os.environ, HF_HOME=TMP + "/hf", CUBLAS_WORKSPACE_CONFIG=":4096:8")
p = subprocess.Popen([sys.executable, TMP + "/mt_run.py"], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
for line in p.stdout:
    print(line, end="", flush=True)
rc = p.wait()
print("exit code", rc, flush=True)
if rc:
    raise SystemExit("extraction failed")
'''
nb = {"nbformat": 4, "nbformat_minor": 5, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
      "language_info": {"name": "python"}},
      "cells": [{"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": driver.splitlines(keepends=True)}]}
slug = "pid-vlm-mt-" + A.model.lower() + "-" + A.part.lower() + ("-smoke" if A.smoke else "")
kdir = os.path.join(HERE, "kernels", f"{slug}-{A.user}"); os.makedirs(kdir, exist_ok=True)
json.dump(nb, open(os.path.join(kdir, f"{slug}.ipynb"), "w", encoding="utf-8"), indent=1)
open(os.path.join(kdir, "mt_run.py.txt"), "w", encoding="utf-8").write(script)
srcs = sorted({s for sp in PARTS[A.part] for s in (SPL[sp]["data"], SPL[sp]["crops"])})
meta = {"id": f"{A.user}/{slug}", "title": slug, "code_file": f"{slug}.ipynb", "language": "python", "kernel_type": "notebook",
        "is_private": True, "enable_gpu": True, "enable_internet": True, "dataset_sources": [], "kernel_sources": [f"{A.user}/{s}" for s in srcs],
        "competition_sources": [], "model_sources": [], "machine_shape": "NvidiaTeslaT4"}
json.dump(meta, open(os.path.join(kdir, "kernel-metadata.json"), "w"), indent=1)
print("wrote", kdir, "sources", srcs)
if A.push:
    subprocess.run([sys.executable, "-m", "kaggle", "kernels", "push", "-p", kdir, "--accelerator", "NvidiaTeslaT4"], check=True)
