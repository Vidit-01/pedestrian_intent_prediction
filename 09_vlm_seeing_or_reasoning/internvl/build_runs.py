"""Build InternVL3 production notebooks (PIE val/test, A1, JAAD). Scorer = internvl/src/ivl_run_kernel.py.
Usage: python internvl/build_runs.py --model 8B|2B --run TD3a --user rushabh26 [--part 1/2] [--cap H]
                                     [--keys missing_keys.json --tag X] [--push]
Runs that need no frozen view (job files are model-independent; all candidate views are scored):
  VD3    PIE val perception, all views           seeing_or_reasoning/jobs/jobs_D3.jsonl
  VCR0   PIE val R2 + cue flips (text) + R0 C1/C2 jobs_C.jsonl + jobs_R0_val.jsonl
  TD3a/b/c  PIE test perception, all views       jobs_D3_test_{a,b,c}.jsonl
  TC     PIE test R2 + cue flips (text)          jobs_C_test.jsonl
  TR0A1  PIE test R0 C1/C2 + A1 PT-walk/PT-stand jobs_R0_test.jsonl + the C2 jobs with the walk-pilot sentence
  JP     JAAD test perception, all views         jaad/jobs/jobs_JP_test_{a,b}.jsonl
  JV     JAAD val (P/R0/R2) + test R0/R2/flips + phase-matched R0   jobs_JV_val + jobs_JR0R2_test + jobs_JPM_test
Runs after the freeze addendum (job files written from this model's frozen views):  --file <jsonl> with --run X
--part k/n keeps every n-th pedestrian (sorted) starting at k-1."""
import argparse, base64, gzip, hashlib, json, os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
PILOT = os.path.dirname(HERE)
SOR = os.path.join(PILOT, "seeing_or_reasoning")
SJ, JJ = os.path.join(SOR, "jobs"), os.path.join(PILOT, "jaad", "jobs")
MODELS = {"8B": dict(id="OpenGVLab/InternVL3-8B", rev="853e3a797a661694b1b8ece0cb72dc2b23e3dac9", ngpu=2, gpu0=10),
          "2B": dict(id="OpenGVLab/InternVL3-2B", rev="899155015275a9b7338c7f4677e19c784e0e5a21", ngpu=1, gpu0=0)}
DATA = {"val": ("samples_val_S1.jsonl", "c273fd6eecd60b6fa73c8c14650d2ca3ceed53900023fb06921ae0307cb141af",
                ["pid-vlm-pilot-data", "pid-vlm-sor-crops"]),
        "test": ("samples_test_S1.jsonl", "cb02d817eb8c5fd42a3b831ed8732ca8418551eb258c505ca604c8b0eb9e3619",
                 ["pid-vlm-pilot-data-test", "pid-vlm-sor-crops-test"]),
        "jaad": ("samples_jaad_all_S1.jsonl", "15227cd704bd0eaa56c586c510e8ca9dc67ed43e3b5d57cbf5e597345da9ef9a",
                 ["pid-vlm-jaad-data"])}
SENT = {"walk": "The pedestrian is walking.", "stand": "The pedestrian is standing still."}   # walk_t_main.py, verbatim
Q = "\nWill this pedestrian"


def load(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")]


def a1_jobs():
    out = []
    for j in load(os.path.join(SJ, "jobs_R0_test.jsonl")):
        if j["variant"] != "C2":
            continue
        assert j["text"].count(Q) == 1
        for w in ("walk", "stand"):
            out.append(dict(j, key=f"{j['ped']}|PT|{w}|full|{j['order']}", cond="PT", variant=w,
                            text=j["text"].replace(Q, "\n" + SENT[w] + Q, 1)))
    return out


RUNS = {"VD3": ("val", lambda: load(os.path.join(SJ, "jobs_D3.jsonl"))),
        "VCR0": ("val", lambda: load(os.path.join(SJ, "jobs_C.jsonl")) + load(os.path.join(SJ, "jobs_R0_val.jsonl"))),
        "TD3a": ("test", lambda: load(os.path.join(SJ, "jobs_D3_test_a.jsonl"))),
        "TD3b": ("test", lambda: load(os.path.join(SJ, "jobs_D3_test_b.jsonl"))),
        "TD3c": ("test", lambda: load(os.path.join(SJ, "jobs_D3_test_c.jsonl"))),
        "TC": ("test", lambda: load(os.path.join(SJ, "jobs_C_test.jsonl"))),
        "TR0A1": ("test", lambda: load(os.path.join(SJ, "jobs_R0_test.jsonl")) + a1_jobs()),
        "JP": ("jaad", lambda: load(os.path.join(JJ, "jobs_JP_test_a.jsonl")) + load(os.path.join(JJ, "jobs_JP_test_b.jsonl"))),
        "JV": ("jaad", lambda: sum((load(os.path.join(JJ, f)) for f in
                                    ("jobs_JV_val.jsonl", "jobs_JR0R2_test.jsonl", "jobs_JPM_test.jsonl")), []))}

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True, choices=list(MODELS))
ap.add_argument("--run", required=True)
ap.add_argument("--file", help="job file for post-freeze runs")
ap.add_argument("--data", choices=list(DATA), help="data family for --file runs")
ap.add_argument("--user", required=True)
ap.add_argument("--part", default="1/1")
ap.add_argument("--cap", type=float, default=10.5)
ap.add_argument("--keys")
ap.add_argument("--tag")
ap.add_argument("--push", action="store_true")
A = ap.parse_args()
M = MODELS[A.model]
if A.file:
    fam, jobs, src = A.data, load(A.file), [os.path.relpath(A.file, PILOT).replace("\\", "/")]
else:
    fam, fn = RUNS[A.run]
    jobs, src = fn(), A.run
k, n = map(int, A.part.split("/"))
if n > 1:
    peds = sorted({j["ped"] for j in jobs})
    keep = set(peds[k - 1::n])
    jobs = [j for j in jobs if j["ped"] in keep]
if A.keys:
    ks = set(json.load(open(A.keys)))
    jobs = [j for j in jobs if j["key"] in ks]
    assert len(jobs) == len(ks), "missing keys not all in the job set"
    assert A.tag, "--keys needs --tag"
TAG = A.tag or f"I{A.model[0]}_{A.run}" + (f"_p{k}of{n}" if n > 1 else "")
assert len({j["key"] for j in jobs}) == len(jobs), "duplicate keys"
jl = "".join(json.dumps(j) + "\n" for j in jobs)
os.makedirs(os.path.join(HERE, "jobs"), exist_ok=True)
man = os.path.join(HERE, "jobs", "manifest_runs.json")
MAN = json.load(open(man)) if os.path.exists(man) else {}
video = sum(j["kind"] == "video" for j in jobs)
MAN[TAG] = dict(model=M["id"], revision=M["rev"], source=src, part=A.part, data=fam, n=len(jobs), n_video=video,
                n_peds=len({j["ped"] for j in jobs}), sha256=hashlib.sha256(jl.encode()).hexdigest(), cap_h=A.cap,
                user=A.user)
json.dump(MAN, open(man, "w"), indent=1)
print(TAG, MAN[TAG])

sfile, ssha, dsets = DATA[fam]
needs_crops = any(j.get("view") in ("person", "scene") for j in jobs)
srcs = ([f"{A.user}/{dsets[0]}"] if video else []) + ([f"{A.user}/{d}" for d in dsets[1:]] if needs_crops else [])
sor = open(os.path.join(SOR, "src", "sor_score.py"), encoding="utf-8").read()
cfg = (f'RUN_TAG = "{TAG}"\nMODEL_ID = "{M["id"]}"\nMODEL_REV = "{M["rev"]}"\nFAMILY = "internvl"\n'
       f'WIDTH = 672\nIVL_SIZE = 448\nSAMPLES_FILE = "{sfile}"\nEXPECT_SAMPLES_SHA = "{ssha}"\n'
       f'N_GPU_MODEL = {M["ngpu"]}\nGPU0_LAYERS = {M["gpu0"]}\nEXPECT_IDS = [9454, 2753]\nDETERMINISM_N = 10\n'
       f'MAX_SCORING_H = {A.cap}\nJOBS_B64 = "{base64.b64encode(gzip.compress(jl.encode())).decode()}"\n')
script = "\n\n".join([cfg, open(os.path.join(PILOT, "src", "pidvlm.py"), encoding="utf-8").read(),
                      "import torch, time, os, json\n" + sor[sor.index("def tok_of(proc):"):sor.index("def worker(k):")],
                      open(os.path.join(HERE, "src", "ivl_run_kernel.py"), encoding="utf-8").read()])
compile(script, "ivl_run.py", "exec")
NW = 2 if M["ngpu"] == 1 else 1
driver = f'''import base64, glob, gzip, json, os, subprocess, sys, time
T0 = time.time()
SRC = "{base64.b64encode(gzip.compress(script.encode())).decode()}"
TAG, NW, OUT = "{TAG}", {NW}, "/kaggle/working"
TMP = "/kaggle/tmp"
try:
    os.makedirs(TMP + "/hf", exist_ok=True)
except OSError:
    TMP = "/tmp"; os.makedirs(TMP + "/hf", exist_ok=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==4.51.3", "accelerate==1.6.0"], check=True)
if subprocess.run([sys.executable, "-c", "import timm, einops"]).returncode:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "timm", "einops"], check=True)
open(TMP + "/ivl_run.py", "w").write(gzip.decompress(base64.b64decode(SRC)).decode())
env = dict(os.environ, HF_HOME=TMP + "/hf", CUBLAS_WORKSPACE_CONFIG=":4096:8", IVL_NWORK=str(NW), IVL_T0=str(T0))
subprocess.run([sys.executable, "-c", "from huggingface_hub import snapshot_download as s; "
                "s('{M["id"]}', revision='{M["rev"]}')"], env=env, check=True)
procs = []
for w in range(NW):
    e = dict(env, IVL_WORKER=str(w))
    if NW > 1:
        e["CUDA_VISIBLE_DEVICES"] = str(w)
    procs.append(subprocess.Popen([sys.executable, TMP + "/ivl_run.py"], env=e,
                                  stdout=open(f"{{OUT}}/stdout_w{{w}}.txt", "w"), stderr=subprocess.STDOUT))
while any(p.poll() is None for p in procs):
    time.sleep(60)
    for w in range(NW):
        L = open(f"{{OUT}}/stdout_w{{w}}.txt").read().splitlines()
        print(f"w{{w}}", L[-1] if L else "", flush=True)
rcs = [p.returncode for p in procs]
print("exit codes", rcs, flush=True)
for w in range(NW):
    print(f"---- w{{w}} tail", flush=True)
    print("\\n".join(open(f"{{OUT}}/stdout_w{{w}}.txt").read().splitlines()[-40:]), flush=True)
import pandas as pd
JOBS = [json.loads(l) for l in gzip.decompress(base64.b64decode(SRC)).decode().split("JOBS_B64 = \\"")[1:2]
        for l in gzip.decompress(base64.b64decode(l.split("\\"")[0])).decode().splitlines()]
recs = [json.loads(l) for f in sorted(glob.glob(f"{{OUT}}/scores_{{TAG}}_w*.jsonl")) for l in open(f)]
df = pd.DataFrame(recs)
if len(df) and "cues" in df:
    df["cues"] = df["cues"].map(json.dumps)
df.to_parquet(f"{{OUT}}/scores_{{TAG}}.parquet")
missing = sorted({{j["key"] for j in JOBS}} - set(df.key if len(df) else []))
json.dump(missing, open(f"{{OUT}}/missing_keys.json", "w"))
W = [json.load(open(f)) for f in sorted(glob.glob(f"{{OUT}}/worker_w*.json"))]
D = [json.load(open(f))["max_abs_diff"] for f in sorted(glob.glob(f"{{OUT}}/determinism_w*.json"))]
summ = dict(run=TAG, n_passes=len(df), expected=len(JOBS), n_missing=len(missing), exit_codes=rcs,
            stopped_by_time_guard=[w["stopped_by_time_guard"] for w in W], determinism_max_abs_ds=max(D) if D else None,
            kernel_hours=(time.time() - T0) / 3600, workers=W)
if len(df):
    summ.update(secs_mean=float(df.secs.mean()),
                secs_by_kind_view={{str(k): float(v) for k, v in df.groupby([df.kind, df["view"].astype(str)]).secs.mean().items()}},
                n_tok_mean=float(df.n_tok.mean()), n_nan=int(df.nan.sum()), n_retry=int(df.retry_fp32_vision.sum()),
                mass_median=float(df.mass.median()), mass_min=float(df.mass.min()),
                top_tokens=dict(df.top_tok.value_counts().head(8)), sd_s=float(df.s.std()),
                yes_rate=float((df.s > 0).mean()), gpus=dict(df.gpus.value_counts()))
json.dump(summ, open(f"{{OUT}}/summary.json", "w"), indent=1, default=int)
print(json.dumps({{k: v for k, v in summ.items() if k != "workers"}}, indent=1, default=int), flush=True)
print("ALL DONE" if not any(rcs) and not missing else "INCOMPLETE", flush=True)
'''
compile(driver, "driver", "exec")
nb = {"nbformat": 4, "nbformat_minor": 5,
      "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                   "language_info": {"name": "python"}},
      "cells": [{"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                 "source": driver.splitlines(keepends=True)}]}
slug = f"pid-vlm-ivl-{TAG.lower().replace('_', '-')}"
kdir = os.path.join(HERE, "kernels", f"{slug}-{A.user}")
os.makedirs(kdir, exist_ok=True)
json.dump(nb, open(os.path.join(kdir, f"{slug}.ipynb"), "w", encoding="utf-8"), indent=1)
open(os.path.join(kdir, "ivl_run.py.txt"), "w", encoding="utf-8").write(script)
meta = {"id": f"{A.user}/{slug}", "title": slug, "code_file": f"{slug}.ipynb", "language": "python",
        "kernel_type": "notebook", "is_private": True, "enable_gpu": True, "enable_internet": True,
        "dataset_sources": [], "kernel_sources": srcs,
        "competition_sources": [], "model_sources": [], "machine_shape": "NvidiaTeslaT4"}
json.dump(meta, open(os.path.join(kdir, "kernel-metadata.json"), "w"), indent=1)
print("wrote", kdir, "MB", round(os.path.getsize(os.path.join(kdir, f"{slug}.ipynb")) / 1e6, 2), "sources", srcs)
if A.push:
    subprocess.run([sys.executable, "-m", "kaggle", "kernels", "push", "-p", kdir, "--accelerator", "NvidiaTeslaT4"],
                   check=True)
