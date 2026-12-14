"""Stage 1 val extension (user decision 10 Dec, item 3): prepare dataset siddheshnadkarni242/walk-pilot-s1v and the
kernel siddheshnadkarni242/walk-pilot-s1v-run. Kernel = pilot src/pidvlm.py + header + the scorer/mask/hook section of
src/walk_s1_kernel.py (sliced unchanged) + src/walk_s1v_main.py. Reads no crossing label."""
import hashlib, json, os, shutil, sys
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
SOR = os.path.join(HERE, "..", "seeing_or_reasoning")
sys.path.insert(0, os.path.join(SOR, "src"))
from prompts import r0_jobs  # noqa: E402
USER, SLUG, DSN = "siddheshnadkarni242", "walk-pilot-s1v-run", "walk-pilot-s1v"

jobs = [j for j in r0_jobs(os.path.join(SOR, "outputs", "samples_all", "samples_val_S1.jsonl")) if j["variant"] == "C2"]
frozen = {json.loads(l)["key"]: json.loads(l)["text"] for l in open(os.path.join(SOR, "jobs", "jobs_R0_val.jsonl"))}
assert len(jobs) == 478 and all(frozen[j["key"]] == j["text"] for j in jobs)
with open(os.path.join(HERE, "jobs", "jobs_R0C2_val.jsonl"), "w") as f:
    for j in jobs:
        f.write(json.dumps(j) + "\n")
r0v = pd.read_parquet(os.path.join(SOR, "outputs", "r0v", "scores_R0V_qwen.parquet"))
r0v = r0v[r0v.variant == "C2"]
cached = {k: float(s) for k, s in zip(r0v.key, r0v.s)}
assert all(j["key"] in cached for j in jobs)
json.dump({j["key"]: cached[j["key"]] for j in jobs}, open(os.path.join(HERE, "data", "r0v_cached_c2_all.json"), "w"), indent=1)
EDGES = json.load(open(os.path.join(SOR, "frozen.json")))["tercile_edges_px"]
cv = pd.read_csv(os.path.join(SOR, "cues_val.csv"), usecols=["track_id", "clip", "box_h_last"])
json.dump(dict(zip(cv.track_id, np.digitize(cv.box_h_last, EDGES).astype(int).tolist())),
          open(os.path.join(HERE, "data", "tercile_val.json"), "w"), indent=1)

DS = os.path.join(HERE, "kaggle_ds_v")
os.makedirs(DS, exist_ok=True)
for p in ["jobs/jobs_R0C2_val.jsonl", "data/r0v_cached_c2_all.json", "data/tercile_val.json"]:
    shutil.copy(os.path.join(HERE, p), os.path.join(DS, os.path.basename(p)))
shutil.copy(os.path.join(SOR, "outputs", "samples_all", "samples_val_S1.jsonl"), os.path.join(DS, "samples_val_S1.jsonl"))
if not os.path.exists(os.path.join(DS, "frames.tar")):
    shutil.copy(os.path.join(HERE, "_dl_val", "pie_val", "frames.tar"), os.path.join(DS, "frames.tar"))
json.dump(dict(title=DSN, id=f"{USER}/{DSN}", licenses=[{"name": "other"}]), open(os.path.join(DS, "dataset-metadata.json"), "w"))
sha = {f: hashlib.sha256(open(os.path.join(DS, f), "rb").read()).hexdigest() for f in sorted(os.listdir(DS)) if f != "dataset-metadata.json"}
json.dump(sha, open(os.path.join(HERE, "data", "s1v_dataset_sha256.json"), "w"), indent=1)

src = open(os.path.join(HERE, "src", "walk_s1_kernel.py"), encoding="utf-8").read().splitlines(True)
i0 = next(i for i, l in enumerate(src) if l.startswith("# ------------------------------------------------------------------ frozen scorer pieces"))
i1 = next(i for i, l in enumerate(src) if l.startswith("def frames_tr("))
v0 = next(i for i, l in enumerate(src) if l.startswith("def vec("))
header = "".join(src[:next(i for i, l in enumerate(src) if l.startswith("DS = os.path.dirname"))])   # imports, constants, say/find/jl
header += 'NGPU = len(subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout.strip().splitlines())\n'
body = header + "".join(src[i0:i1]) + "".join(src[v0:v0 + 3]) + "\n" + open(os.path.join(HERE, "src", "walk_s1v_main.py"), encoding="utf-8").read()
code = lambda s: {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.splitlines(True)}
nb = {"nbformat": 4, "nbformat_minor": 5, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
      "language_info": {"name": "python"}},
      "cells": [{"cell_type": "markdown", "metadata": {}, "source": ["# Walking-evidence pilot, Stage 1 val extension\n"]},
                code(open(os.path.join(HERE, "..", "src", "pidvlm.py"), encoding="utf-8").read()), code(body)]}
kd = os.path.join(HERE, "kernels", SLUG)
os.makedirs(kd, exist_ok=True)
json.dump(nb, open(os.path.join(kd, f"{SLUG}.ipynb"), "w", encoding="utf-8"), indent=1)
json.dump({"id": f"{USER}/{SLUG}", "title": SLUG, "code_file": f"{SLUG}.ipynb", "language": "python", "kernel_type": "notebook",
           "is_private": True, "enable_gpu": True, "enable_internet": True, "dataset_sources": [f"{USER}/{DSN}"],
           "kernel_sources": [], "competition_sources": [], "model_sources": [], "machine_shape": "NvidiaTeslaT4"},
          open(os.path.join(kd, "kernel-metadata.json"), "w"), indent=1)
open(os.path.join(kd, "_body.py"), "w", encoding="utf-8").write(open(os.path.join(HERE, "..", "src", "pidvlm.py"), encoding="utf-8").read() + "\n" + body)
print("ok", kd, sha)
