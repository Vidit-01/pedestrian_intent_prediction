"""Stage 4c (stage4bc_prereg.md): dataset siddheshnadkarni242/walk-pilot-test (PIE test R0-C2 jobs, samples, frames, track
list) and kernel walk-pilot-s4c-run: P0, PT-walk, PT-stand for all 694 test tracks, both orders. Reads no crossing label."""
import hashlib, json, os, shutil, sys
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); SOR = os.path.join(HERE, "..", "seeing_or_reasoning")
sys.path.insert(0, os.path.join(SOR, "src"))
from prompts import r0_jobs  # noqa: E402
USER, SLUG, DSN = "siddheshnadkarni242", "walk-pilot-s4c-run", "walk-pilot-test"
SAMP = os.path.join(SOR, "outputs", "samples_all", "samples_test_S1.jsonl")
jobs = [j for j in r0_jobs(SAMP) if j["variant"] == "C2"]
frozen = {json.loads(l)["key"]: json.loads(l)["text"] for l in open(os.path.join(SOR, "jobs", "jobs_R0_test.jsonl"))}
assert len(jobs) == 1388 and all(frozen[j["key"]] == j["text"] for j in jobs)
os.makedirs(os.path.join(HERE, "jobs"), exist_ok=True)
with open(os.path.join(HERE, "jobs", "jobs_R0C2_test.jsonl"), "w") as f:
    for j in jobs:
        f.write(json.dumps(j) + "\n")
ct = pd.read_csv(os.path.join(SOR, "cues_test.csv"), usecols=["track_id", "walking"])
assert len(ct) == 694 and set(ct.track_id) == {j["ped"] for j in jobs}
tracks = [dict(ped=t, walking=int(w), fold=-1, split="test") for t, w in sorted(zip(ct.track_id, ct.walking))]
DS = os.path.join(HERE, "kaggle_ds_test"); os.makedirs(DS, exist_ok=True)
json.dump(dict(n_tracks=694, tracks=tracks), open(os.path.join(DS, "t_tracks.json"), "w"))
shutil.copy(os.path.join(HERE, "jobs", "jobs_R0C2_test.jsonl"), DS); shutil.copy(SAMP, DS)
if not os.path.exists(os.path.join(DS, "frames.tar")):
    shutil.copy(os.path.join(SOR, "outputs", "test_data", "pie_test", "frames.tar"), os.path.join(DS, "frames.tar"))
json.dump(dict(title=DSN, id=f"{USER}/{DSN}", licenses=[{"name": "other"}]), open(os.path.join(DS, "dataset-metadata.json"), "w"))
sha = {f: hashlib.sha256(open(os.path.join(DS, f), "rb").read()).hexdigest() for f in sorted(os.listdir(DS)) if f != "dataset-metadata.json"}
json.dump(sha, open(os.path.join(HERE, "data", "test_dataset_sha256.json"), "w"), indent=1)

src = open(os.path.join(HERE, "src", "walk_s1_kernel.py"), encoding="utf-8").read().splitlines(True)
i0 = next(i for i, l in enumerate(src) if l.startswith("# ------------------------------------------------------------------ frozen scorer pieces"))
i1 = next(i for i, l in enumerate(src) if l.startswith("def frames_tr("))
v0 = next(i for i, l in enumerate(src) if l.startswith("def vec("))
header = "".join(src[:next(i for i, l in enumerate(src) if l.startswith("DS = os.path.dirname"))])
header += 'NGPU = len(subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout.strip().splitlines())\n'
body = header + 'TAG = "_test"\n' + "".join(src[i0:i1]) + "".join(src[v0:v0 + 3]) + "\n" + open(os.path.join(HERE, "src", "walk_t_main.py"), encoding="utf-8").read()
code = lambda s: {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.splitlines(True)}
nb = {"nbformat": 4, "nbformat_minor": 5, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
      "language_info": {"name": "python"}},
      "cells": [{"cell_type": "markdown", "metadata": {}, "source": ["# Walking-evidence pilot, Stage 4c (frozen PIE-test re-evaluation)\n"]},
                code(open(os.path.join(HERE, "..", "src", "pidvlm.py"), encoding="utf-8").read()), code(body)]}
kd = os.path.join(HERE, "kernels", SLUG); os.makedirs(kd, exist_ok=True)
json.dump(nb, open(os.path.join(kd, f"{SLUG}.ipynb"), "w", encoding="utf-8"), indent=1)
json.dump({"id": f"{USER}/{SLUG}", "title": SLUG, "code_file": f"{SLUG}.ipynb", "language": "python", "kernel_type": "notebook",
           "is_private": True, "enable_gpu": True, "enable_internet": True, "dataset_sources": [f"{USER}/{DSN}"],
           "kernel_sources": [], "competition_sources": [], "model_sources": [], "machine_shape": "NvidiaTeslaT4"},
          open(os.path.join(kd, "kernel-metadata.json"), "w"), indent=1)
compile(open(os.path.join(HERE, "..", "src", "pidvlm.py"), encoding="utf-8").read() + "\n" + body, "s4c", "exec")
print("ok", len(tracks), sha)
