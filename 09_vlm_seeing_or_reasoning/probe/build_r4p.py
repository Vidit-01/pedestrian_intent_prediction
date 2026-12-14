"""Stage 5 / H3 P1: Kaggle text-only scoring of the R4-probe prompts (and the same-run native R4(a) prompts).
Notebook = config cell + pilot src/pidvlm.py + seeing_or_reasoning/src/sor_score.py (frozen, unchanged; jobs are split
across GPUs by track, so every variant of a track runs on one card in one session). Account: sumeetnadkarni.
Dataset sumeetnadkarni/pid-vlm-probe-r4p holds jobs_R4P_test.jsonl = PIE test + JAAD test jobs from stage5_eval.py."""
import hashlib, json, os
H = os.path.dirname(os.path.abspath(__file__)); P = os.path.dirname(H); SOR = os.path.join(P, "seeing_or_reasoning")
USER, SLUG, DSN, RUN = "sumeetnadkarni", "pid-vlm-probe-r4p", "pid-vlm-probe-r4p-jobs", "R4P_qwen"
DS = os.path.join(H, "data_kernels", "r4p_ds"); os.makedirs(DS, exist_ok=True)
jobs = []
for f in ("jobs_R4P_pie_test.jsonl", "jobs_R4P_jaad_test.jsonl"):
    jobs += [json.loads(l) for l in open(os.path.join(H, "outputs", "stage5", f), encoding="utf-8")]
assert len({j["key"] for j in jobs}) == len(jobs)
with open(os.path.join(DS, "jobs_R4P_test.jsonl"), "w", encoding="utf-8") as fh:
    for j in jobs:
        fh.write(json.dumps(j) + "\n")
json.dump(dict(title=DSN, id=f"{USER}/{DSN}", licenses=[{"name": "other"}]), open(os.path.join(DS, "dataset-metadata.json"), "w"))
cfg = (f'RUN_TAG = "{RUN}"\nJOBS_FILE = "jobs_R4P_test.jsonl"\nFAMILY = "qwen"\nMODEL_ID = "Qwen/Qwen2.5-VL-3B-Instruct"\n'
       'MODEL_REV = "66285546d2b821cf421d4f5eb2576359d3770cd3"\nIVL_SIZE = 448\nWIDTH = 672\nDETERMINISM_N = 10\n'
       'DETERMINISTIC = True\n')
code = lambda s: {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.splitlines(True)}
nb = {"nbformat": 4, "nbformat_minor": 5, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
      "language_info": {"name": "python"}},
      "cells": [{"cell_type": "markdown", "metadata": {}, "source": ["# Probe study Stage 5: R4-probe text scoring (P1)\n"]},
                code(cfg), code(open(os.path.join(P, "src", "pidvlm.py"), encoding="utf-8").read()),
                code(open(os.path.join(SOR, "src", "sor_score.py"), encoding="utf-8").read())]}
kd = os.path.join(H, "kernels", SLUG); os.makedirs(kd, exist_ok=True)
json.dump(nb, open(os.path.join(kd, f"{SLUG}.ipynb"), "w", encoding="utf-8"), indent=1)
json.dump({"id": f"{USER}/{SLUG}", "title": SLUG, "code_file": f"{SLUG}.ipynb", "language": "python", "kernel_type": "notebook",
           "is_private": True, "enable_gpu": True, "enable_internet": True, "dataset_sources": [f"{USER}/{DSN}"],
           "kernel_sources": [], "competition_sources": [], "model_sources": [], "machine_shape": "NvidiaTeslaT4"},
          open(os.path.join(kd, "kernel-metadata.json"), "w"), indent=1)
print(len(jobs), "jobs; sha256", hashlib.sha256(open(os.path.join(DS, "jobs_R4P_test.jsonl"), "rb").read()).hexdigest(),
      "| sor_score sha256", hashlib.sha256(open(os.path.join(SOR, "src", "sor_score.py"), "rb").read()).hexdigest())
