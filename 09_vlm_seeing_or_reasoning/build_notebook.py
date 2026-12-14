"""Build notebooks/pid_vlm_pilot_score.ipynb: a self-contained Kaggle notebook (pidvlm.py + score_main.py)
with a run selector. Usage: python build_notebook.py [--run qwen_full] [--budget MIN] [--name pid_vlm_pilot_score]"""
import argparse, json, os

ap = argparse.ArgumentParser()
ap.add_argument("--run", default="qwen_full")
ap.add_argument("--budget", type=int, help="TIME_BUDGET_MIN: stop starting new tracks after this many minutes")
ap.add_argument("--name", default="pid_vlm_pilot_score")
A = ap.parse_args()

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = {
    "qwen_full":      ("full",  672, "qwen",     "Qwen/Qwen2.5-VL-3B-Instruct", "66285546d2b821cf421d4f5eb2576359d3770cd3"),
    "qwen_smoke":     ("smoke", 672, "qwen",     "Qwen/Qwen2.5-VL-3B-Instruct", "66285546d2b821cf421d4f5eb2576359d3770cd3"),
    "internvl_smoke": ("smoke", 672, "internvl", "OpenGVLab/InternVL3-2B",      "899155015275a9b7338c7f4677e19c784e0e5a21"),
    "internvl_full":  ("full",  672, "internvl", "OpenGVLab/InternVL3-2B",      "899155015275a9b7338c7f4677e19c784e0e5a21"),
    "qwen896_smoke":  ("smoke", 896, "qwen",     "Qwen/Qwen2.5-VL-3B-Instruct", "66285546d2b821cf421d4f5eb2576359d3770cd3"),
    "qwen896_full":   ("full",  896, "qwen",     "Qwen/Qwen2.5-VL-3B-Instruct", "66285546d2b821cf421d4f5eb2576359d3770cd3"),
}

INTRO = """# PID-VLM pilot: zero-shot scoring (Kaggle)

**Setup, once per notebook**
1. *Settings → Accelerator*: **GPU T4 x2**. *Settings → Internet*: **on**.
2. *Add Input* (right sidebar) → *Your Work / Notebooks* → **`pid-vlm-pilot-data`** (the output with `samples_val_S1.jsonl` and `frames.tar`).
3. Pick the run in the next cell (default `qwen_full`).

**Run:** *Run All*, or *Save Version → Save & Run All (Commit)* so it survives closing the browser
(recommended for `*_full`: about 4 h on T4 x2 for Qwen at 672 px; smoke runs take about 40 min).

**Result:** one file `pid_vlm_results_<run>.zip` in `/kaggle/working` (Output panel → download).
Put that zip into `VLM/PID_vlm_audit/pilot/outputs/` and tell Claude.

Progress is printed every minute (`progress n/N passes`); the full log is also in `run_log.txt` inside the zip.
"""


def code(src):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": src.splitlines(keepends=True)}


def md(src):
    return {"cell_type": "markdown", "metadata": {}, "source": src.splitlines(keepends=True)}


assert A.run in RUNS, A.run
cfg = f"# ---- choose the run ----\nRUN = \"{A.run}\"   # one of: " + ", ".join(RUNS) + "\n"
cfg += (f"TIME_BUDGET_MIN = {A.budget}   # stop starting new tracks after this many minutes, then still write the zip "
        "(protects the GPU quota); None = no limit\n\n")
cfg += "RUNS = {\n" + "".join(f"    {k!r}: {v!r},\n" for k, v in RUNS.items()) + "}\n"
cfg += ("MODE, WIDTH, FAMILY, MODEL_ID, MODEL_REV = RUNS[RUN]\nIVL_SIZE = 448\nDETERMINISM_N = 10\n"
        "print(RUN, MODE, WIDTH, FAMILY, MODEL_ID, MODEL_REV)\n")
pidvlm = open(os.path.join(HERE, "src", "pidvlm.py"), encoding="utf-8").read()
score = open(os.path.join(HERE, "src", "score_main.py"), encoding="utf-8").read()
nb = {"nbformat": 4, "nbformat_minor": 5,
      "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                   "language_info": {"name": "python"}},
      "cells": [md(INTRO), code(cfg),
                md("## Shared code (samples, renderer, prompts) — `src/pidvlm.py`"), code(pidvlm),
                md("## Scorer — `src/score_main.py` (installs transformers 4.51.3, scores on both GPUs, writes the zip)"),
                code(score)]}
os.makedirs(os.path.join(HERE, "notebooks"), exist_ok=True)
out = os.path.join(HERE, "notebooks", A.name + ".ipynb")
json.dump(nb, open(out, "w", encoding="utf-8"), indent=1)
print("wrote", out)
