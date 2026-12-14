"""Build a self-contained Kaggle notebook + kernel-metadata.json for one "Seeing or Reasoning?" GPU run.
Usage: python build_sor_notebook.py --run C_qwen [--push]
The notebook = config cell + pilot src/pidvlm.py + src/sor_score.py. Inputs: dataset pid-vlm-sor-jobs (job lists),
kernel output pid-vlm-pilot-data (frames.tar, samples) and, for crop views, kernel output pid-vlm-sor-crops."""
import argparse, json, os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
PILOT = os.path.dirname(HERE)
USER = "siddheshnadkarni"
QWEN = ("qwen", "Qwen/Qwen2.5-VL-3B-Instruct", "66285546d2b821cf421d4f5eb2576359d3770cd3")
IVL = ("internvl", "OpenGVLab/InternVL3-2B", "899155015275a9b7338c7f4677e19c784e0e5a21")
# run -> (jobs file, model triple, needs crops)
RUNS = {
    "C_qwen": ("jobs_C.jsonl", QWEN, False),
    "D2_qwen": ("jobs_D2.jsonl", QWEN, True),
    "D3_qwen": ("jobs_D3.jsonl", QWEN, True),
    "D5_qwen": ("jobs_D5.jsonl", QWEN, False),
    "DIAG_qwen": ("jobs_DIAG.jsonl", QWEN, True),     # D24 determinism diagnostic
    "R0V_qwen": ("jobs_R0_val.jsonl", QWEN, False),   # D26: R0 (pilot C1/C2) re-scored on val with D14 + D24
    # ---- Stage T (PIE test, set03): only after the Stage F commit
    "TC_qwen": ("jobs_C_test.jsonl", QWEN, False),
    "TD3a_qwen": ("jobs_D3_test_a.jsonl", QWEN, True),
    "TD3b_qwen": ("jobs_D3_test_b.jsonl", QWEN, True),
    "TD3c_qwen": ("jobs_D3_test_c.jsonl", QWEN, True),
    "TR0_qwen": ("jobs_R0_test.jsonl", QWEN, False),
    "TD5_qwen": ("jobs_D5_test.jsonl", QWEN, False),
    # ---- Phase 2a (PIE train, cross-fitted calibration replication): only after the prereg_calib commit (D30)
    "KPa_qwen": ("jobs_P_train_a.jsonl", QWEN, True),
    "KPb_qwen": ("jobs_P_train_b.jsonl", QWEN, True),
    "KPc_qwen": ("jobs_P_train_c.jsonl", QWEN, True),
    "KPd_qwen": ("jobs_P_train_d.jsonl", QWEN, True),
    "KR2_qwen": ("jobs_R2_train.jsonl", QWEN, False),
    "KR4_qwen": ("jobs_R4_train.jsonl", QWEN, False),
    # ---- Second VLM (D27/D31): InternVL3-2B on PIE val, same jobs, prompts and scorer as Qwen
    "C_ivl": ("jobs_C.jsonl", IVL, False),
    "D3_ivl": ("jobs_D3.jsonl", IVL, True),
    "R0V_ivl": ("jobs_R0_val.jsonl", IVL, False),
    # ---- Phase 2b Step 3 (control-2, Qwen, test, 2-level template): only after the prereg_2b commit
    "TC2L_qwen": ("jobs_C2L_test.jsonl", QWEN, False),
    # ---- target_switch Stage 3a (walking correction, text only, test): only after the prereg_target_switch commit
    "TTS3A_qwen": ("jobs_TS3A.jsonl", QWEN, False),
}

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True, choices=list(RUNS))
ap.add_argument("--push", action="store_true")
A = ap.parse_args()
jobs_file, (family, model_id, rev), crops = RUNS[A.run]
slug = "pid-vlm-sor-" + A.run.lower().replace("_", "-")

cfg = (f'RUN_TAG = "{A.run}"\nJOBS_FILE = "{jobs_file}"\nFAMILY = "{family}"\nMODEL_ID = "{model_id}"\n'
       f'MODEL_REV = "{rev}"\nIVL_SIZE = 448\nWIDTH = 672\nDETERMINISM_N = 10\n')
if A.run.startswith("DIAG"):
    cfg += "DIAG_DET = True\n"
if A.run.startswith("T"):
    cfg += 'SAMPLES_FILE = "samples_test_S1.jsonl"' + chr(10)
if A.run.startswith("K"):
    cfg += 'SAMPLES_FILE = "samples_train_S1.jsonl"' + chr(10)
cfg += "DETERMINISTIC = True" + chr(10)
SFX = "-test" if A.run.startswith("T") else ("-train" if A.run.startswith("K") else "")


def code(src):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": src.splitlines(keepends=True)}


def md(src):
    return {"cell_type": "markdown", "metadata": {}, "source": src.splitlines(keepends=True)}


nb = {"nbformat": 4, "nbformat_minor": 5,
      "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                   "language_info": {"name": "python"}},
      "cells": [md(f"# Seeing or Reasoning? — run `{A.run}`\nGPU T4 x2, internet on. Inputs: dataset "
                   f"`{USER}/pid-vlm-sor-jobs`, notebook output `{USER}/pid-vlm-pilot-data`"
                   + (f", notebook output `{USER}/pid-vlm-sor-crops`" if crops else "") +
                   f".\nResult: `sor_results_{A.run}.zip` in /kaggle/working.\n"),
                code(cfg),
                code(open(os.path.join(PILOT, "src", "pidvlm.py"), encoding="utf-8").read()),
                code(open(os.path.join(HERE, "src", "sor_score.py"), encoding="utf-8").read())]}
kdir = os.path.join(HERE, "kernels", slug)
os.makedirs(kdir, exist_ok=True)
json.dump(nb, open(os.path.join(kdir, f"{slug}.ipynb"), "w", encoding="utf-8"), indent=1)
meta = {"id": f"{USER}/{slug}", "title": slug, "code_file": f"{slug}.ipynb", "language": "python",
        "kernel_type": "notebook", "is_private": True, "enable_gpu": True, "enable_internet": True,
        "dataset_sources": [f"{USER}/pid-vlm-sor-jobs"],
        "kernel_sources": [f"{USER}/pid-vlm-pilot-data{SFX}"] + ([f"{USER}/pid-vlm-sor-crops{SFX}"] if crops else []),
        "competition_sources": [], "model_sources": [], "machine_shape": "NvidiaTeslaT4"}
json.dump(meta, open(os.path.join(kdir, "kernel-metadata.json"), "w"), indent=1)
print("wrote", kdir)
if A.push:
    subprocess.run([sys.executable, "-m", "kaggle", "kernels", "push", "-p", kdir, "--accelerator", "NvidiaTeslaT4"],
                   check=True)
