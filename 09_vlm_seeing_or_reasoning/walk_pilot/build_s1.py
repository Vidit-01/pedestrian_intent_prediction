"""Build the Stage 1 Kaggle notebook: pilot src/pidvlm.py + walk_pilot/src/walk_s1_kernel.py.
Account siddheshnadkarni242 (token given by the user for Stage 1). Input: dataset siddheshnadkarni242/walk-pilot-s1."""
import json, os
HERE = os.path.dirname(os.path.abspath(__file__))
USER, SLUG = "siddheshnadkarni242", "walk-pilot-s1-run"
code = lambda s: {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.splitlines(True)}
nb = {"nbformat": 4, "nbformat_minor": 5, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3",
      "language": "python"}, "language_info": {"name": "python"}},
      "cells": [{"cell_type": "markdown", "metadata": {}, "source": ["# Walking-evidence pilot, Stage 1 (extraction + hook validation)\n"]},
                code(open(os.path.join(HERE, "..", "src", "pidvlm.py"), encoding="utf-8").read()),
                code(open(os.path.join(HERE, "src", "walk_s1_kernel.py"), encoding="utf-8").read())]}
kd = os.path.join(HERE, "kernels", SLUG)
os.makedirs(kd, exist_ok=True)
json.dump(nb, open(os.path.join(kd, f"{SLUG}.ipynb"), "w", encoding="utf-8"), indent=1)
json.dump({"id": f"{USER}/{SLUG}", "title": SLUG, "code_file": f"{SLUG}.ipynb", "language": "python",
           "kernel_type": "notebook", "is_private": True, "enable_gpu": True, "enable_internet": True,
           "dataset_sources": [f"{USER}/walk-pilot-s1"], "kernel_sources": [], "competition_sources": [],
           "model_sources": [], "machine_shape": "NvidiaTeslaT4"}, open(os.path.join(kd, "kernel-metadata.json"), "w"), indent=1)
print("wrote", kd)
