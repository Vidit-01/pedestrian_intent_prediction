"""JAAD jobs for Qwen2.5-VL-7B (S7-27). Imports the frozen 3B JAAD builder jaad/src/jobs.py UNCHANGED and only rebinds
three module constants before calling it:
  FROZEN_VIEW -> the 7B frozen views (scale_7b/frozen_7b.json best_view; signal = full)
  ST          -> scale_7b/val_rushabh/study7b (holds the 7B frozen_calib.json, fitted on 7B PIE val by calib.py fit)
  JAAD        -> scale_7b/jaad7b (so jobs are written to scale_7b/jaad7b/jobs, never over the 3B job files)
DATA (the JAAD build) stays the real jaad/data/build. Prompts are untouched.

  python scale_7b/jaad7b/jobs7b.py base --split train|val|test
  python scale_7b/jaad7b/jobs7b.py r4   --split test|val --perc <parquets> [--tuned <tuned json>]
"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
S7 = os.path.dirname(HERE)
PILOT = os.path.dirname(S7)
sys.path.insert(0, os.path.join(PILOT, "jaad", "src"))
import jobs as J  # noqa: E402

FR = json.load(open(os.path.join(S7, "frozen_7b.json")))
J.FROZEN_VIEW = dict(FR["best_view"])
J.ST = os.path.join(S7, "val_rushabh", "study7b")
J.JAAD = HERE
assert os.path.exists(os.path.join(J.ST, "frozen_calib.json"))

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["base", "r4"])
    ap.add_argument("--split", required=True, choices=["train", "val", "test"])
    ap.add_argument("--perc", nargs="*")
    ap.add_argument("--tuned")
    a = ap.parse_args()
    print("7B views", J.FROZEN_VIEW)
    if a.cmd == "base":
        J.write(J.base_jobs(a.split), f"jobs_J7base_{a.split}.jsonl")
    else:
        J.write(J.r4_jobs(a.split, a.perc, a.tuned), f"jobs_J7R4_{a.split}.jsonl")
