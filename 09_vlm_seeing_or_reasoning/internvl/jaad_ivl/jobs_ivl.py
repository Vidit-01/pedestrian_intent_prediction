"""JAAD jobs for InternVL3 (IV-11). Same pattern as scale_7b/jaad7b/jobs7b.py: imports the frozen JAAD builder
jaad/src/jobs.py UNCHANGED and only rebinds
  FROZEN_VIEW -> this model's frozen views (internvl/frozen_<M>.json best_view)
  ST          -> internvl/study_<m> (holds this model's frozen_calib.json, fitted on its PIE val by calib.py fit)
  JAAD        -> internvl/jaad_ivl/<m> (jobs written to internvl/jaad_ivl/<m>/jobs, never over other job files)
  python internvl/jaad_ivl/jobs_ivl.py 8B|2B base --split train|val|test
  python internvl/jaad_ivl/jobs_ivl.py 8B|2B r4   --split test|val --perc <parquets> [--tuned <tuned json>]"""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); IV = os.path.dirname(HERE); PILOT = os.path.dirname(IV)
sys.path.insert(0, os.path.join(PILOT, "jaad", "src"))
import jobs as J  # noqa: E402

M = sys.argv.pop(1); m = M.lower()
J.FROZEN_VIEW = dict(json.load(open(os.path.join(IV, f"frozen_{M}.json")))["best_view"])
J.ST = os.path.join(IV, f"study_{m}")
J.JAAD = os.path.join(HERE, m); os.makedirs(os.path.join(J.JAAD, "jobs"), exist_ok=True)
assert os.path.exists(os.path.join(J.ST, "frozen_calib.json"))
if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["base", "r4"]); ap.add_argument("--split", required=True, choices=["train", "val", "test"])
    ap.add_argument("--perc", nargs="*"); ap.add_argument("--tuned")
    a = ap.parse_args()
    print(M, "views", J.FROZEN_VIEW)
    if a.cmd == "base":
        J.write(J.base_jobs(a.split), f"jobs_I{M[0]}Jbase_{a.split}.jsonl")
    else:
        J.write(J.r4_jobs(a.split, a.perc, a.tuned), f"jobs_I{M[0]}JR4_{a.split}.jsonl")
