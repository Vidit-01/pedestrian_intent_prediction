"""JAAD analysis for Qwen2.5-VL-7B (S7-27). Imports jaad/src/analysis_jaad.py UNCHANGED and rebinds only:
  FROZEN_VIEW -> 7B frozen views (frozen_7b.json);  ST -> scale_7b/val_rushabh/study7b (7B frozen_calib.json)
  JAAD -> scale_7b/jaad7b (frozen_jaad_tuned.json written here);  OUT -> scale_7b/jaad7b/results
DATA (JAAD build) stays jaad/data/build.
  python scale_7b/jaad7b/analysis7b.py tune --scores <J7c parquet>
  python scale_7b/jaad7b/analysis7b.py final --scores <J7a J7b J7c J7R4 parquets> --summaries <summary.json ...>
  final (S7-31): the cue-flip "PIE test delta" column reads <ST>/phase2b/control2_test.json. For 7B that file is written
  here from the 7B frozen PIE test analysis (study7b/analysis_test.json, 3-level C jobs): walking, looking, intersection
  copied; control_any = null (7B has no 2-level PIE control run). geometry_jaad.json (model-independent) is copied from
  jaad/results. analysis_jaad.py itself is unchanged."""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
S7 = os.path.dirname(HERE)
PILOT = os.path.dirname(S7)
sys.path.insert(0, os.path.join(PILOT, "jaad", "src"))
import analysis_jaad as A  # noqa: E402

A.FROZEN_VIEW = dict(json.load(open(os.path.join(S7, "frozen_7b.json")))["best_view"])
A.ST = os.path.join(S7, "val_rushabh", "study7b")
A.JAAD = HERE
A.OUT = os.path.join(HERE, "results")

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["tune", "final"])
    ap.add_argument("--scores", nargs="+", required=True)
    ap.add_argument("--summaries", nargs="*")
    a = ap.parse_args()
    if a.cmd == "tune":
        A.cmd_tune(a)
    else:
        import shutil
        os.makedirs(A.OUT, exist_ok=True)
        shutil.copy(os.path.join(PILOT, "jaad", "results", "geometry_jaad.json"), os.path.join(A.OUT, "geometry_jaad.json"))
        at = json.load(open(os.path.join(A.ST, "analysis_test.json")))["cue_flip"]
        c2 = {"source": "7B frozen PIE test analysis (study7b/analysis_test.json); control_any not run for 7B (S7-31)",
              "cue_flip": {sp: {k: {"delta": (at[sp][k]["delta"] if k in at[sp] else None)}
                                for k in ("walking", "looking", "intersection", "control_any")} for sp in ("sp1", "sp0")}}
        os.makedirs(os.path.join(A.ST, "phase2b"), exist_ok=True)
        json.dump(c2, open(os.path.join(A.ST, "phase2b", "control2_test.json"), "w"), indent=1)
        A.cmd_final(a)
