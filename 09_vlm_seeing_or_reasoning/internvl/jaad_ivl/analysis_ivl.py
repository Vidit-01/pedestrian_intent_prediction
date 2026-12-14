"""JAAD analysis for InternVL3 (IV-11). Same pattern as scale_7b/jaad7b/analysis7b.py: imports jaad/src/analysis_jaad.py
UNCHANGED and rebinds only FROZEN_VIEW (internvl/frozen_<M>.json), ST (internvl/study_<m>, its frozen_calib.json),
JAAD (internvl/jaad_ivl/<m>, frozen_jaad_tuned.json written here) and OUT (internvl/jaad_ivl/<m>/results).
  python internvl/jaad_ivl/analysis_ivl.py 8B|2B tune --scores <JV parquet>
  python internvl/jaad_ivl/analysis_ivl.py 8B|2B final --scores <JP JV JTR JR4 parquets> --summaries <summary.json ...>
  final: as analysis7b.py (S7-31): copies jaad/results/geometry_jaad.json to OUT and writes <ST>/phase2b/control2_test.json
  from the model's PIE test analysis_test.json cue_flip (control_any = null), then calls A.cmd_final unchanged."""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); IV = os.path.dirname(HERE); PILOT = os.path.dirname(IV)
sys.path.insert(0, os.path.join(PILOT, "jaad", "src"))
import analysis_jaad as A  # noqa: E402
M = sys.argv.pop(1); m = M.lower()
A.FROZEN_VIEW = dict(json.load(open(os.path.join(IV, f"frozen_{M}.json")))["best_view"])
A.ST = os.path.join(IV, f"study_{m}"); A.JAAD = os.path.join(HERE, m); A.OUT = os.path.join(HERE, m, "results")
if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["tune", "final"]); ap.add_argument("--scores", nargs="+", required=True)
    ap.add_argument("--summaries", nargs="*")
    a = ap.parse_args()
    if a.cmd == "tune":
        A.cmd_tune(a)
    else:
        import shutil
        os.makedirs(A.OUT, exist_ok=True)
        shutil.copy(os.path.join(PILOT, "jaad", "results", "geometry_jaad.json"), os.path.join(A.OUT, "geometry_jaad.json"))
        at = json.load(open(os.path.join(A.ST, "analysis_test.json")))["cue_flip"]
        c2 = {"source": f"InternVL3-{M} frozen PIE test analysis (study_{m}/analysis_test.json); control_any not run (IV-11)",
              "cue_flip": {sp: {k: {"delta": (at[sp][k]["delta"] if k in at[sp] else None)}
                                for k in ("walking", "looking", "intersection", "control_any")} for sp in ("sp1", "sp0")}}
        os.makedirs(os.path.join(A.ST, "phase2b"), exist_ok=True)
        json.dump(c2, open(os.path.join(A.ST, "phase2b", "control2_test.json"), "w"), indent=1)
        A.cmd_final(a)
