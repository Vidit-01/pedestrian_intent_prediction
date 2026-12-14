"""S7-13 data-validity check: the val data rebuilt on rushabh26 must match the siddheshnadkarni build exactly.
Usage: python check_val_data.py [--split test] <setup_report.json> [<crop_report.json>]  (from the other account)
Compares the samples sha256s, the cross-checks, the parser checks, the S1 summaries and the per-clip frame extraction
(setup_report) and every per-track crop record (crop_report). Exit code 1 on any mismatch."""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
PILOT = os.path.dirname(os.path.dirname(HERE))
args = sys.argv[1:]
split = "val"
if args[0] == "--split":
    split, args = args[1], args[2:]
SO = os.path.join(PILOT, "seeing_or_reasoning", "outputs")
ref_setup = json.load(open(os.path.join(PILOT, "outputs", "data", "pie_val", "setup_report.json") if split == "val"
                           else os.path.join(SO, "test_data", "pie_test", "setup_report.json")))
ref_crop = json.load(open(os.path.join(SO, "crops_kernel" if split == "val" else "crops_test", "crop_report.json")))
bad = []
new = json.load(open(args[0]))
for k in sorted(set(ref_setup) | set(new)):
    if k == "extraction" or "secs" in k or "time" in k:
        continue
    if new.get(k) != ref_setup.get(k):
        bad.append(f"setup_report[{k}] differs")
ex_r, ex_n = ref_setup["extraction"], new.get("extraction", {})
if set(ex_r) != set(ex_n):
    bad.append("extraction clips differ")
for c in ex_r:
    a, b = ex_r[c], ex_n.get(c, {})
    for f in ("needed", "written", "clip_frames", "annotated_frames"):
        if a.get(f) != b.get(f):
            bad.append(f"extraction {c} {f}: {a.get(f)} vs {b.get(f)}")
print("setup_report: samples sha256", new.get("sha256", {}).get(f"samples_{split}_S1.jsonl"))
if len(args) > 1:
    nc = json.load(open(args[1]))
    for k in ("views", "tracks", "validity", "size_summary"):
        if nc.get(k) != ref_crop.get(k):
            bad.append(f"crop_report[{k}] differs")
    print("crop_report: tracks", len(nc.get("tracks", {})), "validity", nc.get("validity"))
print("MISMATCHES:" if bad else "ALL MATCH", *bad, sep="\n  ")
sys.exit(1 if bad else 0)
