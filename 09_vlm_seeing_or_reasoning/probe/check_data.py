"""PR-08 data-validity check: a PIE data build on another account must match the reference build exactly.
Same comparison as scale_7b/val_rushabh/check_val_data.py, with the reference reports passed in.
Usage: python check_data.py <ref_setup.json> <new_setup.json> [<ref_crop.json> <new_crop.json>]. Exit 1 on any mismatch."""
import json, sys

a = sys.argv[1:]
ref, new = json.load(open(a[0])), json.load(open(a[1]))
bad = []
for k in sorted(set(ref) | set(new)):
    if k == "extraction" or "secs" in k or "time" in k:
        continue
    if new.get(k) != ref.get(k):
        bad.append(f"setup_report[{k}] differs")
ex_r, ex_n = ref["extraction"], new.get("extraction", {})
if set(ex_r) != set(ex_n):
    bad.append("extraction clips differ")
for c in ex_r:
    for f in ("needed", "written", "clip_frames", "annotated_frames"):
        if ex_r[c].get(f) != ex_n.get(c, {}).get(f):
            bad.append(f"extraction {c} {f}: {ex_r[c].get(f)} vs {ex_n.get(c, {}).get(f)}")
print("setup_report: samples sha256", new.get("sha256"))
if len(a) > 2:
    rc, nc = json.load(open(a[2])), json.load(open(a[3]))
    for k in ("views", "tracks", "validity", "size_summary"):
        if nc.get(k) != rc.get(k):
            bad.append(f"crop_report[{k}] differs")
    print("crop_report: tracks", len(nc.get("tracks", {})), "validity", nc.get("validity"))
print("MISMATCHES:" if bad else "ALL MATCH", *bad, sep="\n  ")
sys.exit(1 if bad else 0)
