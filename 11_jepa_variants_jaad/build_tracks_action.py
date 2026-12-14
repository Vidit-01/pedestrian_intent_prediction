"""tracks.csv for the three JEPA-variant notebooks = the Retrieval-JEPA manifest (same rows, same columns, same
order; built the same way through the official jaad_data.py) + driver_action = JAAD's own vehicle action for that
frame (annotations_vehicle: 0 stopped, 1 moving_slow, 2 moving_fast, 3 decelerating, 4 accelerating; user decision
11 Dec 2026: all 5 classes, nothing grouped or invented)."""
import sys, csv
from pathlib import Path
JAAD_ROOT = Path(sys.argv[1]); sys.path.insert(0, str(JAAD_ROOT))
from jaad_data import JAAD
db = JAAD(data_path=str(JAAD_ROOT)).generate_database()
miss = 0; n = 0
with open(sys.argv[2], "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["video_id","track_id","frame","x1","y1","x2","y2","cross","occlusion","width","height","driver_action"])
    for vid in sorted(db):
        v = db[vid]; va = v["vehicle_annotations"]
        for pid, p in sorted(v["ped_annotations"].items()):
            c = p.get("attributes", {}).get("crossing", -1)
            if c not in (0, 1):
                continue
            for fr, b, occ in zip(p["frames"], p["bbox"], p["occlusion"]):
                a = va.get(fr)
                miss += a is None
                w.writerow([vid, pid, fr, *[round(x, 2) for x in b], int(c), occ, v["width"], v["height"], "" if a is None else int(a)])
                n += 1
print("rows", n, "frames without a vehicle action", miss)
