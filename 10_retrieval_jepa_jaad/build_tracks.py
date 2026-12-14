"""Build tracks.csv for retrieval_jepa_jaad_kaggle.ipynb from JAAD annotations,
using the official JAAD interface (jaad_data.py, generate_database).

Label: track-level attributes['crossing'] (1 crossing, 0 not-crossing).
Tracks with crossing == -1 (irrelevant / no behaviour annotation) are dropped,
as the official JAAD sequence generator does, so unknown labels never become class 0.
Occluded boxes are kept (frames are still contiguous); a column records occlusion.
"""
import sys, pickle, csv
from pathlib import Path
JAAD_ROOT = Path(sys.argv[1])
sys.path.insert(0, str(JAAD_ROOT))
from jaad_data import JAAD
db = JAAD(data_path=str(JAAD_ROOT)).generate_database()
out = Path(sys.argv[2]); n_tr = n_rows = 0; drop = 0
with open(out, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["video_id","track_id","frame","x1","y1","x2","y2","cross","occlusion","width","height"])
    for vid in sorted(db):
        v = db[vid]
        for pid, p in sorted(v["ped_annotations"].items()):
            c = p.get("attributes", {}).get("crossing", -1)
            if c not in (0, 1):
                drop += 1; continue
            n_tr += 1
            for fr, b, occ in zip(p["frames"], p["bbox"], p["occlusion"]):
                w.writerow([vid, pid, fr, *[round(x, 2) for x in b], int(c), occ, v["width"], v["height"]])
                n_rows += 1
print(f"videos={len(db)} tracks_kept={n_tr} tracks_dropped(-1/no attr)={drop} rows={n_rows}")
