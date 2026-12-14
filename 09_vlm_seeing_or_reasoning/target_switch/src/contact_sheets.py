"""Stage 0b QA: contact sheets for up to 15 random primary PIE test pairs (seed 0): frames t0, t8, t15, t15+30, t15+60,
A red, B blue (boxes from the XML annotations). Reads the local set03 videos. Usage:
python target_switch/src/contact_sheets.py --pie <PIE repo>/annotations --videos <dir with set03 video_XXXX.mp4>"""
import argparse, os, sys
import cv2
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
TS = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(os.path.dirname(TS), "seeing_or_reasoning", "src"))
from stageA_cues import parse_annt  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--pie", required=True)
ap.add_argument("--videos", required=True)
a = ap.parse_args()
P = pd.read_csv(os.path.join(TS, "results", "pairs_primary_test.csv"))
P = P.sample(n=min(15, len(P)), random_state=0).reset_index(drop=True)
out = os.path.join(TS, "results", "qa_pairs"); os.makedirs(out, exist_ok=True)
cache = {}
for i, r in P.iterrows():
    st, vid = r["clip"].split("/")
    if vid not in cache:
        cache[vid] = parse_annt(os.path.join(a.pie, "annotations", st, vid + "_annt.xml"))[0]
    peds = cache[vid]
    offs = [("t0", r.f0), ("t8", r.f0 + 8), ("t15", r.f1), ("t15+30", r.f1 + 30), ("t15+60", r.f1 + 60)]
    cap = cv2.VideoCapture(os.path.join(a.videos, vid + ".mp4"))
    tiles = []
    for lab, f in offs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(f))
        ok, im = cap.read()
        if not ok:
            im = np.zeros((1080, 1920, 3), np.uint8)
        for pid, col in ((r.A, (0, 0, 255)), (r.B, (255, 0, 0))):
            b = peds.get(pid, {}).get(int(f))
            if b:
                x0, y0, x1, y1 = map(int, b["_box"])
                cv2.rectangle(im, (x0, y0), (x1, y1), col, 4)
                cv2.putText(im, f"{'A' if pid == r.A else 'B'} {b.get('cross')}/{b.get('action')}", (x0, max(30, y0 - 10)),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, col, 2)
        cv2.putText(im, f"{lab} f{int(f)}", (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (255, 255, 255), 4)
        tiles.append(cv2.resize(im, (640, 360), interpolation=cv2.INTER_AREA))
    sheet = np.concatenate(tiles, axis=1)
    cv2.imwrite(os.path.join(out, f"pair_{i:02d}_{vid}_{r.A}_vs_{r.B}.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
print("wrote", len(P), "sheets to", out)
