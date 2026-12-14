"""Stage A spot-check: 20 val tracks from the pilot QA contact sheets, oracle cues printed on each panel."""
import json, os, sys
import cv2, numpy as np, pandas as pd
qa_dir, cues_csv, samples, out = sys.argv[1:5]
cues = pd.read_csv(cues_csv).set_index("track_id")
rows = {json.loads(l)["ped"]: json.loads(l) for l in open(samples)}
ids = sorted(f[:-4] for f in os.listdir(qa_dir) if f.endswith(".jpg"))[:20]
S = 672 / 1920
panels = []
for pid in ids:
    img = cv2.imread(os.path.join(qa_dir, pid + ".jpg"))
    H, W = img.shape[:2]; th, tw = H // 2, W // 2
    tiles = [img[:th, :tw], img[th:, tw:]]           # first (f0) and last (f1) frame
    r, c = rows[pid], cues.loc[pid]
    zooms = []
    for t, b in zip(tiles, (r["boxes"][0], r["boxes"][-1])):
        x1, y1, x2, y2 = [v * S for v in b]
        cx, cy, h = (x1 + x2) / 2, (y1 + y2) / 2, max(y2 - y1, 12)
        X1, Y1 = int(max(cx - h, 0)), int(max(cy - h, 0)); X2, Y2 = int(min(cx + h, tw)), int(min(cy + h, th))
        z = cv2.resize(t[Y1:Y2, X1:X2], (th, th), interpolation=cv2.INTER_CUBIC)
        zooms.append(z)
    row = np.hstack([cv2.resize(tiles[0], (tw // 2 * 1, th // 2 * 1)) if False else tiles[0], zooms[0], tiles[1], zooms[1]])
    txt = (f"{pid} y={c.label} walk={c.walking}({c.n_walking_frames}/16) look={c.looking}({c.n_looking_frames}/16) "
           f"signalized={c.signalized_raw} inter={c.intersection_raw} lanes={c.num_lanes} h={c.box_h_last:.0f}px")
    bar = np.full((28, row.shape[1], 3), 255, np.uint8)
    cv2.putText(bar, txt, (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)
    panels.append(np.vstack([bar, row]))
for k in range(0, len(panels), 4):
    sheet = np.vstack(panels[k:k + 4])
    sheet = cv2.resize(sheet, (sheet.shape[1] * 2 // 3, sheet.shape[0] * 2 // 3))
    cv2.imwrite(os.path.join(out, f"spotcheck_{k // 4}.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])
print(ids)
