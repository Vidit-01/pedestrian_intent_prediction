"""Render blind 2x2 montages (end-90/-60/-30/0) for the 120 P0b tracks. PIE frames are fetched by HTTP range seeking (no full download)."""
import os, subprocess, tempfile, glob
import numpy as np, pandas as pd, cv2
from concurrent.futures import ThreadPoolExecutor
from common import *

OFFS = [90, 60, 30, 0]
OUT = os.path.join(ROOT, "p0b_img3"); os.makedirs(OUT, exist_ok=True)
JC = r"C:\Users\Siddhesh\OneDrive\Desktop\Sweden\Siddhesh\data\JAAD\JAAD_clips"
d = load_tracks(); tr = {(t["ds"], t["video"], t["pid"]): t for t in d["pie"] + d["jaad"]}
s = pd.read_csv(os.path.join(ROOT, "p0b_sample3_new50.csv")); s["rid"] = np.arange(len(s))


def frames_for(t):
    fr = t["frames"]; last = int(fr[-1]); out = []
    for o in OFFS:
        f = max(int(fr[0]), last - o); out.append(f)
    return out


def annotate(im, t, f, tag):
    k = int(np.argmin(np.abs(t["frames"] - f))); b = (t["bbox"][k] * im.shape[1] / t["W"]).astype(int)
    cv2.rectangle(im, (b[0], b[1]), (b[2], b[3]), (0, 0, 255), 3)
    cv2.putText(im, tag, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
    return im


def get_pie_frames(row, t):
    fs = frames_for(t); name = f"{row.set}/{row.video}.mp4"
    url = f"https://data.nvision2.eecs.yorku.ca/PIE_dataset/PIE_clips/{name}"
    td = tempfile.mkdtemp(); ims = []
    for f in fs:        # one short seek per frame (HTTP range requests)
        p = os.path.join(td, f"{f}.jpg")
        for _ in range(3):
            subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-ss", f"{f/30.0:.3f}", "-i", url, "-frames:v", "1", "-vf", "scale=640:-1", p], timeout=300)
            if os.path.exists(p): break
        ims.append(cv2.imread(p) if os.path.exists(p) else np.zeros((360, 640, 3), np.uint8))
    return fs, ims


def get_jaad_frames(row, t):
    fs = frames_for(t); cap = cv2.VideoCapture(os.path.join(JC, row.video + ".mp4")); ims = []
    for f in fs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, f); ok, im = cap.read()
        ims.append(cv2.resize(im, (640, 360)) if ok else np.zeros((360, 640, 3), np.uint8))
    cap.release(); return fs, ims


def render(row):
    t = tr[(row.ds, row.video, row.pid)]
    fs, ims = get_pie_frames(row, t) if row.ds == "pie" else get_jaad_frames(row, t)
    tiles = [annotate(im, t, f, f"end-{o}") for im, f, o in zip(ims, fs, OFFS)]
    tiles = [cv2.resize(x, (640, 360)) for x in tiles]
    m = np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])])
    cv2.imwrite(os.path.join(OUT, f"r{row.rid:03d}.jpg"), m, [cv2.IMWRITE_JPEG_QUALITY, 80]); return row.rid


rows = [r for _, r in s.iterrows() if not os.path.exists(os.path.join(OUT, f"r{r.rid:03d}.jpg"))]
with ThreadPoolExecutor(6) as ex:
    for i in ex.map(render, rows):
        print("done", i, flush=True)
s[["rid"]].join(s[["ds", "video", "pid"]]).to_csv(os.path.join(ROOT, "work", "p0b_rid_map3.csv"), index=False)
