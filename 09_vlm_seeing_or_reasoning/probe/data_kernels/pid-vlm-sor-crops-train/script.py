# ==== crops_main.py : Kaggle CPU kernel (Stage D1). Native-resolution person and scene crops for PIE train S1 (Phase 2a) ====
# Inputs: dataset trnhuminhtr/pedestrian-intention-estimation-pie (PIE_clips, same files as the pilot, D1),
#         kernel output siddheshnadkarni/pid-vlm-pilot-data (samples_train_S1.jsonl).
# For each track: a fixed crop size per view (from the largest box in the 16 frames), centred on each frame's box,
# shifted (not padded) to stay inside the 1920x1080 frame; the target box is drawn in red, as in the full view.
#   person: 2x the box (w and h), long side resized to 336
#   scene : 6x the box, clipped to the frame, long side resized to 672
# Clips are decoded one at a time (0-based sequential decode, as PIE's extractor and the pilot).
import glob, json, os, random, subprocess, tarfile, time
import cv2
import numpy as np

OUT = "/kaggle/working"
IMG_W, IMG_H = 1920, 1080
VIEWS = {"person": (2.0, 336), "scene": (6.0, 672)}
RED = (0, 0, 255)


def say(*a):
    print(*a, flush=True)


s1p = sorted(glob.glob("/kaggle/input/**/samples_train_S1.jsonl", recursive=True), key=len)[0]
rows = [json.loads(l) for l in open(s1p)]
clips_dir = sorted(glob.glob("/kaggle/input/**/PIE_clips", recursive=True), key=len)[0]
say(len(rows), "tracks;", "clips:", clips_dir)


def crop_geometry(r, factor):
    bw = max(b[2] - b[0] for b in r["boxes"]); bh = max(b[3] - b[1] for b in r["boxes"])
    cw, ch = min(factor * bw, IMG_W), min(factor * bh, IMG_H)
    out = []
    for b in r["boxes"]:
        cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        x0 = min(max(cx - cw / 2, 0), IMG_W - cw); y0 = min(max(cy - ch / 2, 0), IMG_H - ch)
        out.append((x0, y0, cw, ch))
    return out


REPORT = {"views": {k: dict(factor=f, long_side=l) for k, (f, l) in VIEWS.items()}, "tracks": {}}
by_clip = {}
for r in rows:
    by_clip.setdefault((r["set"], r["video"]), []).append(r)
for (s, v), rs in sorted(by_clip.items()):
    t0 = time.time()
    need = {}
    for r in rs:
        for k, f in enumerate(r["frames"]):
            need.setdefault(f, []).append((r, k))
    cap = cv2.VideoCapture(os.path.join(clips_dir, s, v + ".mp4"))
    geo = {(r["ped"], view): crop_geometry(r, VIEWS[view][0]) for r in rs for view in VIEWS}
    f, last = 0, max(need)
    while f <= last and cap.grab():
        if f in need:
            ok, img = cap.retrieve()
            assert ok and img.shape[:2] == (IMG_H, IMG_W), (s, v, f)
            for r, k in need[f]:
                b = r["boxes"][k]
                for view, (fac, longside) in VIEWS.items():
                    x0, y0, cw, ch = geo[(r["ped"], view)][k]
                    X0, Y0 = int(round(x0)), int(round(y0))
                    W_, H_ = int(round(cw)), int(round(ch))
                    W_, H_ = min(W_, IMG_W - X0), min(H_, IMG_H - Y0)
                    crop = img[Y0:Y0 + H_, X0:X0 + W_]
                    sc = longside / max(W_, H_)
                    ow, oh = max(1, round(W_ * sc)), max(1, round(H_ * sc))
                    crop = cv2.resize(crop, (ow, oh), interpolation=cv2.INTER_AREA if sc < 1 else cv2.INTER_CUBIC)
                    bx = [(b[0] - X0) * sc, (b[1] - Y0) * sc, (b[2] - X0) * sc, (b[3] - Y0) * sc]
                    inside = bx[0] >= -0.5 and bx[1] >= -0.5 and bx[2] <= ow + 0.5 and bx[3] <= oh + 0.5
                    th = max(1, round(2 * longside / 672 * 2)) if view == "person" else 2
                    cv2.rectangle(crop, (int(round(bx[0])), int(round(bx[1]))), (int(round(bx[2])), int(round(bx[3]))),
                                  RED, th)
                    d = os.path.join(OUT, "crops", view, r["ped"])
                    os.makedirs(d, exist_ok=True)
                    cv2.imwrite(os.path.join(d, f"{k:02d}.jpg"), crop, [cv2.IMWRITE_JPEG_QUALITY, 92])
                    t = REPORT["tracks"].setdefault(r["ped"], {}).setdefault(view, dict(size=[ow, oh], inside=[], scale=sc))
                    t["inside"].append(bool(inside))
        f += 1
    cap.release()
    say(s, v, len(rs), "tracks", f"{time.time() - t0:.0f}s")

# validity: every track, every view, 16 frames written, target inside the crop in all 16
bad = []
for r in rows:
    for view in VIEWS:
        t = REPORT["tracks"].get(r["ped"], {}).get(view)
        n = len(os.listdir(os.path.join(OUT, "crops", view, r["ped"]))) if t else 0
        if not t or n != 16 or not all(t["inside"]) or len(t["inside"]) != 16:
            bad.append((r["ped"], view, n, t and sum(t["inside"])))
REPORT["validity"] = dict(n_tracks=len(rows), failures=bad, ok=not bad)
REPORT["size_summary"] = {view: dict(w_median=float(np.median([REPORT["tracks"][r["ped"]][view]["size"][0] for r in rows])),
                                     h_median=float(np.median([REPORT["tracks"][r["ped"]][view]["size"][1] for r in rows])),
                                     upscaled=int(sum(REPORT["tracks"][r["ped"]][view]["scale"] > 1 for r in rows)))
                          for view in VIEWS}
say("validity:", REPORT["validity"]["ok"], bad[:5], REPORT["size_summary"])

# QA sheets: 20 tracks (seed 1), frames 0/5/10/15, both views side by side
os.makedirs(os.path.join(OUT, "qa_crops"), exist_ok=True)
rng = random.Random(1)
for r in rng.sample(rows, 20):
    tiles = []
    for view in VIEWS:
        ims = [cv2.imread(os.path.join(OUT, "crops", view, r["ped"], f"{k:02d}.jpg")) for k in (0, 5, 10, 15)]
        h = 336
        ims = [cv2.resize(im, (max(1, round(im.shape[1] * h / im.shape[0])), h)) for im in ims]
        tiles.append(cv2.hconcat(ims))
    w = max(t.shape[1] for t in tiles)
    tiles = [cv2.copyMakeBorder(t, 0, 0, 0, w - t.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255)) for t in tiles]
    sheet = cv2.vconcat(tiles)
    cv2.putText(sheet, f"{r['ped']} y={r['label']}", (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.imwrite(os.path.join(OUT, "qa_crops", f"{r['ped']}.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])

json.dump(REPORT, open(os.path.join(OUT, "crop_report.json"), "w"))
with tarfile.open(os.path.join(OUT, "crops.tar"), "w") as tf:
    tf.add(os.path.join(OUT, "crops"), arcname="crops")
subprocess.run(["rm", "-rf", os.path.join(OUT, "crops")], check=True)
say("DONE crops.tar", os.path.getsize(os.path.join(OUT, "crops.tar")) / 1e6, "MB")
