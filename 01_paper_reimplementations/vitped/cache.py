"""Visual caches for the VIT-Ped reimplementation: 'local surround' (pedestrian greyed out) and 'global context' (whole frame).

VIT-Ped (Elkammar, Gamaleldin, Elias, arXiv 2601.01989), "Data Preparation":
  * Local surround A_i: like the local context (a crop around the pedestrian, enlargement ratio > 1), "however the difference is that the target
    pedestrian is masked out by greying out the bounding box ... the surroundings remain intact"; images divided by 255.
  * Global context G_i: "the entire frame which was resized into one of the following sizes ([112,112],[224,224])"; divided by 255.
  * Local context sizes [112,112], [128,128], [224,224]; local-context crops are not used by the described models (Ours 4 uses surround + global).
Choices not in the paper (documented): crop = square of side 1.5 x max(w, h) centred on the box (zero padded outside the frame),
grey value 128, image size 112 for both streams (the smaller of the paper's listed sizes; fits a 6 GB GPU), all 16 observed frames of a window.

One npy + json per video:  s_<vid>.npy [n,S,S,3] + s_<vid>.json [[pid, frame], ...]   (surround)
                           g_<vid>.npy [m,S,S,3] + g_<vid>.json [frame, ...]            (global)
    python -m vitped.cache --samples data/samples_ctx/jaad_beh.pkl --clips data/JAAD/JAAD_clips --out data/vitped_beh [--workers 8]
"""
import argparse
import json
import os
import pickle
from multiprocessing import Pool

import numpy as np

GREY = 128


def surround_crop(img, box, scale, size):
    """Square crop (side = scale x max(w, h)) around the box with the box itself greyed out, resized to size x size."""
    import cv2
    x1, y1, x2, y2 = [float(b) for b in box]
    s = max(max(x2 - x1, y2 - y1) * scale, 16.0)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    l, t = int(round(cx - s / 2)), int(round(cy - s / 2))
    side = int(round(s))
    H, W = img.shape[:2]
    patch = np.zeros((side, side, 3), np.uint8)
    xa, ya, xb, yb = max(l, 0), max(t, 0), min(l + side, W), min(t + side, H)
    if xb > xa and yb > ya:
        patch[ya - t:yb - t, xa - l:xb - l] = img[ya:yb, xa:xb]
    mx1, my1 = int(max(round(x1 - l), 0)), int(max(round(y1 - t), 0))
    mx2, my2 = int(min(round(x2 - l), side)), int(min(round(y2 - t), side))
    if mx2 > mx1 and my2 > my1:
        patch[my1:my2, mx1:mx2] = GREY
    return cv2.resize(patch, (size, size), interpolation=cv2.INTER_AREA if side > size else cv2.INTER_LINEAR)


def _worker(job):
    import cv2
    clips_dir, out_dir, vid, items, frames, size, scale = job
    sp, gp = os.path.join(out_dir, f's_{vid}.npy'), os.path.join(out_dir, f'g_{vid}.npy')
    if os.path.exists(sp) and os.path.exists(gp) and os.path.exists(sp[:-4] + '.json') and os.path.exists(gp[:-4] + '.json'):
        return vid, 'skip'
    by_frame = {}
    for pid, fr, box in items:
        by_frame.setdefault(fr, []).append((pid, box))
    cap = cv2.VideoCapture(os.path.join(clips_dir, vid + '.mp4'))
    skeys, scrops, gkeys, gcrops = [], [], [], []
    for i in range(max(frames) + 1):
        if not cap.grab():
            raise RuntimeError(f'{vid}: could not read frame {i}')
        if i in frames:
            ok, bgr = cap.retrieve()
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            gkeys.append(i)
            gcrops.append(cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA))
            for pid, box in by_frame.get(i, []):
                skeys.append([pid, i])
                scrops.append(surround_crop(rgb, box, scale, size))
    cap.release()
    for path, arr, keys in [(sp, scrops, skeys), (gp, gcrops, gkeys)]:
        np.save(path[:-4] + '.tmp.npy', np.stack(arr))
        os.replace(path[:-4] + '.tmp.npy', path)
        with open(path[:-4] + '.json', 'w') as f:
            json.dump(keys, f)
    return vid, len(skeys)


def build(data, clips_dir, out_dir, size=112, scale=1.5, workers=4, max_videos=0):
    os.makedirs(out_dir, exist_ok=True)
    need, fr_need = {}, {}
    for split in ['train', 'val', 'test']:
        rec = data[split]
        for i in range(len(rec['label'])):
            d = need.setdefault(rec['vid'][i], {})
            fs = fr_need.setdefault(rec['vid'][i], set())
            for t in range(rec['frames'].shape[1]):
                fr = int(rec['frames'][i][t])
                d[(rec['pid'][i], fr)] = rec['bbox'][i][t]
                fs.add(fr)
    vids = sorted(need)[:max_videos] if max_videos else sorted(need)
    jobs = [(clips_dir, out_dir, v, [(p, f, b) for (p, f), b in need[v].items()], fr_need[v], size, scale) for v in vids]
    done = 0
    with Pool(workers) as pool:
        for vid, n in pool.imap_unordered(_worker, jobs):
            done += 1
            if done % 20 == 0 or done == len(jobs):
                print(f'  vitped cache {done}/{len(jobs)} videos ({vid}: {n})', flush=True)
    return out_dir


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--samples', required=True)
    ap.add_argument('--clips', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--size', type=int, default=112)
    ap.add_argument('--scale', type=float, default=1.5)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--max_videos', type=int, default=0, help='debug: only the first N videos')
    a = ap.parse_args()
    build(pickle.load(open(a.samples, 'rb')), a.clips, a.out, a.size, a.scale, a.workers, a.max_videos)
