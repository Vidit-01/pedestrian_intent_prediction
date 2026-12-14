"""Video pass: background-stabilised pedestrian crops -> frozen V-JEPA 2.1 ViT-L pooled tokens (N, 8, 1024) fp16.

CPU producer processes (one video at a time) decode frames, estimate per-frame background homographies
(ORB + RANSAC, pedestrian boxes masked), warp each segment's 16 frames into its last frame's coordinates
(fixed per-track crop scale), and stream uint8 clips to GPU consumer threads (one V-JEPA copy per GPU).
The same pass computes the road-plane visual speed proxy for the GPS timing validation clips.
"""
import argparse
import json
import os
import pickle
import queue
import sys
import threading
import time

import cv2
import numpy as np

CLIP = 224
SMALL = 1.0 / 3.0  # homography estimation scale (1920x1080 -> 640x360)


# ------------------------------------------------------------------------------------ homography
class Stabiliser:
    def __init__(self, n_feat=500, min_inl=20, min_ratio=0.25):
        self.orb = cv2.ORB_create(nfeatures=n_feat, fastThreshold=12)
        self.bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        self.min_inl, self.min_ratio = min_inl, min_ratio
        S = np.diag([SMALL, SMALL, 1.0])
        self.S, self.Si = S, np.linalg.inv(S)

    def features(self, gray_small, boxes):
        mask = np.full(gray_small.shape, 255, np.uint8)
        for x1, y1, x2, y2 in boxes:
            w, h = x2 - x1, y2 - y1
            a = int(max(0, (x1 - 0.1 * w) * SMALL)); b = int(max(0, (y1 - 0.1 * h) * SMALL))
            c = int((x2 + 0.1 * w) * SMALL) + 1; d = int((y2 + 0.1 * h) * SMALL) + 1
            mask[b:d, a:c] = 0
        kp, des = self.orb.detectAndCompute(gray_small, mask)
        return kp, des

    def pair(self, f_prev, f_cur):
        """Homography mapping full-res coords of the previous frame into the current frame. None = failure."""
        kp0, d0 = f_prev
        kp1, d1 = f_cur
        if d0 is None or d1 is None or len(kp0) < self.min_inl or len(kp1) < self.min_inl:
            return None
        m = self.bf.match(d0, d1)
        if len(m) < self.min_inl:
            return None
        p0 = np.float32([kp0[x.queryIdx].pt for x in m])
        p1 = np.float32([kp1[x.trainIdx].pt for x in m])
        Hs, inl = cv2.findHomography(p0, p1, cv2.RANSAC, 2.0)
        if Hs is None:
            return None
        n_in = int(inl.sum())
        if n_in < self.min_inl or n_in / len(m) < self.min_ratio:
            return None
        Hs = Hs / Hs[2, 2]
        det = np.linalg.det(Hs[:2, :2])
        if not (0.7 < det < 1.4) or abs(Hs[2, 0]) > 2e-3 or abs(Hs[2, 1]) > 2e-3:
            return None
        return self.Si @ Hs @ self.S


def to_small_gray(img):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return cv2.resize(g, (int(round(g.shape[1] * SMALL)), int(round(g.shape[0] * SMALL))), interpolation=cv2.INTER_AREA)


GPS_SC = 0.5  # road-proxy resolution (960x540)


def road_proxy(g0, g1, boxes):
    """Road-plane homography between consecutive half-resolution grey frames -> mean displacement (px/frame) of
    a fixed grid of road points; the visual ego-speed proxy for the GPS lag check. The region of interest is the road
    surface below the horizon and above the bonnet; pedestrian and vehicle boxes are masked."""
    H0, W0 = g0.shape
    ya, yb, xa, xb = int(0.74 * H0), int(0.85 * H0), int(0.2 * W0), int(0.8 * W0)
    a, b = g0[ya:yb, xa:xb], g1[ya:yb, xa:xb]
    h, w = a.shape
    m = np.full((h, w), 255, np.uint8)
    for x1, y1, x2, y2 in boxes:
        m[max(0, int(y1 * GPS_SC) - ya) : max(0, int(y2 * GPS_SC) + 1 - ya), max(0, int(x1 * GPS_SC) - xa) : max(0, int(x2 * GPS_SC) + 1 - xa)] = 0
    p0 = cv2.goodFeaturesToTrack(a, 200, 0.001, 5, mask=m)
    if p0 is None or len(p0) < 15:
        return np.nan
    p1, st, _ = cv2.calcOpticalFlowPyrLK(a, b, p0, None, winSize=(31, 31), maxLevel=4)
    ok = st.ravel() == 1
    if ok.sum() < 15:
        return np.nan
    Hr, inl = cv2.findHomography(p0[ok], p1[ok], cv2.RANSAC, 1.5)
    if Hr is None or inl.sum() < 10:
        return np.nan
    gx, gy = np.meshgrid(np.linspace(0.15 * w, 0.85 * w, 5), np.linspace(0.2 * h, 0.9 * h, 4))
    pts = np.stack([gx.ravel(), gy.ravel()], 1).astype(np.float32)[:, None]
    return float(np.linalg.norm(cv2.perspectiveTransform(pts, Hr) - pts, axis=-1).mean())


# ------------------------------------------------------------------------------------ producer
_CORNERS = np.float32([[0, 0], [CLIP, 0], [0, CLIP], [CLIP, CLIP]])[:, None]


def warp_crop(src, M, side):
    """Warp the 224x224 crop defined by M (full-res source -> crop) from a BGR frame, touching only the
    source region the crop covers; large crops (side > 448 px) are sampled from a pyrDown of that region
    (anti-aliasing). Returns RGB."""
    try:
        q = cv2.perspectiveTransform(_CORNERS, np.linalg.inv(M))[:, 0]
    except np.linalg.LinAlgError:
        return np.zeros((CLIP, CLIP, 3), np.uint8)
    Hs, Ws = src.shape[:2]
    if not np.isfinite(q).all():
        x0, y0, x1, y1 = 0, 0, Ws, Hs
    else:
        x0 = int(np.clip(np.floor(q[:, 0].min()) - 2, 0, Ws)); y0 = int(np.clip(np.floor(q[:, 1].min()) - 2, 0, Hs))
        x1 = int(np.clip(np.ceil(q[:, 0].max()) + 3, 0, Ws)); y1 = int(np.clip(np.ceil(q[:, 1].max()) + 3, 0, Hs))
    if x1 - x0 < 2 or y1 - y0 < 2:
        return np.zeros((CLIP, CLIP, 3), np.uint8)
    sub = src[y0:y1, x0:x1]
    M2 = M @ np.array([[1.0, 0, x0], [0, 1.0, y0], [0, 0, 1.0]])
    if side > 2 * CLIP:
        sub = cv2.pyrDown(sub)
        M2 = M2 @ np.diag([2.0, 2.0, 1.0])
    out = cv2.warpPerspective(sub, M2, (CLIP, CLIP), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    return out[..., ::-1]


def produce_video(job, out_q, stabilise, batch=8):
    """job: dict(path, segs=[(seg_id, f0, boxes16(16,4), side)], frame_boxes={f: [[x1,y1,x2,y2],..]},
    gps_windows=[(wid, f0, f1)]). Sends ('clips', ids, clips, stab_boxes, okflags) and ('stats', ...)."""
    cv2.setNumThreads(1)
    stab = Stabiliser()
    segs = sorted(job["segs"], key=lambda x: x[1] + 15)
    seg_by_end = {}
    need = np.zeros(job["nframes"] + 64, bool)
    for s in segs:
        seg_by_end.setdefault(s[1] + 15, []).append(s)
        need[s[1] : s[1] + 16] = True
    gpsw = job.get("gps_windows", [])
    need_gps = {}
    for wid, a, b in gpsw:
        for f in range(a, b + 1):
            need_gps[f] = wid
    proxies = {wid: {} for wid, _, _ in gpsw}
    last_needed = int(max([s[1] + 15 for s in segs] + [b for _, _, b in gpsw] + [0]))

    cap = cv2.VideoCapture(job["path"])
    buf_frames, buf_H = {}, {}  # frame -> BGR img ; frame -> H(prev->this) or None
    prev_feat, prev_small, prev_half, prev_f = None, None, None, -10
    n_pairs = n_fail = 0
    out_ids, out_clips, out_boxes, out_ok = [], [], [], []
    f = -1
    t0 = time.time()
    while f < last_needed:
        f += 1
        if not (need[f] or (f in need_gps)):
            if not cap.grab():
                break
            continue
        ok, img = cap.read()
        if not ok:
            break
        boxes_f = job["frame_boxes"].get(f, [])
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        small = cv2.resize(gray, (int(round(gray.shape[1] * SMALL)), int(round(gray.shape[0] * SMALL))), interpolation=cv2.INTER_AREA)
        consecutive = prev_f == f - 1
        half = None
        if f in need_gps:
            half = cv2.resize(gray, None, fx=GPS_SC, fy=GPS_SC, interpolation=cv2.INTER_AREA)
            if consecutive and need_gps.get(f - 1) == need_gps[f] and prev_half is not None:
                proxies[need_gps[f]][f] = road_proxy(prev_half, half, list(boxes_f) + list(job.get("vehicle_boxes", {}).get(f, [])))
        if need[f]:
            feat = stab.features(small, boxes_f) if stabilise else None
            if consecutive and need[f - 1] and (prev_feat is not None or not stabilise):
                Hp = stab.pair(prev_feat, feat) if stabilise else np.eye(3)
                n_pairs += 1
                if Hp is None:
                    n_fail += 1
                buf_H[f] = Hp
            else:
                buf_H[f] = np.eye(3) if not stabilise else None
            buf_frames[f] = img  # BGR; crops are converted to RGB after warping
            prev_feat = feat
        else:
            prev_feat = None
        prev_small, prev_half, prev_f = small, half, f
        # emit segments ending at f
        for sid, f0, b16, side in seg_by_end.get(f, []):
            Hc = {f: np.eye(3)}
            okseg = True
            for g in range(f, f0, -1):  # H(g-1 -> f) = H(g -> f) @ H(g-1 -> g)
                Hg = buf_H.get(g)
                if Hg is None:
                    okseg = False
                    Hg = np.eye(3)
                Hc[g - 1] = Hc[g] @ Hg
            sb = np.zeros((16, 4), np.float32)
            for k in range(16):
                x1, y1, x2, y2 = b16[k]
                c = np.float32([[x1, y1], [x2, y1], [x1, y2], [x2, y2]])[:, None]
                q = cv2.perspectiveTransform(c, Hc[f0 + k])[:, 0]
                sb[k] = [q[:, 0].min(), q[:, 1].min(), q[:, 0].max(), q[:, 1].max()]
            cx = float(((sb[:, 0] + sb[:, 2]) / 2).mean())
            cy = float(((sb[:, 1] + sb[:, 3]) / 2).mean())
            sc = CLIP / side
            C = np.array([[sc, 0, -(cx - side / 2) * sc], [0, sc, -(cy - side / 2) * sc], [0, 0, 1]])
            clip = np.empty((16, CLIP, CLIP, 3), np.uint8)
            for k in range(16):
                clip[k] = warp_crop(buf_frames[f0 + k], C @ Hc[f0 + k], side)
            out_ids.append(sid); out_clips.append(clip); out_boxes.append(sb); out_ok.append(okseg)
            if len(out_ids) >= batch:
                out_q.put(("clips", np.array(out_ids), np.stack(out_clips), np.stack(out_boxes), np.array(out_ok)))
                out_ids, out_clips, out_boxes, out_ok = [], [], [], []
        # drop old frames
        for d in [k for k in buf_frames if k < f - 16]:
            buf_frames.pop(d, None); buf_H.pop(d, None)
    cap.release()
    if out_ids:
        out_q.put(("clips", np.array(out_ids), np.stack(out_clips), np.stack(out_boxes), np.array(out_ok)))
    out_q.put(("stats", job["key"], dict(pairs=n_pairs, fail=n_fail, frames=f + 1, sec=time.time() - t0), proxies))
    return job["key"]


def _producer_loop(jobs_q, out_q, stabilise):
    while True:
        job = jobs_q.get()
        if job is None:
            out_q.put(("worker_done", None, None, None))
            return
        try:
            produce_video(job, out_q, stabilise)
        except Exception as e:  # report and continue with the next video
            import traceback

            out_q.put(("error", job["key"], traceback.format_exc(), None))
            out_q.put(("stats", job["key"], dict(pairs=0, fail=0, frames=0, sec=0, error=str(e)), {}))


def _precheck_one(args):
    path, starts, frame_boxes, n = args
    cv2.setNumThreads(1)
    stab = Stabiliser()
    cap = cv2.VideoCapture(path)
    pairs = fail = 0
    for f0 in starts:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(f0))
        prev = None
        for k in range(n):
            ok, img = cap.read()
            if not ok:
                break
            small = to_small_gray(img)
            feat = stab.features(small, frame_boxes.get(int(f0) + k, []))
            if prev is not None:
                pairs += 1
                fail += stab.pair(prev, feat) is None
            prev = feat
    cap.release()
    return pairs, fail


def precheck_stabilisation(items, workers=4, n=21):
    """items: list of (video_path, [start frames], frame_boxes). Returns (pairs, failures, rate)."""
    from multiprocessing import get_context

    with get_context("spawn").Pool(workers) as pool:
        res = pool.map(_precheck_one, [(p, s, fb, n) for p, s, fb in items])
    pairs = sum(r[0] for r in res)
    fail = sum(r[1] for r in res)
    return pairs, fail, fail / max(pairs, 1)


# ------------------------------------------------------------------------------------ V-JEPA
MEAN = np.array([0.485, 0.456, 0.406], np.float32) * 255
STD = np.array([0.229, 0.224, 0.225], np.float32) * 255


def load_vjepa(repo, ckpt, device):
    import torch

    if repo not in sys.path:
        sys.path.insert(0, repo)
    from app.vjepa_2_1.models import vision_transformer as vit

    enc = vit.vit_large(
        patch_size=16, img_size=(384, 384), num_frames=64, tubelet_size=2, use_sdpa=True, uniform_power=False,
        use_rope=True, img_temporal_dim_size=1, interpolate_rope=True,
    )
    sd = torch.load(ckpt, map_location="cpu", weights_only=True)
    key = "ema_encoder" if "ema_encoder" in sd else ("target_encoder" if "target_encoder" in sd else "encoder")
    esd = {k.replace("module.", "").replace("backbone.", ""): v for k, v in sd[key].items()}
    missing, unexpected = enc.load_state_dict(esd, strict=False)
    if missing:
        raise RuntimeError(f"missing keys {missing[:5]}")
    enc.eval().to(device)
    for p in enc.parameters():
        p.requires_grad_(False)
    return enc, key, unexpected


def dummy_encoder(device):
    """Pipeline-testing stand-in for V-JEPA (NOT used for results): fixed random projection of
    tubelet-pooled pixels and their temporal differences to 1024-d tokens."""
    import torch
    import torch.nn as nn

    class Dummy(nn.Module):
        def __init__(self):
            super().__init__()
            g = torch.Generator().manual_seed(0)
            self.register_buffer("P", torch.randn(6, 1024, generator=g))

        def forward(self, x):  # B,3,T,H,W
            p = torch.nn.functional.avg_pool3d(x.float(), (2, 16, 16))  # B,3,T/2,14,14
            d = torch.diff(p, dim=2, prepend=p[:, :, :1])
            t = torch.cat([p, d * 4], 1).flatten(2).transpose(1, 2)  # B,N,6
            return torch.tanh(t @ self.P)

    return Dummy().to(device).eval()


def pool_tokens(x, T=8, grid=14, out_hw=(2, 4)):
    import torch.nn.functional as F

    B, N, D = x.shape
    x = x.float().reshape(B, T, grid, grid, D).mean(1).permute(0, 3, 1, 2)  # temporal mean -> (B,D,14,14)
    x = F.adaptive_avg_pool2d(x, out_hw)  # 2x4 grid
    return x.flatten(2).transpose(1, 2)  # (B, 8, D)


def encode(enc, clips_u8, device, fp16=True):
    import torch

    x = torch.from_numpy(clips_u8).to(device, non_blocking=True).float()  # B,T,H,W,3
    x = (x - torch.tensor(MEAN, device=device)) / torch.tensor(STD, device=device)
    x = x.permute(0, 4, 1, 2, 3).contiguous()  # B,3,T,H,W
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=fp16):
        y = enc(x)
    return pool_tokens(y, T=clips_u8.shape[1] // 2, grid=CLIP // 16)


# ------------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", required=True)  # pickle with list of jobs + meta
    ap.add_argument("--out", required=True)
    ap.add_argument("--repo", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--gpu_batch", type=int, default=16)
    ap.add_argument("--n_cos", type=int, default=50)
    ap.add_argument("--cos_thr", type=float, default=0.999)
    ap.add_argument("--stabilise", type=int, default=1)
    ap.add_argument("--dummy", type=int, default=0, help="pipeline test only: stand-in encoder")
    a = ap.parse_args()

    import multiprocessing as mp

    import torch

    with open(a.jobs, "rb") as f:
        J = pickle.load(f)
    jobs, N = J["jobs"], J["n_segments"]
    os.makedirs(a.out, exist_ok=True)
    feats = np.lib.format.open_memmap(os.path.join(a.out, "feats_vjepa21L.npy"), mode="w+", dtype=np.float16, shape=(N, 8, 1024))
    sboxes = np.zeros((N, 16, 4), np.float32)
    stab_ok = np.zeros(N, bool)
    done = np.zeros(N, bool)

    ctx = mp.get_context("spawn")
    jobs_q, out_q = ctx.Queue(), ctx.Queue(maxsize=48)
    # biggest videos first for load balance
    for j in sorted(jobs, key=lambda j: -len(j["segs"])):
        jobs_q.put(j)
    nw = min(a.workers, len(jobs))
    for _ in range(nw):
        jobs_q.put(None)
    procs = [ctx.Process(target=_producer_loop, args=(jobs_q, out_q, bool(a.stabilise)), daemon=True) for _ in range(nw)]
    for p in procs:
        p.start()

    ngpu = max(1, torch.cuda.device_count())
    devices = [f"cuda:{i}" for i in range(ngpu)]
    models = []
    for d in devices:
        if a.dummy:
            enc, key, unexpected = dummy_encoder(d), "DUMMY", []
        else:
            enc, key, unexpected = load_vjepa(a.repo, a.ckpt, d)
        models.append(enc)
    print(f"[extract] V-JEPA 2.1 ViT-L loaded from '{key}' on {devices}; unexpected keys: {len(unexpected)}", flush=True)

    gpu_q = queue.Queue(maxsize=8)
    state = dict(fp16=True, cos=None)
    cos_done = threading.Event()
    lock = threading.Lock()
    cos_buf = []

    def consumer(i):
        enc, dev = models[i], devices[i]
        while True:
            item = gpu_q.get()
            if item is None:
                return
            ids, clips = item
            if not cos_done.is_set():
                if i == 0:
                    with torch.no_grad():
                        y16 = encode(enc, clips, dev, fp16=True)
                        y32 = encode(enc, clips, dev, fp16=False)
                    c = torch.nn.functional.cosine_similarity(y16.float(), y32.float(), dim=-1)  # B,8
                    cos_buf.extend(c.mean(1).cpu().tolist())
                    nanf = (~torch.isfinite(y16)).any().item()
                    if len(cos_buf) >= a.n_cos or nanf:
                        m = float(np.mean(cos_buf)) if not nanf else float("nan")
                        state["cos"] = dict(n=len(cos_buf), mean=m, min=float(np.min(cos_buf)), nan_in_fp16=bool(nanf))
                        state["fp16"] = bool(np.isfinite(m) and m >= a.cos_thr)
                        print(f"[extract] fp16 vs fp32 cosine on {len(cos_buf)} clips: mean={m:.6f} min={np.min(cos_buf):.6f} -> fp16={state['fp16']}", flush=True)
                        cos_done.set()
                    y = y32
                else:
                    cos_done.wait()
                    y = encode(enc, clips, dev, fp16=state["fp16"])
            else:
                y = encode(enc, clips, dev, fp16=state["fp16"])
            y = y.half().cpu().numpy()
            with lock:
                feats[ids] = y
                done[ids] = True

    threads = [threading.Thread(target=consumer, args=(i,), daemon=True) for i in range(ngpu)]
    for t in threads:
        t.start()

    stats, proxies, errors = {}, {}, []
    finished = 0
    t0 = time.time()
    pend_ids, pend_clips = [], []
    last_log = 0
    n_recv = 0
    while finished < nw:
        msg = out_q.get()
        kind = msg[0]
        if kind == "clips":
            _, ids, clips, sb, okf = msg
            sboxes[ids] = sb
            stab_ok[ids] = okf
            pend_ids.append(ids); pend_clips.append(clips)
            n_recv += len(ids)
            if sum(len(x) for x in pend_ids) >= a.gpu_batch:
                gpu_q.put((np.concatenate(pend_ids), np.concatenate(pend_clips)))
                pend_ids, pend_clips = [], []
        elif kind == "stats":
            stats[msg[1]] = msg[2]
            proxies.update({f"{msg[1]}|{k}": v for k, v in (msg[3] or {}).items()})
            print(f"[extract] video {msg[1]} done: {msg[2]}", flush=True)
        elif kind == "error":
            errors.append((msg[1], msg[2]))
            print(f"[extract] ERROR in {msg[1]}:\n{msg[2]}", flush=True)
        elif kind == "worker_done":
            finished += 1
        if time.time() - last_log > 120:
            el = time.time() - t0
            print(f"[extract] {n_recv}/{N} clips received, {int(done.sum())} encoded, {el/60:.1f} min, {n_recv/max(el,1):.1f} clips/s", flush=True)
            last_log = time.time()
    if pend_ids:
        gpu_q.put((np.concatenate(pend_ids), np.concatenate(pend_clips)))
    for _ in threads:
        gpu_q.put(None)
    for t in threads:
        t.join()
    for p in procs:
        p.join(timeout=10)
    feats.flush()
    np.save(os.path.join(a.out, "seg_boxes_stab.npy"), sboxes)
    np.save(os.path.join(a.out, "seg_stab_ok.npy"), stab_ok)
    np.save(os.path.join(a.out, "seg_done.npy"), done)
    tp = sum(s.get("pairs", 0) for s in stats.values())
    tf = sum(s.get("fail", 0) for s in stats.values())
    summary = dict(
        n_segments=N, n_encoded=int(done.sum()), minutes=(time.time() - t0) / 60, fp16=state["fp16"], cos_check=state["cos"],
        stab_pairs=tp, stab_fail=tf, stab_fail_rate=tf / max(tp, 1), per_video=stats, errors=[e[0] for e in errors],
        stabilise=bool(a.stabilise),
    )
    with open(os.path.join(a.out, "extract_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(a.out, "gps_proxies.pkl"), "wb") as f:
        pickle.dump(proxies, f)
    print(f"[extract] finished: {summary['n_encoded']}/{N} encoded in {summary['minutes']:.1f} min; stab fail rate {summary['stab_fail_rate']:.3f}", flush=True)


if __name__ == "__main__":
    main()
