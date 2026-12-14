"""Extract PIEPredict-style 'context pad_resize' VGG16 features for every annotated (pedestrian, frame) of set03.
Crop procedure copied from PIEPredict/utils.py + pie_intent.load_images_and_process (read-only; not executed):
  jitter_bbox(enlarge, 2) -> squarify(1) -> int -> PIL crop -> img_pad(pad_resize, 224, NEAREST) -> caffe preprocess -> VGG16 block5_pool.
Output per video: data_pie/feats/<video>_feat.npy (N,7,7,512 float16) and <video>_idx.npy (N,2: pid_code, frame).
"""
import os, sys, pickle, time, threading, queue
import numpy as np, cv2, torch
from PIL import Image
sys.path.insert(0, os.path.dirname(__file__))
from vgg_port import VGG16, preprocess

ROOT = r"C:\Users\Siddhesh\OneDrive\Desktop\Sweden\Final\pilot"
VID = os.path.join(ROOT, "data_pie", "set03_videos")
OUT = os.path.join(ROOT, "data_pie", "feats"); os.makedirs(OUT, exist_ok=True)
W_IMG, H_IMG = 1920, 1080


def jitter_enlarge(b, ratio=2):
    b = [float(x) for x in b]
    bw, bh = b[2] - b[0], b[3] - b[1]
    wc, hc = bw * ratio, bh * ratio
    if wc < hc: hc = wc
    else: wc = hc
    b[0] = b[0] - wc // 2; b[1] = b[1] - hc // 2
    b[2] = b[2] + wc // 2; b[3] = b[3] + hc // 2
    if b[0] < 0: b[0] = 0.0
    if b[1] < 0: b[1] = 0.0
    if b[2] >= W_IMG: b[2] = W_IMG - 1
    if b[3] >= H_IMG: b[3] = H_IMG - 1
    return b


def squarify1(b, img_width):
    width = abs(b[0] - b[2]); height = abs(b[1] - b[3])
    wc = height * 1 - width
    b[0] = b[0] - wc / 2; b[2] = b[2] + wc / 2
    if b[0] < 0: b[0] = 0
    if b[2] > img_width:
        b[0] = b[0] - b[2] + img_width; b[2] = img_width
    return b


def crop_224(img_rgb, bbox):
    b = squarify1(jitter_enlarge(bbox), W_IMG)
    b = list(map(int, b[0:4]))
    im = Image.fromarray(img_rgb).crop(b)
    size = 224
    ratio = float(size) / max(im.size)
    nsz = (int(im.size[0] * ratio), int(im.size[1] * ratio))
    im = im.resize(nsz, Image.NEAREST)
    pad = Image.new("RGB", (size, size))
    pad.paste(im, ((size - nsz[0]) // 2, (size - nsz[1]) // 2))
    return np.asarray(pad)


def run_video(video, tracks, net, dev, half=True):
    path = os.path.join(VID, video + ".mp4")
    need = {}
    for ti, t in enumerate(tracks):
        for k, f in enumerate(t["frames"]):
            need.setdefault(int(f), []).append((ti, k))
    maxf = max(need)
    pid_codes = {t["pid"]: i for i, t in enumerate(tracks)}
    q = queue.Queue(maxsize=8)

    def producer():
        cap = cv2.VideoCapture(path); f = 0; buf = []; meta = []
        while f <= maxf:
            ok, fr = cap.read()
            if not ok: break
            if f in need:
                rgb = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
                for ti, k in need[f]:
                    buf.append(crop_224(rgb, tracks[ti]["bbox"][k])); meta.append((ti, f))
                    if len(buf) == 64:
                        q.put((np.stack(buf), meta)); buf, meta = [], []
            f += 1
        if buf: q.put((np.stack(buf), meta))
        q.put(None); cap.release()

    th = threading.Thread(target=producer, daemon=True); th.start()
    feats, idx = [], []
    t0 = time.time(); n = 0
    while True:
        item = q.get()
        if item is None: break
        arr, meta = item
        x = preprocess(arr).to(dev)
        with torch.no_grad():
            if half:
                with torch.autocast("cuda", dtype=torch.float16): y = net(x)
            else: y = net(x)
        feats.append(y.permute(0, 2, 3, 1).float().cpu().numpy().astype(np.float16))
        idx += [(pid_codes[tracks[ti]["pid"]], f) for ti, f in meta]
        n += len(meta)
        if (n // 64) % 100 == 0: print(video, n, f"{n/(time.time()-t0):.0f}/s", flush=True)
    np.save(os.path.join(OUT, video + "_feat.npy"), np.concatenate(feats))
    np.save(os.path.join(OUT, video + "_idx.npy"), np.array(idx, np.int32))
    pickle.dump({i: p for p, i in pid_codes.items()}, open(os.path.join(OUT, video + "_pids.pkl"), "wb"))
    print("done", video, n, f"{time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    tr = pickle.load(open(os.path.join(ROOT, "work", "tracks.pkl"), "rb"))["pie"]
    by = {}
    for t in tr:
        if t["set"] == "set03": by.setdefault(t["video"], []).append(t)
    dev = "cpu"; torch.set_num_threads(12)   # CPU only by request; fp32
    net = VGG16(os.path.join(ROOT, "data_pie", "weights", "vgg16_notop.h5")).to(dev).eval()
    log = os.path.join(ROOT, "data_pie", "dl_log.txt")
    todo = sorted(by) if len(sys.argv) < 2 else sys.argv[1:]
    for v in todo:
        if os.path.exists(os.path.join(OUT, v + "_feat.npy")): continue
        while True:   # wait until the download script has logged this video as complete
            if os.path.exists(log) and (v + ".mp4") in open(log).read(): break
            time.sleep(20)
        run_video(v, by[v], net, dev, half=False)
