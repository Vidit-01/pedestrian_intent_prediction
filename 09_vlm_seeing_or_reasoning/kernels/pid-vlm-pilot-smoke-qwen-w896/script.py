# ==== pidvlm.py : shared code for the PID-VLM pilot (samples, renderer, prompt) ====
# Tested locally; inlined verbatim into the Kaggle kernels by build_kernels.py.
import json, os, random, zlib
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict

import numpy as np
import cv2

SPLITS = {"train": ["set01", "set02", "set04"], "val": ["set05", "set06"], "test": ["set03"]}
OBS, TTE_MIN, TTE_MAX, PRE = 16, 30, 60, 30
OVERLAP = 0.6                                   # Kotseruba configs_default.yaml: 0.6 for PIE
TTE_STEP = max(1, int((1 - OVERLAP) * OBS))     # = 6 -> TTE in {30,36,...,60}, as action_predict.get_data_sequence
IMG_W, IMG_H = 1920, 1080
SEED = 0

# ------------------------------------------------------------------ prompt (pilot.md §3)
SYSTEM = "You are the perception module of a car with a front-facing camera."
SPEED_TMPL = "Over the last 0.5 seconds, the car's speed changed from {v0:.0f} km/h to {v1:.0f} km/h."
QUESTION = "Will this pedestrian start crossing the road in front of the car within the next 2 seconds?"


def user_text(speed, order, v0=None, v1=None):
    """order 'YN' -> 'Options: Yes / No', 'NY' -> 'Options: No / Yes'."""
    lines = ["The pedestrian of interest is marked with a red box."]
    if speed:
        lines.append(SPEED_TMPL.format(v0=v0, v1=v1))
    lines.append(QUESTION)
    a, b = ("Yes", "No") if order == "YN" else ("No", "Yes")
    lines.append(f"Options: {a} / {b}. Answer with one word.")
    return "\n".join(lines)


# ------------------------------------------------------------------ local annotation parser
# Mirrors PIE.generate_database fields used here. Used only for local testing; on Kaggle the
# official pie_data.PIE.generate_database() is used and compared with this parser.
_CROSS = {"not-crossing": 0, "crossing": 1, "crossing-irrelevant": -1}
_CROSSING = {"not-crossing": 0, "crossing": 1, "irrelevant": -1}


def load_db_local(root, sets):
    db = {}
    for s in sets:
        db[s] = {}
        adir = os.path.join(root, "annotations", s)
        for fn in sorted(os.listdir(adir)):
            if not fn.endswith("_annt.xml"):
                continue
            v = fn.replace("_annt.xml", "")
            tree = ET.parse(os.path.join(adir, fn))
            peds = {}
            for t in tree.findall("./track"):
                if t.get("label") != "pedestrian":
                    continue
                boxes = t.findall("./box")
                pid = boxes[0].find('./attribute[@name="id"]').text
                d = {"frames": [], "bbox": [], "behavior": {"cross": []}}
                for b in boxes:
                    if int(b.get("outside")) == 1:
                        continue
                    d["bbox"].append([float(b.get(k)) for k in ("xtl", "ytl", "xbr", "ybr")])
                    d["frames"].append(int(b.get("frame")))
                    d["behavior"]["cross"].append(_CROSS[b.find('./attribute[@name="cross"]').text])
                peds[pid] = d
            at = ET.parse(os.path.join(root, "annotations_attributes", s, v + "_attributes.xml"))
            for p in at.findall("./pedestrian"):
                a = {}
                for k, val in p.items():
                    if "id" in k:
                        continue
                    try:
                        a[k] = float(val) if k == "intention_prob" else int(val)
                    except ValueError:
                        a[k] = _CROSSING[val] if k == "crossing" else val
                if p.get("id") in peds:
                    peds[p.get("id")]["attributes"] = a
            veh = {}
            for f in ET.parse(os.path.join(root, "annotations_vehicle", s, v + "_obd.xml")).findall("./frame"):
                veh[int(f.get("id"))] = {k: float(x) for k, x in f.attrib.items() if k != "id"}
            db[s][v] = {"ped_annotations": peds, "vehicle_annotations": veh}
    return db


# ------------------------------------------------------------------ samples
def _speed_fields(speed, f0, f1):
    traj = [speed.get(f) for f in range(f0 - PRE, f1 + 1)]       # 30 pre-frames + 16 window = 46 values
    win = [speed.get(f) for f in range(f0, f1 + 1)]
    ok = [x for x in traj if x is not None]
    okw = [x for x in win if x is not None]
    return dict(speed_traj=traj, v0=speed.get(f0), v1=speed.get(f1),
                v_mean=(sum(okw) / len(okw)) if okw else None,
                v_range_win_pre=(max(ok) - min(ok)) if ok else None,
                speed_missing=sum(x is None for x in traj))


def _row(s, v, pid, p, i, by_frame, speed, **extra):
    frames, boxes, a = p["frames"], p["bbox"], p["attributes"]
    win = frames[i:i + OBS]
    r = dict(set=s, video=v, ped=pid, label=int(a["crossing"] > 0), crossing_attr=a["crossing"],
             irrelevant=int(a["crossing"] == -1), f0=win[0], f1=win[-1], frames=win,
             contiguous=int(win[-1] - win[0] == OBS - 1),
             boxes=[list(map(float, b)) for b in boxes[i:i + OBS]],
             others={str(f): [list(map(float, b)) for q, b in by_frame[f] if q != pid] for f in win},
             intention=a.get("intention_prob"), crossing_point=a.get("crossing_point"),
             track_start=frames[0], track_end=frames[-1], track_len=len(frames))
    r.update(_speed_fields(speed, win[0], win[-1]))
    r.update(extra)
    return r


def _video_index(vid):
    speed = {int(f): d["OBD_speed"] for f, d in vid["vehicle_annotations"].items()}
    by_frame = defaultdict(list)
    for pid, p in vid["ped_annotations"].items():
        for f, b in zip(p["frames"], p["bbox"]):
            by_frame[f].append((pid, b))
    return speed, by_frame


def build_s1(db, sets, seed=SEED):
    """Event-anchored windows exactly as Kotseruba's action_predict.get_data_sequence on top of
    pie_data._get_crossing (seq_type='crossing'): track truncated at crossing_point (inclusive), length L;
    window start i in range(L-16-60, L-16-30+1, 6); tte = L-(i+16). Irrelevant pedestrians (crossing=-1)
    are kept with label 0, as in the generator (activities = crossing > 0). Windows with i<0 (which the
    benchmark would slice with negative indices) are dropped and logged. One window per track, seed 0."""
    rng, log, rows = random.Random(seed), Counter(), []
    for s in sets:
        for v, vid in sorted(db[s].items()):
            speed, by_frame = _video_index(vid)
            for pid, p in sorted(vid["ped_annotations"].items()):
                a, frames = p["attributes"], p["frames"]
                cp = a.get("crossing_point")
                if cp not in frames:
                    log["cp_not_in_track"] += 1
                    continue
                if a["crossing"] != 1:     # PIE README: non-crosser crossing_point = last frame - 3 (check)
                    log[f"noncross_cp_minus_last={cp - frames[-1]}"] += 1
                L = frames.index(cp) + 1
                cands = []
                for i in range(L - OBS - TTE_MAX, L - OBS - TTE_MIN + 1, TTE_STEP):
                    if i < 0:
                        log["neg_start_window_dropped"] += 1
                        continue
                    cands.append(i)
                if not cands:
                    log["no_valid_window"] += 1
                    continue
                i = rng.choice(cands)
                row = _row(s, v, pid, p, i, by_frame, speed, tte=L - (i + OBS), event=cp,
                           n_cands=len(cands))
                log["noncontiguous_window"] += 1 - row["contiguous"]
                rows.append(row)
    return rows, log


def build_s2(db, sets, seed=SEED, nbins=10):
    """Phase-matched windows (pilot.md §1, our approximation of Shekh et al.).
    Candidate windows: 16 consecutive annotated frames ending at or before crossing_point and containing
    no frame with behaviour cross == 1. Positives: the latest candidate. r = (end frame - track start) /
    track length (frames). Non-crossers: draw a bin from the positives' r histogram (10 equal bins, seed 0),
    choose uniformly among the track's candidates in that bin; if the drawn bin is empty for this track,
    redraw among the bins where the track has candidates (weights = positives' histogram); drop the track
    if none of its candidate bins has positive mass."""
    log, pos_rows, neg_tracks = Counter(), [], []
    for s in sets:
        for v, vid in sorted(db[s].items()):
            speed, by_frame = _video_index(vid)
            for pid, p in sorted(vid["ped_annotations"].items()):
                a, frames, cross = p["attributes"], p["frames"], p["behavior"]["cross"]
                cp = a.get("crossing_point")
                if cp not in frames:
                    log["cp_not_in_track"] += 1
                    continue
                L = frames.index(cp) + 1
                T = frames[-1] - frames[0] + 1
                cands = []
                for i in range(0, L - OBS + 1):
                    if any(c == 1 for c in cross[i:i + OBS]):
                        continue
                    end = frames[i + OBS - 1]
                    cands.append((i, (end - frames[0]) / T))
                if not cands:
                    log["s2_no_valid_window"] += 1
                    continue
                if a["crossing"] == 1:
                    i, r = cands[-1]
                    pos_rows.append(_row(s, v, pid, p, i, by_frame, speed, r=r, event=cp,
                                         tte=cp - frames[i + OBS - 1], n_cands=len(cands)))
                else:
                    neg_tracks.append((s, v, pid, p, cands, by_frame, speed))
    hist = np.histogram([r["r"] for r in pos_rows], bins=nbins, range=(0, 1))[0].astype(float)
    rng = random.Random(seed)
    rows = list(pos_rows)
    for s, v, pid, p, cands, by_frame, speed in neg_tracks:
        binof = lambda r: min(int(r * nbins), nbins - 1)
        b = rng.choices(range(nbins), weights=hist)[0]
        inb = [c for c in cands if binof(c[1]) == b]
        if not inb:
            avail = sorted({binof(c[1]) for c in cands})
            w = [hist[k] for k in avail]
            if sum(w) == 0:
                log["s2_neg_dropped_no_bin_mass"] += 1
                continue
            b = rng.choices(avail, weights=w)[0]
            inb = [c for c in cands if binof(c[1]) == b]
            log["s2_neg_bin_redrawn"] += 1
        i, r = rng.choice(inb)
        cp = p["attributes"]["crossing_point"]
        rows.append(_row(s, v, pid, p, i, by_frame, speed, r=r, event=cp,
                         tte=cp - p["frames"][i + OBS - 1], n_cands=len(cands)))
    rows.sort(key=lambda r: (r["set"], r["video"], r["ped"]))
    log["s2_pos_r_hist"] = hist.astype(int).tolist()
    return rows, log


def smoke_subset(rows, n=40, frac_pos=0.3, seed=SEED):
    """First n S1 tracks after a seeded shuffle, stratified to ~30% positives."""
    order = list(range(len(rows)))
    random.Random(seed).shuffle(order)
    npos = round(n * frac_pos)
    pos = [k for k in order if rows[k]["label"] == 1][:npos]
    neg = [k for k in order if rows[k]["label"] == 0][:n - len(pos)]
    return sorted(rows[k]["ped"] for k in pos + neg)


# ------------------------------------------------------------------ geometry / renderer
RED = (0, 0, 255)          # BGR
GRAY = 128


def canvas_hw(width):
    return round(IMG_H * width / IMG_W), width     # 672 -> 378, 896 -> 504


def _scale_box(b, sc):
    return [b[0] * sc, b[1] * sc, b[2] * sc, b[3] * sc]


def expand_box(b, f=1.10):
    cx, cy, w, h = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2, b[2] - b[0], b[3] - b[1]
    return [cx - f * w / 2, cy - f * h / 2, cx + f * w / 2, cy + f * h / 2]


def _ibox(b, H, W):
    x1, y1 = max(0, int(np.floor(b[0]))), max(0, int(np.floor(b[1])))
    x2, y2 = min(W, int(np.ceil(b[2]))), min(H, int(np.ceil(b[3])))
    return x1, y1, x2, y2


def fill_ring_mean(img, b, ring):
    """Fill box b (float, canvas px) with the per-channel mean of a `ring`-px band around it."""
    H, W = img.shape[:2]
    x1, y1, x2, y2 = _ibox(b, H, W)
    if x2 <= x1 or y2 <= y1:
        return img
    X1, Y1, X2, Y2 = max(0, x1 - ring), max(0, y1 - ring), min(W, x2 + ring), min(H, y2 + ring)
    m = np.ones((Y2 - Y1, X2 - X1), bool)
    m[y1 - Y1:y2 - Y1, x1 - X1:x2 - X1] = False
    region = img[Y1:Y2, X1:X2]
    mean = region[m].reshape(-1, 3).mean(0) if m.any() else np.full(3, GRAY)
    img[y1:y2, x1:x2] = np.round(mean).astype(np.uint8)
    return img


def draw_box(img, b, color=RED, th=2):
    cv2.rectangle(img, (int(round(b[0])), int(round(b[1]))), (int(round(b[2])), int(round(b[3]))), color, th)
    return img


def _overlap(a, b):
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def area_offsets(row, width, k=3, seed=SEED, margin=3, tries=5000):
    """K seeded per-track offsets (dx, dy) in canvas px. The shifted expanded target box must stay inside the
    frame and must not overlap the (expanded + margin) target box or any other annotated pedestrian box,
    in all 16 frames. Returns (offsets, n_tries_used)."""
    H, W = canvas_hw(width)
    sc = width / IMG_W
    tb = [expand_box(_scale_box(b, sc)) for b in row["boxes"]]
    keep_out = [[[t[0] - margin, t[1] - margin, t[2] + margin, t[3] + margin]] +
                [_scale_box(o, sc) for o in row["others"][str(f)]] for t, f in zip(tb, row["frames"])]
    dx_lo, dx_hi = -min(t[0] for t in tb), W - max(t[2] for t in tb)
    dy_lo, dy_hi = -min(t[1] for t in tb), H - max(t[3] for t in tb)
    if dx_lo > dx_hi or dy_lo > dy_hi:
        return [], 0
    rng = random.Random(zlib.crc32(f"{seed}|{row['ped']}|{width}".encode()))
    out = []
    for n in range(1, tries + 1):
        dx, dy = rng.uniform(dx_lo, dx_hi), rng.uniform(dy_lo, dy_hi)
        ok = True
        for t, ko in zip(tb, keep_out):
            p = [t[0] + dx, t[1] + dy, t[2] + dx, t[3] + dy]
            if any(_overlap(p, q) for q in ko):
                ok = False
                break
        if ok:
            out.append((dx, dy))
            if len(out) == k:
                return out, n
    return out, tries


def render(frames_bgr, row, kind, width, offset=None):
    """frames_bgr: list of 16 canvas-size BGR uint8 images (already resized to `width`).
    kind in {'full','gray','pedmask','areamask'}. Returns list of 16 BGR images."""
    H, W = canvas_hw(width)
    sc = width / IMG_W
    ring = max(1, round(10 * width / 672))
    out = []
    for k, img in enumerate(frames_bgr):
        assert img.shape[:2] == (H, W), (img.shape, H, W)
        tb = _scale_box(row["boxes"][k], sc)
        if kind == "gray":
            out.append(np.full((H, W, 3), GRAY, np.uint8))
            continue
        im = img.copy()
        if kind == "pedmask":
            fill_ring_mean(im, expand_box(tb), ring)
        elif kind == "areamask":
            e = expand_box(tb)
            fill_ring_mean(im, [e[0] + offset[0], e[1] + offset[1], e[2] + offset[0], e[3] + offset[1]], ring)
        elif kind != "full":
            raise ValueError(kind)
        out.append(draw_box(im, tb))
    return out


def load_frames(frame_dir, row, width):
    d = os.path.join(frame_dir, f"w{width}", row["set"], row["video"])
    imgs = [cv2.imread(os.path.join(d, f"{f:05d}.jpg")) for f in row["frames"]]
    missing = [f for f, im in zip(row["frames"], imgs) if im is None]
    if missing:
        raise FileNotFoundError(f"{row['ped']}: missing frames {missing[:5]} in {d}")
    return imgs


def contact_sheet(imgs, cols=4, label=None, scale=0.5):
    th = [cv2.resize(i, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) for i in imgs]
    while len(th) % cols:
        th.append(np.zeros_like(th[0]))
    sheet = cv2.vconcat([cv2.hconcat(th[r:r + cols]) for r in range(0, len(th), cols)])
    if label:
        cv2.putText(sheet, label, (5, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    return sheet


# ------------------------------------------------------------------ scoring jobs
# condition -> (sample set, rendering, speed sentence on?)
CONDITIONS = {
    "C1": ("S1", "full", True), "C2": ("S1", "full", False),
    "C3": ("S1", "gray", True), "C4": ("S1", "gray", False),
    "C5": ("S1", "pedmask", True), "C6": ("S1", "areamask", True),
    "C7": ("S2", "full", True), "C8": ("S2", "full", False),
}


def make_jobs(s1_rows, s2_rows, width, peds=None, k_area=3):
    """One job = (track, condition, area-offset index, order). Grouped per (sample, rendering)."""
    jobs, notes = [], Counter()
    by = {"S1": {r["ped"]: r for r in s1_rows}, "S2": {r["ped"]: r for r in s2_rows}}
    for samp in ("S1", "S2"):
        for ped, row in sorted(by[samp].items()):
            if peds is not None and ped not in peds:
                continue
            offs = None
            for cond, (cs, kind, spd) in CONDITIONS.items():
                if cs != samp:
                    continue
                if spd and (row["v0"] is None or row["v1"] is None):
                    notes[f"{cond}_no_speed"] += 1
                    continue
                if kind == "areamask":
                    if offs is None:
                        offs, _ = area_offsets(row, width, k=k_area)
                    if len(offs) < k_area:
                        notes["C6_short_offsets"] += 1
                    reps = [(j, o) for j, o in enumerate(offs)]
                else:
                    reps = [(-1, None)]
                for j, o in reps:
                    for order in ("YN", "NY"):
                        jobs.append(dict(sample=samp, ped=ped, cond=cond, kind=kind, speed=spd,
                                         area_idx=j, offset=o, order=order))
    return jobs, notes


MODE = "smoke"
WIDTH = 896
FAMILY = "qwen"
IVL_SIZE = 448
MODEL_ID = "Qwen/Qwen2.5-VL-3B-Instruct"
MODEL_REV = "66285546d2b821cf421d4f5eb2576359d3770cd3"
DETERMINISM_N = 10

# ==== score_main.py : Kaggle GPU kernel (T4 x2). Zero-shot logit scoring, pilot.md §2-§4 ====
# Header constants MODE / WIDTH / FAMILY / MODEL_ID / MODEL_REV / IVL_SIZE / DETERMINISM_N are injected by build_kernels.py.
import glob, json, os, subprocess, sys, time
import multiprocessing as mp
from collections import Counter, defaultdict

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==4.51.3", "accelerate==1.6.0"],
               check=True)
import torch  # noqa: E402  (CUDA is not initialised in the parent: workers are forked)

OUT = "/kaggle/working"


def say(*a):
    print(*a, flush=True)


src = sorted(glob.glob("/kaggle/input/**/samples_val_S1.jsonl", recursive=True), key=len)[0]
DATA = os.path.dirname(src)
FR = "/tmp/frames_root"
if not os.path.isdir(os.path.join(FR, "frames")):
    os.makedirs(FR, exist_ok=True)
    subprocess.run(["tar", "-xf", os.path.join(DATA, "frames.tar"), "-C", FR], check=True)
FR = os.path.join(FR, "frames")
s1 = [json.loads(l) for l in open(os.path.join(DATA, "samples_val_S1.jsonl"))]
s2 = [json.loads(l) for l in open(os.path.join(DATA, "samples_val_S2.jsonl"))]
smoke = set(json.load(open(os.path.join(DATA, "smoke_peds.json"))))
ROWS = {"S1": {r["ped"]: r for r in s1}, "S2": {r["ped"]: r for r in s2}}

if MODE == "smoke":
    jobs, notes = make_jobs(s1, s2, WIDTH, peds=smoke)
else:
    jobs, notes = make_jobs(s1, s2, WIDTH)
say(f"MODE={MODE} WIDTH={WIDTH} jobs={len(jobs)} notes={dict(notes)} by cond={dict(Counter(j['cond'] for j in jobs))}")

# shard by track (all renderings of one track stay in one worker)
NGPU = len(subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout.strip().splitlines())
peds = sorted({(j["sample"], j["ped"]) for j in jobs})
owner = {p: k % max(NGPU, 1) for k, p in enumerate(peds)}


def key(j):
    return f"{j['sample']}|{j['ped']}|{j['cond']}|{j['area_idx']}|{j['order']}"


def load_model(dev):
    if FAMILY == "qwen":
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            MODEL_ID, revision=MODEL_REV, torch_dtype=torch.float16, attn_implementation="sdpa").to(dev).eval()
        proc = AutoProcessor.from_pretrained(MODEL_ID, revision=MODEL_REV)
        return model, proc
    # InternVL3 (remote code, pinned revision). Official video protocol: each frame resized to 448x448,
    # one tile per frame (max_num=1), prompt "Frame{i}: <image>\n" x 16 + question.
    from transformers import AutoModel, AutoTokenizer
    model = AutoModel.from_pretrained(MODEL_ID, revision=MODEL_REV, torch_dtype=torch.float16, low_cpu_mem_usage=True,
                                      use_flash_attn=False, trust_remote_code=True).to(dev).eval()
    tok = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REV, trust_remote_code=True, use_fast=False)
    model.img_context_token_id = tok.convert_tokens_to_ids("<IMG_CONTEXT>")
    # fp16 + eager attention gives NaN from LM layer 0 (Q.K overflow; Qwen2.5 LLM). SDPA scales q,k before the
    # product and is finite (checked locally on 2 smoke tracks); same attention as the Qwen2.5-VL scorer.
    model.language_model.config._attn_implementation = "sdpa"
    return model, tok


def tokenizer_of(proc):
    return proc.tokenizer if FAMILY == "qwen" else proc


def vision_modules(model):
    return [model.visual] if FAMILY == "qwen" else [model.vision_model, model.mlp1]


def token_ids(proc):
    tok = tokenizer_of(proc)
    ids = {w: tok.encode(w, add_special_tokens=False) for w in ("Yes", "No", " Yes", " No")}
    return ids


def build_inputs(proc, frames_bgr, text, dev):
    import numpy as np
    if FAMILY == "qwen":
        vid = np.stack([f[:, :, ::-1] for f in frames_bgr])          # BGR -> RGB, (16,H,W,3) uint8
        msgs = [{"role": "system", "content": [{"type": "text", "text": SYSTEM}]},
                {"role": "user", "content": [{"type": "video"}, {"type": "text", "text": text}]}]
        chat = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = proc(text=[chat], videos=[vid], fps=30.0, return_tensors="pt")
        return chat, inp.to(dev)
    import copy
    import torchvision.transforms as T
    from PIL import Image
    from torchvision.transforms.functional import InterpolationMode
    tf = T.Compose([T.Resize((IVL_SIZE, IVL_SIZE), interpolation=InterpolationMode.BICUBIC), T.ToTensor(),
                    T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))])
    pv = torch.stack([tf(Image.fromarray(np.ascontiguousarray(f[:, :, ::-1]))) for f in frames_bgr])
    question = "".join(f"Frame{i + 1}: <image>\n" for i in range(len(frames_bgr))) + text
    tpl = copy.deepcopy(MODEL_HOLDER["model"].conv_template)
    tpl.system_message = SYSTEM
    tpl.append_message(tpl.roles[0], question)
    tpl.append_message(tpl.roles[1], None)
    chat = tpl.get_prompt()
    query = chat
    for _ in range(len(frames_bgr)):
        query = query.replace("<image>", "<img>" + "<IMG_CONTEXT>" * MODEL_HOLDER["model"].num_image_token + "</img>", 1)
    enc = proc(query, return_tensors="pt")
    return chat, {"input_ids": enc["input_ids"].to(dev), "attention_mask": enc["attention_mask"].to(dev),
                  "pixel_values": pv.to(dev)}


def forward_logits(model, inp):
    if FAMILY == "qwen":
        return model(**inp).logits[0, -1]
    vdt = next(model.vision_model.parameters()).dtype
    vit = model.extract_feature(inp["pixel_values"].to(vdt))
    ids = inp["input_ids"]
    emb = model.language_model.get_input_embeddings()(ids)
    B, N, C = emb.shape
    emb = emb.reshape(B * N, C)
    sel = ids.reshape(-1) == model.img_context_token_id
    assert int(sel.sum()) == vit.shape[0] * vit.shape[1], (int(sel.sum()), tuple(vit.shape))
    emb[sel] = vit.reshape(-1, C).to(emb.dtype)
    return model.language_model(inputs_embeds=emb.reshape(B, N, C), attention_mask=inp["attention_mask"]).logits[0, -1]


def score(model, proc, frames_bgr, text, dev, yes_id, no_id):
    chat, inp = build_inputs(proc, frames_bgr, text, dev)
    torch.cuda.synchronize(dev)
    t0 = time.time()
    with torch.inference_mode():
        logits = forward_logits(model, inp).float()
    torch.cuda.synchronize(dev)
    dt = time.time() - t0
    lp = logits.log_softmax(-1)
    top = int(lp.argmax())
    return dict(s=float(lp[yes_id] - lp[no_id]), lp_yes=float(lp[yes_id]), lp_no=float(lp[no_id]),
                mass=float(lp[yes_id].exp() + lp[no_id].exp()), top_id=top,
                top_tok=tokenizer_of(proc).decode([top]), nan=bool(torch.isnan(logits).any()),
                secs=dt, n_tok=int(inp["input_ids"].shape[1])), chat, inp


MODEL_HOLDER = {}


def worker(k):
    dev = torch.device(f"cuda:{k}")
    model, proc = load_model(dev)
    MODEL_HOLDER["model"] = model
    ids = token_ids(proc)
    assert len(ids["Yes"]) == 1 and len(ids["No"]) == 1, ids   # else the sequence scorer is needed
    yes_id, no_id = ids["Yes"][0], ids["No"][0]
    path = os.path.join(OUT, f"scores_shard{k}.jsonl")
    done = set()
    if os.path.exists(path):
        done = {json.loads(l)["key"] for l in open(path)}
    mine = [j for j in jobs if owner[(j["sample"], j["ped"])] == k and key(j) not in done]
    say(f"[gpu{k}] {len(mine)} jobs to run, {len(done)} already done")
    cache = {}
    fh = open(path, "a")
    t_start = time.time()
    for n, j in enumerate(mine):
        row = ROWS[j["sample"]][j["ped"]]
        rk = (j["sample"], j["ped"], j["kind"], j["area_idx"])
        if rk not in cache:
            cache.clear()
            base = load_frames(FR, row, WIDTH)
            cache[rk] = render(base, row, j["kind"], WIDTH, offset=j["offset"])
        text = user_text(j["speed"], j["order"], row["v0"], row["v1"])
        res, chat, inp = score(model, proc, cache[rk], text, dev, yes_id, no_id)
        res["retry_fp32_vision"] = False
        if res["nan"]:
            # fp16 overflow (smoke run: 2/800 passes). Rescore once with the vision tower in fp32;
            # fp16 -> fp32 -> fp16 is lossless, so later passes are unaffected.
            try:
                for m in vision_modules(model):
                    m.float()
                res, chat, inp = score(model, proc, cache[rk], text, dev, yes_id, no_id)
                res["retry_fp32_vision"] = True
            except Exception as e:
                say(f"[gpu{k}] fp32-vision retry failed for {key(j)}: {e!r}")
                res["retry_fp32_vision"] = "error"
            finally:
                for m in vision_modules(model):
                    m.half()
            say(f"[gpu{k}] NaN at {key(j)} -> retry s={res['s']} nan={res['nan']}")
        if n == 0 and k == 0:
            say("=== example prompt ===\n" + chat)
            shapes = {kk: list(v.shape) for kk, v in inp.items() if hasattr(v, "shape")}
            grid = inp["video_grid_thw"].tolist() if "video_grid_thw" in inp else None
            say("input shapes", shapes, "video_grid_thw", grid, "second_per_grid_ts", inp.get("second_per_grid_ts"))
            json.dump(dict(chat=chat, video_grid_thw=grid, input_shapes=shapes, token_ids=ids,
                           n_tok=res["n_tok"]), open(os.path.join(OUT, "prompt_example.json"), "w"), indent=1)
        rec = dict(key=key(j), sample=j["sample"], ped=j["ped"], cond=j["cond"], kind=j["kind"],
                   speed=j["speed"], area_idx=j["area_idx"], order=j["order"], label=row["label"], **res)
        fh.write(json.dumps(rec) + "\n")
        fh.flush()
        if n % 100 == 0:
            el = time.time() - t_start
            say(f"[gpu{k}] {n}/{len(mine)} {el/60:.1f} min, last s={res['s']:.3f} mass={res['mass']:.3f} "
                f"top={res['top_tok']!r} {res['secs']:.2f}s/pass")
    fh.close()
    # determinism check (pilot.md §4): rescore the first DETERMINISM_N C1 jobs of this shard
    if k == 0:
        recs = [json.loads(l) for l in open(path)]
        c1 = [r for r in recs if r["cond"] == "C1"][:DETERMINISM_N]
        out = []
        for r in c1:
            row = ROWS[r["sample"]][r["ped"]]
            fr = render(load_frames(FR, row, WIDTH), row, "full", WIDTH)
            res, _, _ = score(model, proc, fr, user_text(True, r["order"], row["v0"], row["v1"]), dev, yes_id, no_id)
            out.append(dict(key=r["key"], s1=r["s"], s2=res["s"], abs_diff=abs(r["s"] - res["s"])))
        json.dump(out, open(os.path.join(OUT, "determinism.json"), "w"), indent=1)
        say("determinism max |ds| =", max(o["abs_diff"] for o in out))


if __name__ == "__main__":
    say("torch", torch.__version__, "GPUs:", subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout)
    assert NGPU >= 1, "no GPU"
    from huggingface_hub import snapshot_download
    snapshot_download(MODEL_ID, revision=MODEL_REV)            # once, before the workers fork
    import transformers
    say("transformers", transformers.__version__)
    ctx = mp.get_context("fork")
    procs = [ctx.Process(target=worker, args=(k,)) for k in range(NGPU)]
    for p in procs:
        p.start()
    for p in procs:
        p.join()
    codes = [p.exitcode for p in procs]
    say("worker exit codes", codes)
    recs = []
    for k in range(NGPU):
        pth = os.path.join(OUT, f"scores_shard{k}.jsonl")
        if os.path.exists(pth):
            recs += [json.loads(l) for l in open(pth)]
    import pandas as pd
    df = pd.DataFrame(recs)
    df.to_parquet(os.path.join(OUT, f"scores_{MODE}.parquet"))
    # ---------------- G0 summary (pipeline checks; the AUC analysis is done offline)
    import numpy as np
    s = df.groupby(["sample", "ped", "cond", "area_idx", "order"])["s"].first().unstack("order")
    summ = dict(mode=MODE, width=WIDTH, model=MODEL_ID, revision=MODEL_REV, n_passes=len(df),
                expected_passes=len(jobs), worker_exit_codes=codes,
                secs_per_pass_mean=float(df["secs"].mean()), secs_per_pass_p95=float(df["secs"].quantile(.95)),
                n_tok_mean=float(df["n_tok"].mean()), any_nan=bool(df["nan"].any()), n_nan=int(df["nan"].sum()), n_fp32_vision_retry=int((df["retry_fp32_vision"] == True).sum()) if "retry_fp32_vision" in df else 0,
                yes_no_mass_median=float(df["mass"].median()), yes_no_mass_min=float(df["mass"].min()),
                top_tokens=dict(Counter(df["top_tok"]).most_common(8)))
    c1 = df[df.cond == "C1"].groupby("ped")["s"].mean()
    summ["C1_sd_s_final"] = float(c1.std())
    summ["C1_yes_rate"] = float((c1 > 0).mean())
    summ["order_effect_mean_abs"] = float((s["YN"] - s["NY"]).abs().mean())
    if os.path.exists(os.path.join(OUT, "determinism.json")):
        summ["determinism_max_abs_ds"] = max(o["abs_diff"] for o in json.load(open(os.path.join(OUT, "determinism.json"))))
    json.dump(summ, open(os.path.join(OUT, f"g0_summary_{MODE}.json"), "w"), indent=1)
    say(json.dumps(summ, indent=1))
    cfg = dict(family=FAMILY, model_id=MODEL_ID, model_revision=MODEL_REV, dtype="float16",
               attn="sdpa" if FAMILY == "qwen" else "LM sdpa, ViT eager (use_flash_attn=False)",
               model_input=("qwen video, fps=30" if FAMILY == "qwen" else f"{IVL_SIZE}x{IVL_SIZE} per frame, 1 tile"),
               canvas=[WIDTH, canvas_hw(WIDTH)[0]], fps=30.0, n_frames=OBS, seeds=dict(samples=SEED, areamask=SEED),
               areamask_k=3, mask_expand=1.10, ring_px=round(10 * WIDTH / 672), system=SYSTEM,
               speed_sentence=SPEED_TMPL, question=QUESTION, transformers="4.51.3")
    import yaml
    yaml.safe_dump(cfg, open(os.path.join(OUT, "config.yaml"), "w"), sort_keys=False)
    say("DONE")
