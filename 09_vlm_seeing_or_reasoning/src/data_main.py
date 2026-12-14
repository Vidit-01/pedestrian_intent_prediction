# ==== data_main.py : Kaggle CPU kernel. Samples + validation checks + frame extraction + QA sheets ====
# Replaces fast_setup.py v2 stages 1-3 (see deviations.md). Videos come from the attached Kaggle dataset
# trnhuminhtr/pedestrian-intention-estimation-pie instead of the York server.
import glob, hashlib, json, os, random, subprocess, sys, time
from collections import Counter

OUT = "/kaggle/working/pie_val"
os.makedirs(OUT, exist_ok=True)
REPORT = {}


def say(*a):
    print(*a, flush=True)


def dump(name, rows):
    with open(os.path.join(OUT, name), "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")


# ---------------------------------------------------------------- 0. PIE repo (official code + annotations)
REPO = "/kaggle/working/PIE"
if not os.path.isdir(REPO):
    subprocess.run(["git", "clone", "-q", "https://github.com/aras62/PIE.git", REPO], check=True)
for z in ("annotations", "annotations_vehicle", "annotations_attributes"):
    if not os.path.isdir(os.path.join(REPO, "annotations", z)):
        subprocess.run(["unzip", "-q", "-o", f"{z}.zip"], cwd=os.path.join(REPO, "annotations"), check=True)
REPORT["pie_repo_commit"] = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True,
                                           text=True).stdout.strip()
# pie_data expects <root>/annotations/setXX, <root>/annotations_vehicle, ... -> root = REPO/annotations
PIE_ROOT = os.path.join(REPO, "annotations")
sys.path.insert(0, os.path.join(REPO, "utilities"))
from pie_data import PIE  # noqa: E402

pie = PIE(data_path=PIE_ROOT)
db = pie.generate_database()

# ---------------------------------------------------------------- 1. local parser == official database?
loc = load_db_local(PIE_ROOT, SPLITS["train"] + SPLITS["val"])
mm = Counter()
for s in loc:
    for v in loc[s]:
        for pid, p in loc[s][v]["ped_annotations"].items():
            q = db[s][v]["ped_annotations"].get(pid)
            if q is None:
                mm["missing_ped"] += 1; continue
            mm["frames"] += p["frames"] != q["frames"]
            mm["bbox"] += p["bbox"] != q["bbox"]
            mm["cross"] += p["behavior"]["cross"] != q["behavior"]["cross"]
            for k in ("crossing", "crossing_point", "intention_prob"):
                mm[k] += p["attributes"].get(k) != q["attributes"].get(k)
        sp = {f: d["OBD_speed"] for f, d in loc[s][v]["vehicle_annotations"].items()}
        sq = {f: d["OBD_speed"] for f, d in db[s][v]["vehicle_annotations"].items()}
        mm["obd_speed"] += sp != sq
REPORT["local_parser_vs_official_mismatches"] = dict(mm)
say("local parser vs official database mismatches:", dict(mm))

# ---------------------------------------------------------------- 2. samples (from the OFFICIAL database)
s1, log1 = build_s1(db, SPLITS["val"])
s2, log2 = build_s2(db, SPLITS["val"])
tr, logt = build_s1(db, SPLITS["train"])
for name, rows, log in (("val_S1", s1, log1), ("val_S2", s2, log2), ("train_S1", tr, logt)):
    pos = sum(r["label"] for r in rows)
    clips = len({(r["set"], r["video"]) for r in rows})
    info = dict(n=len(rows), pos=pos, pos_rate=round(pos / len(rows), 4), clips=clips,
                irrelevant=sum(r["irrelevant"] for r in rows),
                tracks_with_missing_speed=sum(r["speed_missing"] > 0 for r in rows),
                tte=dict(sorted(Counter(r["tte"] for r in rows).items())), log=dict(log))
    REPORT[name] = info
    say(name, json.dumps(info))


# ---------------------------------------------------------------- 3. cross-check with PIE's benchmark generator
def crosscheck(split, rows):
    opts = {"fstride": 1, "sample_type": "all", "height_rng": [0, float("inf")], "squarify_ratio": 0,
            "data_split_type": "default", "seq_type": "crossing", "min_track_size": 16,  # Kotseruba default
            "random_params": {"ratios": None, "val_data": True, "regen_data": False},
            "kfold_params": {"num_folds": 5, "fold": 1}}
    seq = pie.generate_data_trajectory_sequence(split, **opts)
    gen = {}
    for imgs, pids, act in zip(seq["image"], seq["pid"], seq["activities"]):
        pid = pids[-1][0]
        fr = [int(os.path.splitext(os.path.basename(x))[0]) for x in imgs]
        gen[pid] = (fr, act[0][0])
    ours = {r["ped"]: r for r in rows}
    common = set(ours) & set(gen)
    ev_mm = [p for p in common if ours[p]["event"] != gen[p][0][-1]]
    lab_mm = [p for p in common if ours[p]["label"] != gen[p][1]]
    # window check: our window must be one of the benchmark's candidate windows on the generator's sequence
    win_mm, tte_mm = [], []
    for p in common:
        fr = gen[p][0]
        L = len(fr)
        cand = {tuple(fr[i:i + OBS]): L - (i + OBS)
                for i in range(L - OBS - TTE_MAX, L - OBS - TTE_MIN + 1, TTE_STEP) if i >= 0}
        w = tuple(ours[p]["frames"])
        if w not in cand:
            win_mm.append(p)
        elif cand[w] != ours[p]["tte"]:
            tte_mm.append(p)
    only_gen = sorted(set(gen) - set(ours))
    # benchmark would have produced windows for these only via negative slice indices (or none at all)
    only_gen_len = Counter(min(len(gen[p][0]) // 10 * 10, 80) for p in only_gen)
    res = dict(ours=len(ours), generator=len(gen), common=len(common), event_mismatches=len(ev_mm),
               label_mismatches=len(lab_mm), window_not_in_benchmark_candidates=len(win_mm),
               tte_mismatches=len(tte_mm), only_ours=len(set(ours) - set(gen)), only_generator=len(only_gen),
               only_generator_tracklen_hist=dict(only_gen_len), examples=ev_mm[:5] + lab_mm[:5] + win_mm[:5])
    say(f"cross-check [{split}]:", json.dumps(res))
    return res


REPORT["crosscheck_val"] = crosscheck("val", s1)
REPORT["crosscheck_train"] = crosscheck("train", tr)

# ---------------------------------------------------------------- 4. S3 tau rule, smoke subset, outputs
vr = [r["v_range_win_pre"] for r in s1 if r["v_range_win_pre"] is not None]
tau = 2.0
while sum(x < tau for x in vr) / len(s1) < 0.30:
    tau += 1.0
for r in s1:
    r["S3"] = int(r["v_range_win_pre"] is not None and r["v_range_win_pre"] < tau)
REPORT["S3"] = dict(tau_kmh=tau, n=sum(r["S3"] for r in s1), frac=round(sum(r["S3"] for r in s1) / len(s1), 4),
                    pos=sum(r["S3"] * r["label"] for r in s1),
                    excluded_missing_speed=sum(r["v_range_win_pre"] is None for r in s1))
smoke = smoke_subset(s1)
REPORT["smoke"] = dict(n=len(smoke), pos=sum(r["label"] for r in s1 if r["ped"] in smoke), peds=smoke)
say("S3:", REPORT["S3"], "| smoke:", REPORT["smoke"]["n"], REPORT["smoke"]["pos"])
dump("samples_val_S1.jsonl", s1)
dump("samples_val_S2.jsonl", s2)
dump("samples_train_S1.jsonl", tr)
json.dump(smoke, open(os.path.join(OUT, "smoke_peds.json"), "w"))

import csv  # noqa: E402
for name, rows in (("samples_val_S1.csv", s1), ("samples_val_S2.csv", s2)):
    with open(os.path.join(OUT, name), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["track_id", "set", "video", "f0", "f1", "tte", "label", "irrelevant", "v0", "v1",
                    "v_range_win_pre", "S3", "r"])
        for r in rows:
            w.writerow([r["ped"], r["set"], r["video"], r["f0"], r["f1"], r["tte"], r["label"], r["irrelevant"],
                        r["v0"], r["v1"], r["v_range_win_pre"], r.get("S3", ""), r.get("r", "")])

# ---------------------------------------------------------------- 5. frame extraction (from attached clips)
hits = glob.glob("/kaggle/input/**/PIE_clips", recursive=True)
assert hits, "PIE_clips not found under /kaggle/input"
CLIPS = sorted(hits, key=len)[0]
say("clips dir:", CLIPS)
WIDTHS = (672, 896)
need = {}
for r in s1 + s2:
    need.setdefault((r["set"], r["video"]), set()).update(r["frames"])
ext = {}
for (s, v), fset in sorted(need.items()):
    dirs = {w: os.path.join(OUT, "frames", f"w{w}", s, v) for w in WIDTHS}
    for d in dirs.values():
        os.makedirs(d, exist_ok=True)
    if all(os.path.exists(f"{dirs[w]}/{f:05d}.jpg") for w in WIDTHS for f in fset):
        continue
    t0 = time.time()
    cap = cv2.VideoCapture(os.path.join(CLIPS, s, v + ".mp4"))
    n_clip = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    f, last, got = 0, max(fset), 0
    while f <= last and cap.grab():                 # 0-based sequential decode, as PIE's extractor
        if f in fset:
            ok, img = cap.retrieve()
            if ok:
                assert img.shape[:2] == (IMG_H, IMG_W), img.shape
                for w in WIDTHS:
                    h = canvas_hw(w)[0]
                    im = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
                    cv2.imwrite(f"{dirs[w]}/{f:05d}.jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 90])
                got += 1
        f += 1
    cap.release()
    n_ann = int(__import__("xml.etree.ElementTree", fromlist=["x"]).parse(
        os.path.join(PIE_ROOT, "annotations", s, v + "_annt.xml")).find("meta/task/size").text)
    ext[f"{s}/{v}"] = dict(needed=len(fset), written=got, clip_frames=n_clip, annotated_frames=n_ann,
                           secs=round(time.time() - t0))
    say(s, v, ext[f"{s}/{v}"])
REPORT["extraction"] = ext

# ---------------------------------------------------------------- 6. QA sheets (fast_setup style, 30 tracks)
FR = os.path.join(OUT, "frames")
os.makedirs(os.path.join(OUT, "qa"), exist_ok=True)
rng = random.Random(1)
for r in rng.sample(s1, 30):
    imgs = load_frames(FR, r, 672)
    sc = 672 / IMG_W
    tiles = []
    for k in (0, 5, 10, 15):
        im = imgs[k].copy()
        for b in r["others"][str(r["frames"][k])]:
            draw_box(im, [c * sc for c in b], (0, 255, 255), 1)
        draw_box(im, [c * sc for c in r["boxes"][k]])
        cv2.putText(im, f"{r['ped']} f{r['frames'][k]} y={r['label']} tte={r['tte']} irr={r['irrelevant']}",
                    (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        tiles.append(im)
    cv2.imwrite(os.path.join(OUT, "qa", f"{r['ped']}.jpg"),
                cv2.vconcat([cv2.hconcat(tiles[:2]), cv2.hconcat(tiles[2:])]))

# ---------------------------------------------------------------- 7. renderer checks on ALL tracks + visual QA
offs_stats = Counter()
area_info = {}
for r in s1:
    offs, ntries = area_offsets(r, 672)
    offs_stats[len(offs)] += 1
    e = expand_box([c * 672 / IMG_W for c in r["boxes"][-1]])
    area_info[r["ped"]] = dict(n=len(offs), tries=ntries, offsets=offs,
                               patch_area_px=round((e[2] - e[0]) * (e[3] - e[1]), 1))
REPORT["areamask_offsets_found"] = dict(offs_stats)
areas = sorted(a["patch_area_px"] for a in area_info.values())
REPORT["areamask_patch_area_px_quartiles"] = [areas[len(areas) // 4], areas[len(areas) // 2], areas[3 * len(areas) // 4]]
mags = sorted((dx * dx + dy * dy) ** 0.5 for a in area_info.values() for dx, dy in a["offsets"])
REPORT["areamask_offset_len_px_quartiles"] = [round(mags[len(mags) // 4]), round(mags[len(mags) // 2]),
                                              round(mags[3 * len(mags) // 4])]
json.dump(area_info, open(os.path.join(OUT, "areamask_offsets_w672.json"), "w"))
say("areamask offsets found per track:", dict(offs_stats), REPORT["areamask_patch_area_px_quartiles"])

os.makedirs(os.path.join(OUT, "contact_sheets"), exist_ok=True)
for r in random.Random(2).sample(s1, 20):
    imgs = load_frames(FR, r, 672)
    offs = area_info[r["ped"]]["offsets"]
    for kind in ("full", "gray", "pedmask", "areamask"):
        if kind == "areamask" and not offs:
            continue
        out = render(imgs, r, kind, 672, offset=offs[0] if kind == "areamask" else None)
        cond = {"full": "C1", "gray": "C3", "pedmask": "C5", "areamask": "C6"}[kind]
        if kind == "areamask":    # outline every offset's patch in cyan (QA only) on top of offset 0 render
            sc = 672 / IMG_W
            for dx, dy in offs:
                for im, b in zip(out, r["boxes"]):
                    e = expand_box([c * sc for c in b])
                    draw_box(im, [e[0] + dx, e[1] + dy, e[2] + dx, e[3] + dy], (255, 255, 0), 1)
        sheet = contact_sheet(out, cols=4, label=f"{r['ped']} {cond} y={r['label']}")
        cv2.imwrite(os.path.join(OUT, "contact_sheets", f"{r['ped']}_{cond}.jpg"), sheet,
                    [cv2.IMWRITE_JPEG_QUALITY, 85])

# ---------------------------------------------------------------- 8. report + hashes
for fn in ("samples_val_S1.jsonl", "samples_val_S2.jsonl", "samples_train_S1.jsonl"):
    REPORT.setdefault("sha256", {})[fn] = hashlib.sha256(open(os.path.join(OUT, fn), "rb").read()).hexdigest()
json.dump(REPORT, open(os.path.join(OUT, "setup_report.json"), "w"), indent=1)
subprocess.run(["rm", "-rf", REPO])          # keep the output small (annotations are re-derivable)
subprocess.run(["tar", "-cf", "frames.tar", "frames"], cwd=OUT, check=True)   # one file instead of ~15k
subprocess.run(["rm", "-rf", os.path.join(OUT, "frames")], check=True)
say("frames.tar MB:", round(os.path.getsize(os.path.join(OUT, "frames.tar")) / 1e6))
say("DONE")
