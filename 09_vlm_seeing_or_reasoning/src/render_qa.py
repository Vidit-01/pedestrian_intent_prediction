"""Full-resolution renderer QA (G0 visual QA). Usage: python render_qa.py <frames_root> <pie_val dir> <out dir>
- Zoomed mosaics for the 20 contact-sheet tracks: C1 vs C5 around the target (frames 0/8/15),
  and C6 around every AreaMask patch (frames 0/15).
- Programmatic checks on ALL S1 tracks and all 16 frames:
  C5: every pixel inside the expanded target box (minus the red outline) equals one colour;
  C6: patch fully inside the canvas, no overlap with the expanded target or any other pedestrian box,
      every patch pixel (minus outline) one colour, target pixels identical to C1.
"""
import json, os, random, sys
import cv2, numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import pidvlm as P

FR, DATA, OUT = sys.argv[1:4]
os.makedirs(OUT, exist_ok=True)
s1 = [json.loads(l) for l in open(os.path.join(DATA, "samples_val_S1.jsonl"))]
W = 672; H = P.canvas_hw(W)[0]; sc = W / P.IMG_W


def crop(img, b, size=150):
    cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    s = int(max((b[3] - b[1]) * 1.4, 30))
    x1, y1 = int(max(0, cx - s)), int(max(0, cy - s))
    x2, y2 = int(min(W, cx + s)), int(min(H, cy + s))
    return cv2.resize(img[y1:y2, x1:x2], (size, size), interpolation=cv2.INTER_NEAREST)


fails = {"C5": [], "C6": []}
for r in s1:
    base = P.load_frames(FR, r, W)
    offs, _ = P.area_offsets(r, W)
    full = P.render(base, r, "full", W)
    ped = P.render(base, r, "pedmask", W)
    for k in range(16):
        tb = P._scale_box(r["boxes"][k], sc)
        e = P.expand_box(tb)
        x1, y1, x2, y2 = P._ibox(e, H, W)
        # mask out the red outline (thickness 2, drawn at rounded tb) +-2 px
        m = np.ones((y2 - y1, x2 - x1), bool)
        ox1, oy1, ox2, oy2 = [int(round(v)) for v in tb]
        for xx in (ox1, ox2):
            m[:, max(0, xx - 2 - x1):max(0, xx + 3 - x1)] = False
        for yy in (oy1, oy2):
            m[max(0, yy - 2 - y1):max(0, yy + 3 - y1), :] = False
        reg = ped[k][y1:y2, x1:x2][m]
        if len(reg) and len(np.unique(reg.reshape(-1, 3), axis=0)) > 1:
            fails["C5"].append((r["ped"], k))
    for j, o in enumerate(offs):
        am = P.render(base, r, "areamask", W, offset=o)
        for k in range(16):
            tb = P._scale_box(r["boxes"][k], sc)
            e = P.expand_box(tb)
            p = [e[0] + o[0], e[1] + o[1], e[2] + o[0], e[3] + o[1]]
            bad = not (p[0] >= 0 and p[1] >= 0 and p[2] <= W and p[3] <= H)
            bad |= P._overlap(p, e) or any(P._overlap(p, P._scale_box(q, sc)) for q in r["others"][str(r["frames"][k])])
            x1, y1, x2, y2 = P._ibox(p, H, W)
            reg = am[k][y1:y2, x1:x2].reshape(-1, 3)
            bad |= len(np.unique(reg, axis=0)) > 2          # fill colour (+ possibly no outline)
            tx1, ty1, tx2, ty2 = P._ibox(e, H, W)
            bad |= not np.array_equal(am[k][ty1:ty2, tx1:tx2], full[k][ty1:ty2, tx1:tx2])
            if bad:
                fails["C6"].append((r["ped"], j, k))
res = {"tracks": len(s1), "C5_fail_frames": len(fails["C5"]), "C6_fail_frames": len(fails["C6"]),
       "examples": {k: v[:10] for k, v in fails.items()}}
json.dump(res, open(os.path.join(OUT, "render_checks.json"), "w"), indent=1)
print(res)

# ---- zoomed mosaics for the 20 contact-sheet tracks (same seed as data_main)
qa = random.Random(2).sample(s1, 20)
rows = []
for r in qa:
    base = P.load_frames(FR, r, W)
    offs, _ = P.area_offsets(r, W)
    full = P.render(base, r, "full", W); ped = P.render(base, r, "pedmask", W)
    tiles = []
    for k in (0, 8, 15):
        b = P._scale_box(r["boxes"][k], sc)
        tiles += [crop(full[k], b), crop(ped[k], b)]
    for j, o in enumerate(offs):
        am = P.render(base, r, "areamask", W, offset=o)
        for k in (0, 15):
            e = P.expand_box(P._scale_box(r["boxes"][k], sc))
            tiles.append(crop(am[k], [e[0] + o[0], e[1] + o[1], e[2] + o[0], e[3] + o[1]]))
    while len(tiles) < 12:
        tiles.append(np.zeros_like(tiles[0]))
    lab = np.zeros((16, 150 * 12, 3), np.uint8)
    cv2.putText(lab, f"{r['ped']} y={r['label']} | C1 f0, C5 f0, C1 f8, C5 f8, C1 f15, C5 f15 | C6 patch o1 f0,f15, o2 f0,f15, o3 f0,f15",
                (3, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
    rows.append(cv2.vconcat([lab, cv2.hconcat(tiles)]))
for i in range(0, 20, 5):
    img = cv2.vconcat(rows[i:i + 5])
    cv2.imwrite(os.path.join(OUT, f"render_zoom_{i // 5}.jpg"), cv2.resize(img, None, fx=0.75, fy=0.75))
