"""Stage A: oracle cue tables for the "Seeing or Reasoning?" study.

Reads the PIE XML annotations for the train (set01/02/04) and val (set05/06) sets only; set03 (test) is never opened.
Cues are computed from the 16 observed frames of each pilot sample window (samples_{train,val}_S1.jsonl).
Writes cues_train.csv, cues_val.csv and stageA_summary.json next to the study files.

Usage: python stageA_cues.py --pie <PIE repo root> --samples <pilot/outputs/data/pie_val> --out <study dir>
"""
import argparse, json, os, sys
import xml.etree.ElementTree as ET
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
from analysis import blr_features  # noqa: E402  (the pilot's B-LR features, unchanged)

SETS = {"train": ["set01", "set02", "set04"], "val": ["set05", "set06"], "test": ["set03"]}   # test: Stage T only
BLR_NAMES = ["v0", "v1", "dv", "v_mean", "cx", "cy", "w", "h", "dcx", "dh"]


def parse_annt(path):
    """Per-pedestrian, per-frame behaviour tags + per-frame scene objects (crosswalk / traffic light / sign)."""
    root = ET.parse(path).getroot()
    peds, scene = {}, {}
    for t in root.findall("./track"):
        boxes = t.findall("./box")
        lab = t.get("label")
        oid = boxes[0].find('./attribute[@name="id"]').text
        if lab == "pedestrian":
            d = {}
            for b in boxes:
                if int(b.get("outside")) == 1:
                    continue
                a = {x.get("name"): x.text for x in b.findall("./attribute")}
                a["_box"] = [float(b.get(k)) for k in ("xtl", "ytl", "xbr", "ybr")]
                d[int(b.get("frame"))] = a
            peds[oid] = d
        elif lab in ("crosswalk", "traffic_light", "sign"):
            typ = boxes[0].find('./attribute[@name="type"]')
            typ = typ.text if typ is not None else None
            for b in boxes:
                if int(b.get("outside")) == 1:
                    continue
                scene.setdefault(int(b.get("frame")), []).append((lab, typ))
    return peds, scene


def parse_attr(path):
    return {p.get("id"): dict(p.items()) for p in ET.parse(path).getroot().findall("./pedestrian")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pie", required=True)
    ap.add_argument("--samples", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--splits", default="train,val", help="'test' only after the Stage F commit (Stage T1)")
    a = ap.parse_args()
    splits = a.splits.split(",")
    ann = os.path.join(a.pie, "annotations")
    summary = {}
    for split in splits:
        rows = [json.loads(l) for l in open(os.path.join(a.samples, f"samples_{split}_S1.jsonl"))]
        assert all(r["set"] in SETS[split] for r in rows), f"{split}: sample outside {SETS[split]}"
        cache, out, problems = {}, [], Counter()
        for r in rows:
            key = (r["set"], r["video"])
            if key not in cache:
                cache[key] = (*parse_annt(os.path.join(ann, "annotations", r["set"], r["video"] + "_annt.xml")),
                              parse_attr(os.path.join(ann, "annotations_attributes", r["set"],
                                                      r["video"] + "_attributes.xml")))
            peds, scene, attrs = cache[key]
            pa, at = peds.get(r["ped"], {}), attrs.get(r["ped"], {})
            fr = r["frames"]
            tags = [pa.get(f) for f in fr]
            n_missing_frames = sum(t is None for t in tags)
            if n_missing_frames:
                problems["window_frames_without_ped_annotation"] += 1
            act = [t["action"] for t in tags if t]
            look = [t["look"] for t in tags if t]
            gest = [t["gesture"] for t in tags if t]
            occ = [t["occlusion"] for t in tags if t]
            box_ok = all(t is not None for t in tags)
            # boxes in the sample must equal the XML boxes (alignment check)
            sig = at.get("signalized")
            inter = at.get("intersection")
            sc = [scene.get(f, []) for f in fr]
            row = dict(
                track_id=r["ped"], clip=f"{r['set']}/{r['video']}", set=r["set"], label=r["label"],
                irrelevant=r["irrelevant"], tte=r["tte"], f0=r["f0"], f1=r["f1"],
                # --- the five cues (A2)
                walking=int(sum(x == "walking" for x in act) >= 8) if len(act) == 16 else np.nan,
                looking=int(any(x == "looking" for x in look)) if look else np.nan,
                crosswalk_C=int(sig in ("C", "CS")) if sig is not None else np.nan,     # stand-in for `designated`
                signal_S=int(sig in ("S", "CS")) if sig is not None else np.nan,
                intersection=int(inter != "midblock") if inter is not None else np.nan,
                # D18: one 3-level predictor from `signalized`: 0 none (n/a), 1 marked crossing only (C),
                # 2 signal- or stop-controlled (S, CS)
                control={"n/a": 0, "C": 1, "S": 2, "CS": 2}[sig] if sig is not None else np.nan,
                # --- raw values kept for the record / alternative codings
                n_walking_frames=sum(x == "walking" for x in act), n_looking_frames=sum(x == "looking" for x in look),
                gesture_any=int(any(g not in ("__undefined__",) for g in gest)) if gest else np.nan,
                occl_mean=float(np.mean([{"none": 0, "part": 1, "full": 2}[o] for o in occ])) if occ else np.nan,
                signalized_raw=("none" if sig == "n/a" else sig), intersection_raw=inter, num_lanes=at.get("num_lanes"),
                traffic_direction=at.get("traffic_direction"), designated_raw=at.get("designated"),
                scene_crosswalk_box=int(any(l == "crosswalk" for s in sc for l, _ in s)),
                scene_traffic_light_box=int(any(l == "traffic_light" for s in sc for l, _ in s)),
                scene_stop_sign_box=int(any(l == "sign" and ty == "stop_sign" for s in sc for l, ty in s)),
                scene_ped_sign_box=int(any(l == "sign" and ty in ("ped_blue", "ped_yellow", "ped_white", "ped_text")
                                           for s in sc for l, ty in s)),
                n_window_frames_annotated=16 - n_missing_frames,
                box_h_last=r["boxes"][-1][3] - r["boxes"][-1][1],
            )
            # alignment check: the sample's boxes must be the XML boxes of the same frames
            row["box_maxdiff_px"] = (float(np.max(np.abs(np.array([t["_box"] for t in tags]) - np.array(r["boxes"]))))
                                     if box_ok else np.nan)
            row.update(dict(zip(["G_" + n for n in BLR_NAMES], blr_features(r))))
            out.append(row)
        df = pd.DataFrame(out)
        df.to_csv(os.path.join(a.out, f"cues_{split}.csv"), index=False)
        cues = ["walking", "looking", "crosswalk_C", "signal_S", "intersection"]
        summary.setdefault("control_levels", {})[split] = {int(k): int(v) for k, v in df.control.value_counts().sort_index().items()}
        summary[split] = dict(
            n=len(df), pos=int(df.label.sum()), clips=int(df["clip"].nunique()), sets=sorted(df["set"].unique()),
            problems=dict(problems), box_maxdiff_px=float(df.box_maxdiff_px.max()),
            prevalence={c: float(df[c].mean()) for c in cues + ["gesture_any", "scene_crosswalk_box",
                                                               "scene_traffic_light_box", "scene_stop_sign_box",
                                                               "scene_ped_sign_box"]},
            missing={c: int(df[c].isna().sum()) for c in cues},
            designated_present=int(df.designated_raw.notna().sum()),
            signalized_counts=df.signalized_raw.value_counts(dropna=False).to_dict(),
            intersection_counts=df.intersection_raw.value_counts(dropna=False).to_dict(),
            num_lanes_counts={str(k): int(v) for k, v in df.num_lanes.value_counts(dropna=False).items()},
            traffic_direction_counts=df.traffic_direction.value_counts(dropna=False).to_dict(),
            walking_frames_hist=df.n_walking_frames.value_counts().sort_index().to_dict(),
            looking_frames_hist=df.n_looking_frames.value_counts().sort_index().to_dict(),
            cue_by_label={c: {int(k): float(v) for k, v in df.groupby("label")[c].mean().items()} for c in cues},
            crosswalk_C_vs_scene_box=pd.crosstab(df.crosswalk_C, df.scene_crosswalk_box).to_dict(),
            signal_S_vs_scene_light=pd.crosstab(df.signal_S, df.scene_traffic_light_box).to_dict(),
            # rows = cue value, cols = per-frame scene box present in the window
            cue_phi={f"{x}~{y}": float(np.corrcoef(df[x], df[y])[0, 1]) for i, x in enumerate(cues)
                     for y in cues[i + 1:]},
            cue_label_auc={c: float(roc_auc_score(df.label, df[c])) for c in cues},
            box_h_terciles=[float(q) for q in df.box_h_last.quantile([1 / 3, 2 / 3])],
        )
    if splits == ["test"]:
        te = set(pd.read_csv(os.path.join(a.out, "cues_test.csv"), keep_default_na=False)["clip"])
        trv = set().union(*(set(pd.read_csv(os.path.join(a.out, f"cues_{s}.csv"), keep_default_na=False)["clip"])
                            for s in ("train", "val")))
        summary["clip_overlap"] = dict(test_with_train_or_val=sorted(te & trv))
        json.dump(summary, open(os.path.join(a.out, "stageA_summary_test.json"), "w"), indent=1, default=str)
        return
    tr, va = (set(pd.read_csv(os.path.join(a.out, f"cues_{s}.csv"), keep_default_na=False)["clip"]) for s in ("train", "val"))
    summary["clip_overlap"] = dict(train_val=sorted(tr & va),
                                   train_or_val_in_set03=sorted(c for c in tr | va if c.startswith("set03")))
    json.dump(summary, open(os.path.join(a.out, "stageA_summary.json"), "w"), indent=1, default=str)
    print(json.dumps(summary, indent=1, default=str))


if __name__ == "__main__":
    main()
