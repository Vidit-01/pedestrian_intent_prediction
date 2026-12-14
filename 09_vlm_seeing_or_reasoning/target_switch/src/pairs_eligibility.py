"""Stage 0b: same-scene target-switch pair eligibility (annotations only; no score is opened).
Encounter / target A = a PIE crosser in the frozen S1 set, with its existing 16-frame window t0..t15.
Target B = another pedestrian of the same video with
  (1) a box on all 16 frames of A's window,
  (2) attribute crossing == 0 (crossing == -1 'irrelevant' counted as a separate pool, not analysed),
  (3) annotated and per-frame cross == 'not-crossing' on every frame t0 .. t15 + 60 (primary);
      sensitivity cohort: t0 .. A's crossing_point,
  (4) the main study used no size / occlusion filter (data_main.py: height_rng [0, inf], min_track_size 16) -> none applied,
      box heights recorded,
  (5) B != A.
Weights: each encounter total 1; A weight 1; each of its k Bs weight 1/k; each pair weight 1/k.
Oracle cues for B use the frozen window-level definitions of stageA_cues.py (walking >= 8/16 frames, looking any frame,
control from `signalized`, intersection from attribute) on A's frames (TS-02).
Usage: python target_switch/src/pairs_eligibility.py --pie <PIE repo>/annotations"""
import argparse, hashlib, json, os, sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
TS = os.path.dirname(HERE)
ST = os.path.join(os.path.dirname(TS), "seeing_or_reasoning")
sys.path.insert(0, os.path.join(ST, "src"))
from stageA_cues import parse_annt, parse_attr  # noqa: E402

HORIZON = 60
SPLIT_SETS = {"train": ("set01", "set02", "set04"), "val": ("set05", "set06"), "test": ("set03",)}
CUES = ["walking", "looking", "crosswalk", "signal", "intersection", "control2", "control3"]


def window_cues(tags, at):
    act = [t["action"] for t in tags]
    look = [t["look"] for t in tags]
    sig, inter = at.get("signalized"), at.get("intersection")
    c3 = {"n/a": 0, "C": 1, "S": 2, "CS": 2}[sig]
    return dict(walking=int(sum(x == "walking" for x in act) >= 8), looking=int(any(x == "looking" for x in look)),
                crosswalk=int(sig in ("C", "CS")), signal=int(sig in ("S", "CS")), intersection=int(inter != "midblock"),
                control3=c3, control2=int(c3 > 0))


def build(split, pie, samples_dir):
    rows = [json.loads(l) for l in open(os.path.join(samples_dir, f"samples_{split}_S1.jsonl"))]
    crossers = [r for r in rows if r["label"] == 1]
    cache, pairs, sens, irr, enc_info = {}, [], [], [], []
    for r in crossers:
        key = (r["set"], r["video"])
        if key not in cache:
            cache[key] = (*parse_annt(os.path.join(pie, "annotations", r["set"], r["video"] + "_annt.xml")),
                          parse_attr(os.path.join(pie, "annotations_attributes", r["set"], r["video"] + "_attributes.xml")))
        peds, _, attrs = cache[key]
        fr = r["frames"]
        t15 = fr[-1]
        cpA = int(attrs[r["ped"]]["crossing_point"])
        tagsA = [peds[r["ped"]][f] for f in fr]
        cA = window_cues(tagsA, attrs[r["ped"]])
        bA = tagsA[-1]["_box"]
        enc = f"{r['set']}/{r['video']}/{r['ped']}/{fr[0]}"
        enc_info.append(dict(enc=enc, clip=f"{r['set']}/{r['video']}", A=r["ped"], f0=fr[0], f1=t15, crossing_point_A=cpA))
        for pid, d in peds.items():
            if pid == r["ped"] or pid not in attrs:
                continue
            if not all(f in d for f in fr):
                continue
            cr = attrs[pid].get("crossing")
            base = dict(enc=enc, clip=f"{r['set']}/{r['video']}", A=r["ped"], B=pid, f0=fr[0], f1=t15, crossing_point_A=cpA)
            if cr == "-1":
                irr.append(base)
                continue
            if cr != "0":
                continue
            def ok(last):
                return all((f in d) and d[f].get("cross") == "not-crossing" for f in range(fr[0], last + 1))
            tagsB = [d[f] for f in fr]
            cB = window_cues(tagsB, attrs[pid])
            bB = tagsB[-1]["_box"]
            hA, hB = bA[3] - bA[1], bB[3] - bB[1]
            ctrA, ctrB = ((bA[0] + bA[2]) / 2, (bA[1] + bA[3]) / 2), ((bB[0] + bB[2]) / 2, (bB[1] + bB[3]) / 2)
            rec = dict(**base, hA=hA, hB=hB, h_ratio=hB / hA, centre_dist=float(np.hypot(ctrA[0] - ctrB[0], ctrA[1] - ctrB[1])),
                       occl_B_t15=tagsB[-1].get("occlusion"), **{f"A_{k}": v for k, v in cA.items()},
                       **{f"B_{k}": v for k, v in cB.items()})
            if ok(t15 + HORIZON):
                pairs.append(rec)
            if ok(max(cpA, t15)):
                sens.append(rec)
    return pd.DataFrame(pairs), pd.DataFrame(sens), pd.DataFrame(irr), pd.DataFrame(enc_info), len(crossers)


def weights(P):
    if len(P) == 0:
        return P
    k = P.groupby("enc").B.transform("size")
    P = P.copy(); P["k"] = k; P["w"] = 1.0 / k
    return P


def describe(P, n_crossers):
    if len(P) == 0:
        return dict(encounters=0, unique_B=0, pairs=0, clips=0, crossers_in_S1=n_crossers)
    E = P.groupby("enc").agg(clip=("clip", "first"))
    per_clip = E.groupby("clip").size()
    out = dict(crossers_in_S1=n_crossers, encounters=int(len(E)), unique_B=int(P[["clip", "B"]].drop_duplicates().shape[0]),
               pairs=int(len(P)), clips=int(per_clip.size),
               encounters_per_clip=dict(min=int(per_clip.min()), median=float(per_clip.median()), max=int(per_clip.max())),
               largest_clip_share=float(per_clip.max() / per_clip.sum()), largest_clip=str(per_clip.idxmax()),
               Bs_per_encounter=dict(min=int(P.groupby("enc").size().min()), median=float(P.groupby("enc").size().median()),
                                     max=int(P.groupby("enc").size().max())))
    w = P.w.values
    out["cue_disagree_weighted"] = {c: float(np.sum(w * (P[f"A_{c}"] != P[f"B_{c}"])) / w.sum()) for c in CUES}
    out["walking_differs_encounter_weight"] = float(np.sum(w * (P.A_walking != P.B_walking)))
    v3 = ["walking", "looking", "intersection", "control3"]
    v2 = ["walking", "looking", "intersection", "control2"]
    same3 = np.all([P[f"A_{c}"].values == P[f"B_{c}"].values for c in v3], axis=0)
    same2 = np.all([P[f"A_{c}"].values == P[f"B_{c}"].values for c in v2], axis=0)
    out["f_oracle_3L"] = float(np.sum(w * same3) / w.sum())
    out["f_oracle_2L"] = float(np.sum(w * same2) / w.sum())
    out["ceiling_R1_R2_3L"] = 1 - out["f_oracle_3L"] / 2
    out["ceiling_R1_R2_2L"] = 1 - out["f_oracle_2L"] / 2
    q = lambda s: dict(median=float(s.median()), q25=float(s.quantile(.25)), q75=float(s.quantile(.75)))
    out["h_ratio_B_over_A"] = q(P.h_ratio); out["centre_dist_px"] = q(P.centre_dist)
    out["hB_px"] = q(P.hB); out["hA_px"] = q(P.hA)
    out["occlusion_B_t15"] = P.occl_B_t15.value_counts().to_dict()
    return out


def gate(s):
    if s["encounters"] < 20 or s["clips"] < 5:
        return "STOP"
    if s["encounters"] >= 40 and s["clips"] >= 8 and s["largest_clip_share"] <= 0.30:
        return "FULL"
    return "DIAGNOSTIC"


def sha(df, cols):
    txt = df[cols].sort_values(cols).to_csv(index=False, lineterminator="\n").encode()
    return hashlib.sha256(txt).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pie", required=True, help="<PIE repo>/annotations")
    ap.add_argument("--samples", default=os.path.join(ST, "outputs", "samples_all"))
    a = ap.parse_args()
    out_dir = os.path.join(TS, "results"); os.makedirs(out_dir, exist_ok=True)
    report = {}
    for split in ("test", "train", "val"):
        P, S, I, E, nc = build(split, a.pie, a.samples)
        P, S = weights(P), weights(S)
        report[split] = dict(primary=describe(P, nc), sensitivity=describe(S, nc),
                             irrelevant_pool=dict(pairs=int(len(I)), encounters=int(I.enc.nunique()) if len(I) else 0))
        if split == "test":
            report[split]["gate"] = gate(report[split]["primary"])
            report[split]["walking_contrast_primary"] = report[split]["primary"].get("walking_differs_encounter_weight", 0) >= 25
            report[split]["f_oracle_flag"] = report[split]["primary"].get("f_oracle_3L", 0) > 0.5
            P.to_csv(os.path.join(out_dir, "pairs_primary_test.csv"), index=False)
            S.to_csv(os.path.join(out_dir, "pairs_sensitivity_test.csv"), index=False)
            I.to_csv(os.path.join(out_dir, "pairs_irrelevant_pool_test.csv"), index=False)
            key = ["clip", "A", "f0", "f1", "B"]
            report[split]["sha256_primary"] = sha(P, key) if len(P) else None
            report[split]["sha256_sensitivity"] = sha(S, key) if len(S) else None
    json.dump(report, open(os.path.join(out_dir, "pairs_eligibility.json"), "w"), indent=1, default=str)
    print(json.dumps(report, indent=1, default=str))


if __name__ == "__main__":
    main()
