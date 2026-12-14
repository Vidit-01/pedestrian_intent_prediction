"""Stage 0b (JAAD part): same eligibility rules on JAAD, counts only (annotations only; no score opened).
A = JAAD S1 crosser (jaad/data/build/samples_{split}_S1.jsonl, label 1). B = another `beh` pedestrian (id ends in 'b') of
the same video with crossing == 0, a box on all 16 frames of A's window, and per-frame cross == 0 on every frame
t0 .. t15 + 60 (primary) / t0 .. A's crossing frame (sensitivity). Non-beh pedestrians have no label -> excluded.
Cues of B with the frozen JAAD mapping (build_data.cues) on A's frames; the scene traffic tags are A's (same frames).
Usage: python target_switch/src/pairs_jaad.py"""
import json, os, pickle, sys
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
TS = os.path.dirname(HERE)
PILOT = os.path.dirname(TS)
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(PILOT, "jaad", "src"))
from build_data import cues as jaad_cues  # noqa: E402
from pairs_eligibility import describe, gate, sha, weights  # noqa: E402

HORIZON = 60


def build(split, db):
    rows = [json.loads(l) for l in open(os.path.join(PILOT, "jaad", "data", "build", f"samples_{split}_S1.jsonl"))]
    crossers = [r for r in rows if r["label"] == 1]
    P, S, I = [], [], []
    for r in crossers:
        pa = db[r["video"]]["ped_annotations"]
        fr = r["frames"]; t15 = fr[-1]
        cA = jaad_cues(r)
        cpA = t15 + int(r["tte"]) if r.get("tte") is not None else t15
        enc = f"jaad/{r['video']}/{r['ped']}/{fr[0]}"
        for pid, a in pa.items():
            if pid == r["ped"] or not pid.endswith("b"):
                continue
            fi = {f: i for i, f in enumerate(a["frames"])}
            if not all(f in fi for f in fr):
                continue
            cr = a["attributes"].get("crossing")
            base = dict(enc=enc, clip=r["video"], A=r["ped"], B=pid, f0=fr[0], f1=t15, crossing_point_A=cpA)
            if cr == -1:
                I.append(base); continue
            if cr != 0:
                continue
            ix = [fi[f] for f in fr]
            rb = dict(beh={k: [v[i] for i in ix] for k, v in a["behavior"].items()}, attrs=a["attributes"], traffic=r["traffic"],
                      occlusion=[a["occlusion"][i] for i in ix], road_type=r.get("road_type"))
            cB = jaad_cues(rb)
            bA, bB = r["boxes"][-1], a["bbox"][ix[-1]]
            hA, hB = bA[3] - bA[1], bB[3] - bB[1]
            ok = lambda last: all(f in fi and a["behavior"]["cross"][fi[f]] == 0 for f in range(fr[0], last + 1))
            m = lambda c: {k: c[k] for k in ("walking", "looking", "crosswalk", "signal", "intersection")} | \
                dict(control3=c["control"], control2=c["control_any"])
            rec = dict(**base, hA=hA, hB=hB, h_ratio=hB / hA,
                       centre_dist=float(((bA[0] + bA[2] - bB[0] - bB[2]) ** 2 / 4 + (bA[1] + bA[3] - bB[1] - bB[3]) ** 2 / 4) ** .5),
                       occl_B_t15=a["occlusion"][ix[-1]], **{f"A_{k}": v for k, v in m(cA).items()}, **{f"B_{k}": v for k, v in m(cB).items()})
            if ok(t15 + HORIZON):
                P.append(rec)
            if ok(max(cpA, t15)):
                S.append(rec)
    return pd.DataFrame(P), pd.DataFrame(S), pd.DataFrame(I), len(crossers)


def main():
    db = pickle.load(open(os.path.join(PILOT, "jaad", "data", "JAAD", "data_cache", "jaad_database.pkl"), "rb"))
    out = {}
    for split in ("test", "train", "val"):
        P, S, I, nc = build(split, db)
        P, S = weights(P), weights(S)
        out[split] = dict(primary=describe(P, nc), sensitivity=describe(S, nc), irrelevant_pool=dict(pairs=int(len(I))))
        if split == "test":
            out[split]["gate_if_used_alone"] = gate(out[split]["primary"])
            P.to_csv(os.path.join(TS, "results", "pairs_primary_jaad_test.csv"), index=False)
            out[split]["sha256_primary"] = sha(P, ["clip", "A", "f0", "f1", "B"]) if len(P) else None
    json.dump(out, open(os.path.join(TS, "results", "pairs_eligibility_jaad.json"), "w"), indent=1, default=str)
    for s in out:
        p = out[s]["primary"]
        print(s, {k: p.get(k) for k in ("crossers_in_S1", "encounters", "unique_B", "pairs", "clips", "largest_clip_share",
                                        "f_oracle_2L", "walking_differs_encounter_weight")}, "sens enc", out[s]["sensitivity"]["encounters"],
              "irrelevant pairs", out[s]["irrelevant_pool"]["pairs"])
    print("test cue disagreement", out["test"]["primary"].get("cue_disagree_weighted"), "gate alone", out["test"]["gate_if_used_alone"])


if __name__ == "__main__":
    main()
