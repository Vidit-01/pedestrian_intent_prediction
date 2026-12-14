"""R1-text (Stage C3): LR on a frozen sentence embedding (all-MiniLM-L6-v2, pinned revision) of the exact R2 cue text,
trained on train, evaluated on val; speed sentence on and off. Run with USE_TF=0.
Usage: python r1_text.py --study <dir> --samples <pie_val dir>"""
import argparse, json, os, sys
os.environ.setdefault("USE_TF", "0")
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from prompts import SPEED_TMPL, cue_text  # noqa: E402
from sor_stats import auc_ci, diff_ci  # noqa: E402
from stageB import fit_lr_grouped  # noqa: E402

EMB = "sentence-transformers/all-MiniLM-L6-v2"
EMB_REV = "c9745ed1d9f207416be6d2e6f8de32d1f16199bf"


def texts(cues_csv, samples_jsonl, speed):
    cues = pd.read_csv(cues_csv, keep_default_na=False)
    rows = {json.loads(l)["ped"]: json.loads(l) for l in open(samples_jsonl)}
    out = []
    for _, c in cues.iterrows():
        t = cue_text(c)
        if speed:
            r = rows[c.track_id]
            t += "\n" + SPEED_TMPL.format(v0=r["v0"], v1=r["v1"])
        out.append(t)
    return cues, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--study", required=True)
    ap.add_argument("--samples", required=True)
    a = ap.parse_args()
    m = SentenceTransformer(EMB, revision=EMB_REV, device="cpu")
    R, preds = {"embedder": EMB, "revision": EMB_REV}, {}
    for speed in (True, False):
        tr, ttr = texts(os.path.join(a.study, "cues_train.csv"), os.path.join(a.samples, "samples_train_S1.jsonl"), speed)
        va, tva = texts(os.path.join(a.study, "cues_val.csv"), os.path.join(a.samples, "samples_val_S1.jsonl"), speed)
        Xtr = m.encode(ttr, batch_size=64, normalize_embeddings=True)
        Xva = m.encode(tva, batch_size=64, normalize_embeddings=True)
        lr, info = fit_lr_grouped(Xtr, tr.label.values, tr["clip"].values)
        p = lr.predict_proba(Xva)[:, 1]
        tag = f"sp{int(speed)}"
        preds[f"R1_text_{tag}"] = p
        R[tag] = dict(fit=info, n_unique_texts_train=len(set(ttr)), val=auc_ci(va.label, p, va["clip"]))
    out = va[["track_id", "clip", "label"]].copy()
    for k, v in preds.items():
        out[k] = v
    out.to_csv(os.path.join(a.study, "r1_text_val_predictions.csv"), index=False)
    B = pd.read_csv(os.path.join(a.study, "stageB_val_predictions.csv"), keep_default_na=False)
    mrg = out.merge(B[["track_id", "R1_cues", "R1_full", "H"]], on="track_id")
    R["R1text_sp0_minus_R1cues"] = diff_ci(mrg.label, mrg.R1_text_sp0, mrg.R1_cues, mrg["clip"])
    R["R1text_sp1_minus_R1full"] = diff_ci(mrg.label, mrg.R1_text_sp1, mrg.R1_full, mrg["clip"])
    h = mrg[mrg.H == 1]
    R["H"] = {k: auc_ci(h.label, h[k], h["clip"]) for k in ("R1_text_sp0", "R1_text_sp1")}
    json.dump(R, open(os.path.join(a.study, "r1_text_results.json"), "w"), indent=1, default=float)
    for k in ("sp1", "sp0"):
        v = R[k]["val"]
        print(k, f"AUC {v['auc']:.3f} clipCI {v['ci_clip']} C={R[k]['fit']['C']} cv={R[k]['fit']['cv_auc']:.3f}")
    print("R1-text(sp0) - R1-cues", R["R1text_sp0_minus_R1cues"]["diff"], R["R1text_sp0_minus_R1cues"]["ci_clip"])
    print("R1-text(sp1) - R1-full", R["R1text_sp1_minus_R1full"]["diff"], R["R1text_sp1_minus_R1full"]["ci_clip"])
    print("H", {k: round(v["auc"], 3) for k, v in R["H"].items()})


if __name__ == "__main__":
    main()
