"""Pilot v2, Step 3.3: ingest two annotators' CSVs.

Computes, using only rules fixed in config.json:
  * Cohen's kappa of the attribution labels (pedestrian / non_pedestrian / ambiguous);
  * the D2 statistic: share of the 100 heuristic-excluded onsets that BOTH annotators call pedestrian-responsive,
    and the resulting D2 decision (rules invalid if >= 0.25);
  * per-onset consensus (ped_hi = both pedestrian, nonped = both non_pedestrian, ambiguous otherwise) and the
    ped_hi / ped_any onset sets;
  * timing: inter-annotator ICC(2,1) and median |A - B|, detector (GPS, accelerometer) vs consensus: existence
    precision/recall, median |error|, systematic lag (median signed error) and spread (IQR), and the A3 rule.

Usage:
  python annotation_ingest.py --package annotation_package --onsets onsets_v2.parquet \
      --attr-A annotator_A_attribution.csv --attr-B annotator_B_attribution.csv \
      --timing-A annotator_A_timing.csv --timing-B annotator_B_timing.csv \
      [--attr-optional-A ... --attr-optional-B ...] [--a1-summary step0_A1/A1_summary.json] [--out ingest]
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

LABELS = ("pedestrian", "non_pedestrian", "ambiguous")
HERE = Path(__file__).resolve().parent


def norm_label(x):
    s = str(x).strip().lower().replace("-", "_").replace(" ", "_")
    if s.startswith("non"):
        return "non_pedestrian"
    if s.startswith("ped"):
        return "pedestrian"
    if s.startswith("amb"):
        return "ambiguous"
    return None


def icc_2_1(x):
    """Two-way random effects, absolute agreement, single rater. x: (n_subjects, k_raters)."""
    n, k = x.shape
    gm = x.mean()
    msr = k * ((x.mean(1) - gm) ** 2).sum() / (n - 1)
    msc = n * ((x.mean(0) - gm) ** 2).sum() / (k - 1)
    mse = ((x - x.mean(1, keepdims=True) - x.mean(0, keepdims=True) + gm) ** 2).sum() / ((n - 1) * (k - 1))
    return float((msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n))


def read_attr(path):
    d = pd.read_csv(path, dtype=str)
    d["label"] = d["label"].map(norm_label)
    bad = d["label"].isna().sum()
    return d[["onset_id", "label", "nonped_reason"]], int(bad)


def error_stats(det, cons, fps):
    m = det.notna() & cons.notna()
    e = (det - cons)[m]
    if not len(e):
        return {"n": 0}
    return {"n": int(len(e)), "median_signed_frames": float(e.median()),
            "iqr_frames": float(e.quantile(.75) - e.quantile(.25)),
            "q25_q75_frames": [float(e.quantile(.25)), float(e.quantile(.75))],
            "median_abs_frames": float(e.abs().median()), "median_abs_s": float(e.abs().median() / fps)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--package", type=Path, default=HERE / "annotation_package")
    ap.add_argument("--onsets", type=Path, default=HERE / "onsets_v2.parquet")
    ap.add_argument("--config", type=Path, default=HERE / "config.json")
    ap.add_argument("--attr-A", type=Path, required=True)
    ap.add_argument("--attr-B", type=Path, required=True)
    ap.add_argument("--attr-optional-A", type=Path)
    ap.add_argument("--attr-optional-B", type=Path)
    ap.add_argument("--timing-A", type=Path, required=True)
    ap.add_argument("--timing-B", type=Path, required=True)
    ap.add_argument("--a1-summary", type=Path, default=HERE / "step0_A1" / "A1_summary.json")
    ap.add_argument("--out", type=Path, default=HERE / "ingest")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    cfg_bytes = a.config.read_bytes()
    cfg = json.loads(cfg_bytes)
    sha = hashlib.sha256(cfg_bytes).hexdigest()
    expected = (a.config.parent / "config.sha256").read_text().strip()
    assert sha == expected, "config.json was modified after pre-registration"
    fps = cfg["fps"]
    rep = {"config_sha256": sha}

    # ---------------- attribution
    key = pd.read_csv(a.package / "attribution_key_DO_NOT_SHOW_ANNOTATORS.csv")
    A, badA = read_attr(a.attr_A)
    B, badB = read_attr(a.attr_B)
    if a.attr_optional_A and a.attr_optional_B:
        oa, ba = read_attr(a.attr_optional_A)
        ob, bb = read_attr(a.attr_optional_B)
        A, B, badA, badB = pd.concat([A, oa]), pd.concat([B, ob]), badA + ba, badB + bb
    lab = key.merge(A.rename(columns={"label": "label_A", "nonped_reason": "reason_A"}), on="onset_id", how="left") \
             .merge(B.rename(columns={"label": "label_B", "nonped_reason": "reason_B"}), on="onset_id", how="left")
    both = lab["label_A"].notna() & lab["label_B"].notna()
    core = ~lab["in_d_optional_rest"]
    rep["attribution"] = {
        "unparseable_labels": {"A": badA, "B": badB},
        "core_onsets": int(core.sum()), "core_labelled_by_both": int((core & both).sum()),
        "optional_labelled_by_both": int((~core & both).sum()),
        "cohen_kappa": float(cohen_kappa_score(lab.loc[both, "label_A"], lab.loc[both, "label_B"], labels=list(LABELS)))
        if both.sum() > 1 else None,
        "raw_agreement": float((lab.loc[both, "label_A"] == lab.loc[both, "label_B"]).mean()) if both.any() else None,
    }
    lab["consensus"] = np.where(~both, None,
                                np.where((lab["label_A"] == "pedestrian") & (lab["label_B"] == "pedestrian"), "ped_hi",
                                         np.where((lab["label_A"] == "non_pedestrian") & (lab["label_B"] == "non_pedestrian"),
                                                  "nonped", "ambiguous")))
    shares = lab.loc[both, "consensus"].value_counts(normalize=True).round(4).to_dict()
    rep["attribution"]["consensus_share"] = shares
    rep["attribution"]["detector_precision_pedestrian_responsive"] = shares.get("ped_hi")
    test_core = lab["in_b_test_all"]
    rep["attribution"]["test_onsets_labelled"] = f"{int((test_core & both).sum())}/{int(test_core.sum())}"

    d2c = cfg["D2_heuristic_validation"]
    sa = lab[lab["in_a_excluded_sample"] & both]
    d2 = float((sa["consensus"] == "ped_hi").mean()) if len(sa) else None
    rep["D2"] = {"n_labelled": int(len(sa)), "n_sample": int(lab["in_a_excluded_sample"].sum()),
                 "share_both_pedestrian": d2, "threshold": d2c["both_annotators_pedestrian_share_threshold"],
                 "complete": bool(len(sa) == lab["in_a_excluded_sample"].sum())}
    if d2 is None or not rep["D2"]["complete"]:
        rep["D2"]["decision"] = "INCOMPLETE: all 100 sample-(a) onsets must be labelled by both annotators"
    else:
        rep["D2"]["decision"] = (d2c["if_ge_threshold"] if d2 >= d2c["both_annotators_pedestrian_share_threshold"]
                                 else d2c["else"])
    lab.to_parquet(a.out / "onset_attribution_v2.parquet", index=False)
    rep["sets"] = {"ped_hi_onsets": int((lab["consensus"] == "ped_hi").sum()),
                   "ped_any_onsets": int(len(lab)), "nonped_onsets": int((lab["consensus"] == "nonped").sum()),
                   "ambiguous_onsets": int((lab["consensus"] == "ambiguous").sum()),
                   "unlabelled_onsets": int((~both).sum())}

    # ---------------- timing
    tk = pd.read_csv(a.package / "timing_key_DO_NOT_SHOW_ANNOTATORS.csv")
    ta = pd.read_csv(a.timing_A)[["ped_id", "onset_frame"]].rename(columns={"onset_frame": "A"})
    tb = pd.read_csv(a.timing_B)[["ped_id", "onset_frame"]].rename(columns={"onset_frame": "B"})
    t = tk.merge(ta, on="ped_id", how="left").merge(tb, on="ped_id", how="left")
    t["A"], t["B"] = pd.to_numeric(t["A"], errors="coerce"), pd.to_numeric(t["B"], errors="coerce")
    bm = t["A"].notna() & t["B"].notna()
    nm = t["A"].isna() & t["B"].isna()
    t["consensus"] = np.where(bm, (t["A"] + t["B"]) / 2, np.nan)
    tim = {"n_tracks": int(len(t)), "both_marked": int(bm.sum()), "neither_marked": int(nm.sum()),
           "existence_disagreement": int((~bm & ~nm).sum()),
           "inter_annotator_median_abs_diff_frames": float((t["A"] - t["B"]).abs()[bm].median()) if bm.any() else None,
           # ICC on the annotators' measurement scale (frames from clip start), not absolute video frame numbers,
           # which differ by thousands between tracks and would make ICC trivially ~1 (deviations.md, D4 timing note).
           "icc_2_1": icc_2_1((t.loc[bm, ["A", "B"]].to_numpy(float)
                               - t.loc[bm, ["clip_start"]].to_numpy(float))) if bm.sum() >= 3 else None,
           "icc_scale": "frames from clip start (t_appear - 1 s)"}
    for name, col in (("gps", "t_r_default_raw"), ("accelerometer", "acc_raw__a0.7_T0.3")):
        det = t[col]
        tp, fp, fn = (bm & det.notna()).sum(), (nm & det.notna()).sum(), (bm & det.isna()).sum()
        tim[name] = {"precision": float(tp / (tp + fp)) if tp + fp else None,
                     "recall": float(tp / (tp + fn)) if tp + fn else None,
                     **error_stats(det, pd.Series(t["consensus"]), fps)}
    rep["timing"] = tim
    t.to_csv(a.out / "timing_validation.csv", index=False)

    # ---------------- A3 (only if A1 failed)
    a3 = cfg["step0"]["A3"]
    a1 = json.loads(a.a1_summary.read_text()) if a.a1_summary.exists() else None
    if a1 is None:
        rep["A3"] = {"status": f"A1 summary not found at {a.a1_summary}; A3 not evaluated"}
    elif a1.get("A1_pass"):
        rep["A3"] = {"status": "not applicable: A1 passed", "rule_0_3_outcome": a1.get("rule_0_3_outcome")}
    else:
        g, ac = tim["gps"].get("iqr_frames"), tim["accelerometer"].get("iqr_frames")
        lim = a3["iqr_max_frames"]
        if g is not None and g <= lim:
            out = {"source": "GPS", "global_shift_frames": tim["gps"]["median_signed_frames"]}
        elif ac is not None and ac <= lim:
            out = {"source": "accelerometer", "global_shift_frames": tim["accelerometer"]["median_signed_frames"]}
        else:
            cand = [x for x in (g, ac) if x is not None]
            res = min(cand) / fps if cand else None
            out = {"source": "GPS (timing-limited)", "timing_resolution_s": res,
                   "finding": f"onset timing resolution limited to {res:.2f} s on PIE" if res else "no timing data",
                   "rule_0_4": "widen delta bins / delta per config.onset.resolution_rule_0_4" if res and res > 0.5 else
                   "resolution <= 0.5 s: bins and delta unchanged"}
        rep["A3"] = {"status": "evaluated", "gps_iqr_frames": g, "accelerometer_iqr_frames": ac,
                     "iqr_max_frames": lim, **out}

    (a.out / "annotation_ingest_report.json").write_text(json.dumps(rep, indent=2))
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
