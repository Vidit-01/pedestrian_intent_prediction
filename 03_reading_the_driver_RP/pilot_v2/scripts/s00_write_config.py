"""Write the pre-registered pilot v2 config.json (+ sha256). Run once, before any v2 gate."""
import hashlib
import json
from pathlib import Path

OUT = Path(__file__).resolve().parents[1]

cfg = {
    "version": "pilot_v2",
    "written_before_any_v2_gate": True,
    "seed": 42, "fps": 30, "obs_len": 16, "tte_range_frames": [30, 60], "overlap_pie": 0.6,
    "data": {
        "splits_official": {"train": ["set01", "set02", "set04"], "val": ["set05", "set06"], "test": ["set03"]},
        "label": "attributes.crossing > 0",
        "event": "crossing_point (official loader)",
        "flagged_videos_A4": ["set03/video_0004", "set03/video_0005"],
        "primary_excludes_flagged_videos": True,
        "secondary_includes_flagged_videos": True,
    },
    "onset": {
        "primary_source": "GPS_speed (provisional; final per step0 A1/A3)",
        "crosscheck_source": "accelerometer_longitudinal (A2)",
        "legacy_reference": "OBD_speed (1.6 Hz; reported only)",
        "gps": {"offline_smoother": "savgol", "savgol_window_s": 0.5, "savgol_order": 2,
                "online_smoother": "causal savgol (polynomial fit evaluated at the newest sample)",
                "kmh_to_ms": 1 / 3.6},
        "accelerometer": {
            "filter": "butterworth", "order": 2, "cutoff_hz": 2.0,
            "offline": "zero-phase (filtfilt)", "online": "causal (lfilter)",
            "axis_calibration": ("pooled OLS over moving frames (GPS speed >= 0.5 m/s) of offline GPS-derived "
                                 "acceleration (m/s^2) on each low-passed axis with a per-video intercept; the axis "
                                 "with the highest R^2 is longitudinal and its slope converts to m/s^2. Computed once "
                                 "from vehicle annotations only, before any gate."),
        },
        "a_th_default": 0.7, "a_th_sweep": [0.3, 0.5, 0.7, 1.0],
        "T_min_default_s": 0.3, "T_min_sweep_s": [0.2, 0.3, 0.5],
        "min_speed_at_onset_ms": 1.0, "stationary_speed_ms": 0.5,
        "delta_s": 0.2, "delta_bins_s": [-2.0, 3.0, 0.5],
        "resolution_rule_0_4": "if chosen-source resolution > 0.5 s: delta bins 1.0 s and delta = resolution",
        "heuristic_exclusions": {
            "window_s": 0.5, "signal": "any visible regular traffic light red/yellow",
            "lead_vehicle": "car/truck/bus with centre x in [0.35, 0.65] W and height >= 0.10 H",
            "stored_as_flags_raw_onsets_kept": True,
        },
    },
    "step0": {
        "rule_0_3": "OBD if >= 10 Hz and |lag| <= 3 frames; else GPS if both; else visual ego-motion",
        "obd_effective_hz": 1.64, "gps_effective_hz": 12.59, "source_file": "obd_resolution_summary.json",
        "A1": {
            "n_clips": 30, "clip_seed": 4242,
            "clip_selection": ("first event per video where smoothed OBD speed drops >= 3 m/s within 3 s while "
                               ">= 5 m/s; videos drawn without replacement; step-0.2 videos not excluded"),
            "window_s": [-10, 10],
            "instrument": ("road-plane homography at 640x360: Shi-Tomasi corners in the road ROI (rows 50-85 %, "
                           "cols 10-90 %) minus all annotated pedestrian/vehicle boxes (+4 px), pyramidal LK "
                           "tracking to the next frame, RANSAC homography (3 px); visual speed = median "
                           "|H p - p| over a fixed 20x10 grid of ROI points"),
            "lag_estimation": ("speed-level cross-correlation of visual speed vs GPS speed (and OBD) over lags "
                               "-30..+30 frames; per-clip peak; pooled = mean curve over clips"),
            "pass_bar": {
                "r_at_lag0_min": 0.8, "share_clips_min": 0.8, "peak_width_max_frames": 7,
                "peak_width_definition": ("width of the 95 % clip-bootstrap interval (2000 resamples of clips) of "
                                          "the pooled peak lag. For smooth speed series a 90 %-of-peak width is "
                                          "uninformative; the bootstrap width measures how precisely the lag is "
                                          "localised. The 90 %-of-peak width is reported, not used."),
            },
            "if_pass": "apply rule 0.3 unchanged with the measured GPS lag (pooled peak); |lag| > 3 -> visual source",
            "if_fail": "A3",
        },
        "A3": {
            "added": "after the step-0.2 instrument was found underpowered, before any A1 result was seen",
            "source": "GPS provisional; decided by the step-3 human timing validation",
            "systematic_lag": "median signed (detector onset - annotator consensus), frames",
            "spread": "IQR of that error, frames", "iqr_max_frames": 6,
            "rule": ("GPS IQR <= 6 -> accept GPS, global shift = its systematic lag; else accelerometer IQR <= 6 -> "
                     "switch to accelerometer, shift = its systematic lag; else timing resolution := smaller of "
                     "the two IQRs (s), widen delta bins / delta per rule 0.4, record the finding"),
        },
    },
    "matching": {
        "tte_bin_s": 0.25, "box_height_bins_px": [0, 40, 60, 90, 140, 10000], "max_reuse_per_negative": 2,
        "cells": "tte_bin x box_height_bin (time-to-track-end NOT used, D1)",
    },
    "D1_phase_matched_negatives": {
        "candidate_windows": ("every non-crosser track: 16-frame windows, stride 6 from the track start, ending no "
                              "later than the last standard WACV window end"),
        "target": "crossers' time-to-track-end distribution of standard windows in the same split/fold, 1.0 s bins",
        "sampling": ("accept a candidate with probability p_target(bin) / p_candidate(bin) / max ratio; at most 6 "
                     "accepted windows per track; seed 42"),
        "pseudo_event": "end + TTE drawn from the positives' TTE distribution (same split/fold), one draw per window",
        "time_to_track_end_use": "descriptive only (not in matching cells, not in the G2 base model)",
    },
    "D2_heuristic_validation": {
        "sample_size": 100, "sample_seed": 7, "both_annotators_pedestrian_share_threshold": 0.25,
        "if_ge_threshold": "rules invalid: all raw onsets go to human attribution", "else": "keep rules",
    },
    "D3_G1_denominator": "crossing tracks with ego speed >= 0.5 m/s at appearance (primary source); threshold 30 %",
    "D5_separability_probe": {
        "features": ["box_h_end", "box_min_distance_to_image_edge_norm", "tte_s"],
        "model": "logistic regression (standardised)", "auc_max": 0.75,
        "ci": "track-clustered bootstrap, 2000 resamples", "on_fail": "stop before G2-G4",
    },
    "D6_cross_validation": {
        "folds": 5, "unit": "track", "seed": 42, "stratify": "label x set",
        "primary": "5-fold CV over all PIE tracks (pooled out-of-fold predictions; track bootstrap)",
        "secondary": "official test split",
        "ped_hi_scope": ("ped_hi-dependent quantities use tracks whose onsets are attributed. If optional package "
                         "(d) is fully labelled, CV ped_hi covers all tracks; otherwise ped_hi gates use the "
                         "official test split as primary and CV on labelled tracks as secondary."),
    },
    "annotation": {
        "clip_window_s": [-2.0, 1.0],
        "sample_a_heuristic_excluded": 100, "sample_a_seed": 7,
        "sample_b": "all raw test-split onsets (default cell, every onset in [appear, event])",
        "sample_c_train_stratified": 150, "sample_c_seed": 11, "sample_c_strata": "set x label",
        "timing_subset": {"n": 100, "seed": 13,
                          "composition": ("80 moving-ego tracks with >= 1 raw GPS onset + 20 moving-ego tracks "
                                          "without, stratified by set; clip [appear - 1 s, event + 1 s], "
                                          "detector onset hidden")},
        "optional_d": "all remaining raw onsets (for D6 ped_hi coverage)",
        "labels": ["pedestrian", "non_pedestrian", "ambiguous"],
        "non_pedestrian_reasons": ["cut_in", "speed_bump", "turn_or_intersection_approach", "other_obstacle",
                                   "general_slowing"],
    },
    "gates": {
        "G0_rho_min": 0.10, "G1_coverage_min": 0.30, "G1_timing_err_max_s": "0.3, or the source resolution if coarser",
        "G1_icc_min": 0.7, "G1_kappa_min": 0.6, "G2_gee_p_max": 0.01, "probe_chance_range": [0.45, 0.55],
        "G3_alpha": 0.05, "G3_power": 0.8, "G4_min_models": 2, "min_per_class_auc": 5,
    },
    "stats": {"n_boot": 2000, "ci": 0.95, "boot_seed": 20261101, "unit": "pedestrian track"},
}

blob = json.dumps(cfg, indent=2, sort_keys=True).encode()
(OUT / "config.json").write_bytes(blob)
sha = hashlib.sha256(blob).hexdigest()
(OUT / "config.sha256").write_text(sha + "\n")
print(sha)
