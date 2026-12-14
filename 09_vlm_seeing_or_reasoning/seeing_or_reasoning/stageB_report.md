# Stage B report: geometry-hard split and CPU references (PIE val)

*Code: `src/stageB.py`, `src/sor_stats.py`. Numbers: `stageB_results.json`; per-track: `stageB_val_predictions.csv`, `geometry_split.csv`. CIs: clip-cluster bootstrap (2,000; primary) in brackets; track-bootstrap and DeLong CIs are in the JSON. All models are trained on train only (843 tracks, 23 clips) and evaluated on val (239 tracks, 11 clips).*

## B1–B2: geometry model and split

- G (pilot B-LR, 10 features), leave-one-clip-out over train + val (34 clips): AUC train 0.900, val 0.910.
- Threshold maximising balanced accuracy on train OOF: p = 0.183 (balanced accuracy 0.817).

| Split / subset | n | positives | clips | positive rate |
|---|---|---|---|---|
| train/all | 843 | 227 | 23 | 0.269 |
| train/H | 288 | 120 | 23 | 0.417 |
| train/E | 555 | 107 | 23 | 0.193 |
| train/H30 | 253 | 133 | 21 | 0.526 |
| train/H_unsure_only | 99 | 99 | 17 | 1.0 |
| train/H_miscls | 189 | 21 | 22 | 0.111 |
| val/all | 239 | 53 | 11 | 0.222 |
| val/H | 66 | 33 | 11 | 0.5 |
| val/E | 173 | 20 | 11 | 0.116 |
| val/H30 | 72 | 39 | 11 | 0.542 |
| val/H_unsure_only | 23 | 23 | 8 | 1.0 |
| val/H_miscls | 43 | 10 | 9 | 0.233 |

H = unsure (|p_G − 0.5| < 0.25) or misclassified at that threshold; E = complement; H30 = bottom 30% of per-track log-likelihood of the true label (sensitivity).

## B3–B4: AUC on val by slice (clip-cluster 95% CI)

| Predictor | all | H | E | H30 (sens.) | all excl. flagged |
|---|---|---|---|---|---|
| R1-cues (LR, 5 cue indicators) | 0.804 [0.68, 0.86] | 0.749 [0.57, 0.90] | 0.813 [0.67, 0.91] | 0.747 [0.58, 0.90] | 0.804 [0.68, 0.86] |
| R1-full (cues + G features) | 0.937 [0.91, 0.96] | 0.685 [0.49, 0.79] | 0.996 [0.99, 1.00] | 0.691 [0.50, 0.80] | 0.937 [0.91, 0.96] |
| R1-GBT cues only | 0.816 [0.75, 0.85] | 0.780 [0.63, 0.94] | 0.810 [0.67, 0.91] | 0.777 [0.63, 0.94] | 0.816 [0.75, 0.85] |
| R1-GBT full | 0.885 [0.82, 0.93] | 0.598 [0.39, 0.72] | 0.972 [0.92, 1.00] | 0.608 [0.39, 0.74] | 0.884 [0.82, 0.93] |
| G alone (trained on train) | 0.908 [0.88, 0.94] | 0.506 [0.32, 0.64] *(chance by construction; not a comparison)* | 0.999 [1.00, 1.00] | 0.527 [0.36, 0.66] *(idem)* | 0.908 [0.88, 0.93] |
| Pilot C1 = R0 (Qwen-3B, video + speed) | 0.599 [0.41, 0.72] | 0.482 [0.26, 0.65] | 0.660 [0.39, 0.83] | 0.524 [0.32, 0.69] | 0.598 [0.41, 0.72] |
| Pilot C2 (video, no speed text) | 0.526 [0.35, 0.63] | 0.550 [0.28, 0.78] | 0.498 [0.29, 0.66] | 0.568 [0.32, 0.79] | 0.525 [0.35, 0.63] |
| Pilot C3 (gray frames + speed) | 0.585 [0.49, 0.69] | 0.504 [0.27, 0.72] | 0.613 [0.50, 0.74] | 0.512 [0.28, 0.73] | 0.586 [0.49, 0.69] |
| Pilot C4 (gray frames, no speed: constant score) | 0.500 [0.50, 0.50] | 0.500 [0.50, 0.50] | 0.500 [0.50, 0.50] | 0.500 [0.50, 0.50] | 0.500 [0.50, 0.50] |
| Pilot C5 (pedestrian masked) | 0.621 [0.41, 0.73] | 0.525 [0.31, 0.66] | 0.676 [0.44, 0.84] | 0.573 [0.38, 0.71] | 0.621 [0.41, 0.73] |
| Pilot C6 (same-size area masked elsewhere) | 0.602 [0.42, 0.72] | 0.474 [0.25, 0.63] | 0.666 [0.40, 0.84] | 0.520 [0.31, 0.68] | 0.601 [0.42, 0.72] |

**Incremental value over geometry (paired, same tracks):**

| Quantity | all | H | E | all excl. flagged |
|---|---|---|---|---|
| AUC(R1-full) − AUC(G) | +0.029 [+0.01, +0.04] | +0.179 [+0.08, +0.29] | -0.003 [-0.01, +0.00] | +0.029 [+0.01, +0.04] |
| AUC(R1-GBT full) − AUC(G) | -0.023 [-0.10, +0.02] | +0.092 [-0.06, +0.27] | -0.027 [-0.08, +0.00] | -0.023 [-0.10, +0.02] |
| AUC(R1-cues) − AUC(C1) | +0.205 [+0.05, +0.38] | +0.267 [+0.04, +0.54] | +0.153 [-0.03, +0.41] | +0.206 [+0.05, +0.38] |

**Oracle cue as a score (univariate AUC on val):**

| Cue | all | H | E |
|---|---|---|---|
| walking | 0.696 | 0.742 | 0.632 |
| looking | 0.454 | 0.515 | 0.414 |
| intersection | 0.644 | 0.606 | 0.671 |
| control | 0.646 | 0.612 | 0.691 |

**Fits (train, clip-grouped 5-fold CV):** R1-cues C = 0.01 (CV AUC 0.780); R1-full C = 0.1 (CV AUC 0.932); GBT cues {'max_depth': 3, 'min_samples_leaf': 5, 'n_estimators': 200} (CV 0.787); GBT full {'max_depth': 3, 'min_samples_leaf': 5, 'n_estimators': 200} (CV 0.942).

**Cue directions (D18: read from GBT, not LR coefficients).** GBT cues-only, train, mean predicted P(cross) when setting the cue for every train track (partial dependence): walking +0.296; looking -0.015; intersection +0.131; control=0: 0.098; control=1: 0.638; control=2: 0.305. Standardised LR coefficients (descriptive only): walking +0.46, looking -0.03, intersection +0.28, ctrl1 +0.28, ctrl2 +0.27.

## B5: framing (val, descriptive; claims come from test)

- **The oracle behaviour/scene cues carry signal on their own.** R1-cues reaches 0.804 [0.68, 0.86]; the GBT version 0.816. This clears the idea doc's feasibility level (0.75), which is not a gate in this prompt. So outcome F ("cues carry little signal") is not where val points.
- **Oracle cues add value where geometry fails.**
  - On H (66 tracks, 33 positives, 11 clips): AUC(R1-full) − AUC(G) = **+0.179 [+0.08, +0.29]**.
  - On all tracks: +0.029 [+0.01, +0.04].
  - On E: −0.003.
  - This matches the first two rows of the geometry-hard outcome table ("oracle cues help"). Which of them applies depends on VLM perception (Stage D).
- **The end-to-end VLM is at chance on H.** C1 (R0) = 0.482 [0.26, 0.65], against 0.660 on E. All of the pilot's small signal sits on the geometry-easy tracks.
- **Walking is the strongest single cue on H** (0.742). Looking is ≈ chance on H (0.515) and inverted on E (0.414).
- **The GBT shows an interaction the LR can't express.** "Marked crossing only" (control = 1) has the highest partial-dependence P(cross), 0.64, against 0.31 for controlled and 0.10 for none. This rests on only 30 train tracks.
- **Caveats.**
  - H is defined from G's own errors, so its positive rate (0.50) differs from E's (0.12).
  - Val has 11 clips, so the CIs are wide.
  - The exclude-flagged line (1 track) changes nothing beyond the third decimal.
