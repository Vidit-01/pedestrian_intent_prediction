# Walk pilot Stage 4a: predicted walking through the text route (CPU only), pre-registration

Written and committed 11 Dec 2026, **before any Stage 4a number is computed**. The brief is the user's message of 11 Dec ("Run a free CPU step first", WP-20).
No new model passes. Every number is read from Stage 3 (`outputs/s3/`, 6,492 passes) or from existing cached scores and features.

## Data
- PIE train + val, 1,082 tracks, 34 clips.
- The frozen 5 clip-grouped folds (`folds_34clips.json`, WP-15). Every learned piece is **cross-fitted**: it is fitted on 4 folds and predicts the 5th.
- No PIE test, no JAAD.
- Crossing label: `label` in `cues_{train,val}.csv`. Walking annotation: `walking`.
- Stage 3 scores are averaged over the two answer orders:
  - C0 = P0;
  - for an estimate ŵ, **T-est** = PT-walk if ŵ = 1, else PT-stand.

## Walking estimators (binary ŵ per track; all cross-fitted with the same folds)

| Name | Continuous score | Binary rule |
|---|---|---|
| `native` | Qwen-3B's own yes/no walking answer, s = logP(Yes) − logP(No), order mean (train: KPa–d, val: D3; probe study's `native()`, person view) | s > 0 |
| `native_prev` | same s | s > t, where t is set on the 4 training folds so that the share above t equals their walking prevalence |
| `box` | LR on G6 box-motion features (`G_cx, G_cy, G_w, G_h, G_dcx, G_dh`; no ego-speed): scaler → L2 LR, C from the probe grid by inner GroupKFold(5) by clip | prevalence-matched threshold, set as for `native_prev` |
| `probe` | probe-study walking probe refit: Q, layer 27, static features (`frozen_probe.json`); scaler → PCA 256 → L2 LR, C by inner GroupKFold(5) by clip, refit inside each outer training set | prevalence-matched threshold, set as for `native_prev` |
| `true` | annotation | annotation (T-true = Stage 3 T1) |

- **Threshold rule.** Learned estimators use the prevalence-matched threshold for all estimators, so that every estimator's ŵ has about the annotated walking rate and differs only in ranking.
- **Sensitivity.** The LR's own 0.5 threshold (`box_05`, `probe_05`) is reported as a sensitivity row. It is never used for a decision.
- **Walking quality (x axis):** the walking AUC of the **binary** ŵ against the annotation (= balanced accuracy). The AUC of the continuous score is also reported.

## Per estimator
1. **T-est:** crossing AUC; **T-est − C0** with a 95% CI and a one-sided p.
2. **Label-only:** crossing AUC of ŵ itself.
3. **Late fusion:** a cross-fitted LR on standardised [C0, ŵ], with sklearn's default L2 and C = 1, not tuned. Report its pooled out-of-fold crossing AUC and **T-est − fusion** with a CI.

## Statistics
- Clip bootstrap: resample the 34 clips with replacement, B = 2000, seed 0. Each resample recomputes every AUC on the fixed out-of-fold predictions; there is no refit inside the bootstrap.
- CI: percentile 95%. One-sided p = (1 + #{Δ ≤ 0}) / (B + 1).
- **Single primary test: T-probe − C0.** Everything else is descriptive with CIs, so no multiplicity correction is applied.

## Dose-response
- **Points:** for the five primary estimators (`native`, `native_prev`, `box`, `probe`, `true`), x = binary walking AUC and y = T-est − C0, each with its bootstrap CI.
- **Line:** least-squares fit of y on x over the five points. The slope CI comes from the same clip bootstrap: each resample recomputes all x and y, then refits the line.
- **Required walking AUC:** x* = the walking AUC at which the fitted line reaches δ = 0.03.
- **Output:** a figure `outputs/s4a/dose_response.png`, plus the same rows in `stage4a_result.json`.

## Pre-registered reading (δ = 0.03)

| Result | Reading |
|---|---|
| T-probe − C0, lower 95% bound > 0 | The repair works with *predicted* walking |
| Gain rises steadily with walking AUC: Spearman(x, y) over the 5 points ≥ 0.9 **and** slope lower 95% bound > 0 | Better walking measurement buys predictable gains. **Stage 4 is worth it** if x* ≤ min(0.95, best non-oracle binary walking AUC + 0.10). Otherwise the needed walking AUC is out of reach for Stage 4 |
| For an estimator, the T-est − fusion CI lies inside [−δ, +δ] | Text delivery is **equivalent to late fusion** for that estimator; don't claim it is better |
| T-est − fusion: lower bound > 0, or upper bound < 0 | Text is better than, or worse than, late fusion |
| T-est − fusion: anything else | Text vs fusion unresolved at δ |
| T-probe − C0 CI includes 0 | Predicted walking isn't good enough yet; Stage 4 only if the dose-response row says it is worth it |

- Rows are read independently.
- **Stage 4 itself** (native-resolution crops, temporal vs static heads, pose) needs the user's approval in every case.
