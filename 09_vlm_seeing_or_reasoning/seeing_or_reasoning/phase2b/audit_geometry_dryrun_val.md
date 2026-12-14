# Phase 2b Step 1: geometry audit (dryrun_val)

**Tag: diagnostic on frozen test scores.** Bounds only the claim "the VLM adds nothing over geometry". Does not touch P1. Brackets: 95% clip-cluster CIs (2,000 resamples). Train = 5-fold cross-fitted (Phase 2a folds); val / test = G fitted on all of train S1.

## Data validity

| Split | S1 rebuilt from annotations vs existing samples | max feature diff |
|---|---|---|
| val | 239 vs 239, 0 mismatches | 2.3e-13 |
| train | 843 vs 843, 0 mismatches | 2.3e-13 |

Refit full G on all train equals the frozen `stageB_models.pkl` G: True.

## G feature-group ablation (AUC)

| Features | val |
|---|---|
| full | 0.908 [0.88, 0.94] |
| only_position | 0.617 [0.51, 0.75] |
| drop_position | 0.906 [0.88, 0.93] |
| only_scale | 0.472 [0.35, 0.58] |
| drop_scale | 0.919 [0.90, 0.94] |
| only_motion | 0.838 [0.71, 0.91] |
| drop_motion | 0.891 [0.87, 0.92] |
| only_speed | 0.841 [0.79, 0.89] |
| drop_speed | 0.869 [0.77, 0.92] |
| n / crossers / clips | 239 / 53 / 11 |

## G AUC by time-to-event bin (frames)

| TTE | val |
|---|---|
| 30-40 | 0.932 [0.89, 0.98] (93 / 23 / 11) |
| 40-50 | 0.894 [0.84, 0.98] (64 / 11 / 11) |
| 50-60 | 0.877 [0.77, 0.98] (82 / 19 / 11) |

## G AUC by relative track position of the window end (quintiles within split)

| Quintile | val |
|---|---|
| Q1 | 0.995 [0.98, 1.00] (47 / 37 / 11; r 0.04–0.36) |
| Q2 | 0.990 [0.98, 1.00] (49 / 14 / 11; r 0.36–0.64) |
| Q3 | 1.000 [1.00, 1.00] (47 / 1 / 9; r 0.64–0.78) |
| Q4 | 0.979 [0.94, 1.00] (48 / 1 / 8; r 0.78–0.86) |
| Q5 | n/a (48 / 0 / 8; r 0.86–0.98) |
| mean r, crossers / non-crossers | 0.28 / 0.74 |

## Phase-matched sample (positives keep S1 windows; non-crossing windows matched on relative position)

| | val |
|---|---|
| G AUC, S1 | 0.908 [0.88, 0.94] |
| G AUC, phase-matched | 0.712 [0.66, 0.79] |
| Drop, S1 − phase-matched | +0.196 [+0.13, +0.24] |
| n / crossers / clips (PM) | 239 / 53 / 11 |
| mean r crossers / non-crossers (PM) | 0.28 / 0.31 |
| sampling log | {'neg_noncontiguous': 0, 'neg_bin_redrawn': 7} |
