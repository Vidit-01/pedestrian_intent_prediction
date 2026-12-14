# Phase 2b Step 1: geometry audit

**Tag: diagnostic on frozen test scores.** Bounds only the claim "the VLM adds nothing over geometry". Does not touch P1. Brackets: 95% clip-cluster CIs (2,000 resamples). Train = 5-fold cross-fitted (Phase 2a folds); val / test = G fitted on all of train S1.

## Data validity

| Split | S1 rebuilt from annotations vs existing samples | max feature diff |
|---|---|---|
| test | 694 vs 694, 0 mismatches | 2.3e-13 |
| val | 239 vs 239, 0 mismatches | 2.3e-13 |
| train | 843 vs 843, 0 mismatches | 2.3e-13 |

Refit full G on all train equals the frozen `stageB_models.pkl` G: True.

## G feature-group ablation (AUC)

| Features | train | val | test |
|---|---|---|---|
| full | 0.895 [0.86, 0.93] | 0.908 [0.88, 0.94] | 0.931 [0.90, 0.96] |
| only_position | 0.571 [0.49, 0.67] | 0.617 [0.51, 0.75] | 0.638 [0.58, 0.70] |
| drop_position | 0.899 [0.86, 0.93] | 0.906 [0.88, 0.93] | 0.927 [0.89, 0.95] |
| only_scale | 0.468 [0.40, 0.53] | 0.472 [0.35, 0.58] | 0.425 [0.33, 0.53] |
| drop_scale | 0.890 [0.85, 0.93] | 0.919 [0.90, 0.94] | 0.928 [0.89, 0.95] |
| only_motion | 0.786 [0.72, 0.84] | 0.838 [0.71, 0.91] | 0.837 [0.78, 0.88] |
| drop_motion | 0.898 [0.86, 0.93] | 0.891 [0.87, 0.92] | 0.917 [0.88, 0.95] |
| only_speed | 0.823 [0.77, 0.87] | 0.841 [0.79, 0.89] | 0.889 [0.84, 0.93] |
| drop_speed | 0.788 [0.74, 0.84] | 0.869 [0.77, 0.92] | 0.871 [0.83, 0.90] |
| n / crossers / clips | 843 / 227 / 23 | 239 / 53 / 11 | 694 / 197 / 19 |

## G AUC by time-to-event bin (frames)

| TTE | train | val | test |
|---|---|---|---|
| 30-40 | 0.927 [0.90, 0.95] (286 / 81 / 23) | 0.932 [0.89, 0.98] (93 / 23 / 11) | 0.919 [0.87, 0.96] (252 / 75 / 19) |
| 40-50 | 0.881 [0.82, 0.94] (278 / 76 / 23) | 0.894 [0.84, 0.98] (64 / 11 / 11) | 0.955 [0.93, 0.98] (215 / 62 / 19) |
| 50-60 | 0.891 [0.83, 0.95] (279 / 70 / 23) | 0.877 [0.77, 0.98] (82 / 19 / 11) | 0.924 [0.86, 0.97] (227 / 60 / 19) |

## G AUC by relative track position of the window end (quintiles within split)

| Quintile | train | val | test |
|---|---|---|---|
| Q1 | 0.952 [0.90, 0.99] (169 / 142 / 22; r 0.01–0.46) | 0.995 [0.98, 1.00] (47 / 37 / 11; r 0.04–0.36) | 0.925 [0.86, 0.98] (139 / 100 / 18; r 0.02–0.40) |
| Q2 | 0.942 [0.90, 0.98] (168 / 49 / 22; r 0.46–0.68) | 0.990 [0.98, 1.00] (49 / 14 / 11; r 0.36–0.64) | 0.979 [0.94, 1.00] (139 / 44 / 19; r 0.41–0.64) |
| Q3 | 0.937 [0.87, 0.99] (169 / 22 / 22; r 0.68–0.79) | 1.000 [1.00, 1.00] (47 / 1 / 9; r 0.64–0.78) | 0.986 [0.95, 1.00] (138 / 32 / 19; r 0.65–0.76) |
| Q4 | 0.940 [0.74, 0.99] (168 / 11 / 23; r 0.79–0.87) | 0.979 [0.94, 1.00] (48 / 1 / 8; r 0.78–0.86) | 0.966 [0.88, 1.00] (139 / 16 / 19; r 0.76–0.85) |
| Q5 | 0.912 [0.84, 0.96] (169 / 3 / 22; r 0.87–0.98) | n/a (48 / 0 / 8; r 0.86–0.98) | 0.978 [0.95, 1.00] (139 / 5 / 19; r 0.85–0.99) |
| mean r, crossers / non-crossers | 0.39 / 0.77 | 0.28 / 0.74 | 0.42 / 0.72 |

## Phase-matched sample (positives keep S1 windows; non-crossing windows matched on relative position)

| | train | val | test |
|---|---|---|---|
| G AUC, S1 | 0.895 [0.86, 0.93] | 0.908 [0.88, 0.94] | 0.931 [0.90, 0.96] |
| G AUC, phase-matched | 0.668 [0.61, 0.74] | 0.712 [0.66, 0.79] | 0.756 [0.69, 0.81] |
| Drop, S1 − phase-matched | +0.227 [+0.18, +0.28] | +0.196 [+0.13, +0.24] | +0.174 [+0.13, +0.23] |
| n / crossers / clips (PM) | 843 / 227 / 23 | 239 / 53 / 11 | 694 / 197 / 19 |
| mean r crossers / non-crossers (PM) | 0.39 / 0.39 | 0.28 / 0.31 | 0.42 / 0.43 |
| sampling log | {'neg_noncontiguous': 2, 'neg_bin_redrawn': 27} | {'neg_noncontiguous': 0, 'neg_bin_redrawn': 7} | {'neg_noncontiguous': 1, 'neg_bin_redrawn': 30} |

## What it shows

1. **Most of G's strength comes from ego speed and box motion.**
   - Speed alone gives 0.823 (train), 0.841 (val) and 0.889 (test).
   - Motion alone gives 0.786 / 0.838 / 0.837.
   - Position alone is weak (0.57–0.64). Scale alone is at or below chance (0.43–0.47).
   - Dropping any one group costs at most 0.11 (speed, train). The groups overlap.
2. **G's accuracy does not depend on how far ahead the event is.** G AUC is 0.88–0.96 in every 10-frame time-to-event bin on every split, with no consistent trend.
3. **The S1 sample has a strong phase difference between classes.**
   - Crossers' windows sit early in their tracks; non-crossers' windows sit late. Mean relative position is 0.42 against 0.72 on test, 0.39 against 0.77 on train and 0.28 against 0.74 on val.
   - The bottom quintile of relative position is 72% crossers on test; the top quintile is 4%.
4. **On a phase-matched sample, G loses about a fifth of its AUC.** Crossers keep their S1 windows; non-crossers are re-windowed so both classes have the same relative-position distribution (means now 0.42 / 0.43 on test).
   - G AUC falls by **0.174 [+0.13, +0.23] on test**, 0.196 on val and 0.227 on train, to 0.756 / 0.712 / 0.668.
   - It stays clearly above chance.

## What it means for the claim "the VLM adds nothing over geometry"

- That claim (`RESULTS_OVERALL.md` §7.12) was measured on S1. On S1, part of G's 0.93 reflects **where in the track each class's window was taken**, a property of the benchmark sampling rather than of pedestrian behaviour.
- So the claim holds **under S1 sampling only**. It should be read as "adds nothing over a geometry baseline that benefits from the S1 phase difference". On a phase-matched sample, geometry leaves much more room (AUC about 0.67–0.76).
- Whether the VLM or the true cues would add more there is **not measured**: no VLM scores exist for the re-windowed non-crossing tracks. That would need new GPU passes and is outside Phase 2b.
- **P1 is unaffected.** It compares two VLM routes on the same S1 windows and does not involve G.
