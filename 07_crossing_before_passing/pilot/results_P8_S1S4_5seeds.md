# Results: Phase 1, confirming the S1-S4 trade-off with 5 seeds (GATE A)

Run 2026-11-20 on the local RTX 3050. Config frozen before any modelling: `phase2_config.json` (SHA-256 `182a63aa4651a57fb0992603dfd7828e3899b9d7927244c1ec958094bf218466`). Repaired typing (`rep`), official PIE split, **test = set03 only**; early stopping on validation only. E-GRU, seeds 0-4. Pedestrian-clustered bootstrap, **B = 2000**, 95% percentile CIs, resampled pedestrians shared across models (paired). Every cell below is the **mean of 5 seeds** with the CI of that mean; per-seed values are in the appendix. Code: `code/p8_build_matched.py`, `p8_train.py`, `p8_eval.py`. Raw numbers: `results/p8_summary.json`, `results/p8_tables.md`.

Subsets (landmarks of set03; 2 s = 10 bins): S1 = cross vs pass, both 1-2 s before the outcome; S2 = cross vs pass within 2 s; S3 = cross within 2 s vs no outcome in the next 2 s; S4 = cross within 2 s vs all other landmarks. Scores: probability outputs for the binary models, cumulative crossing incidence at 2 s for CR. AUC unweighted apart from the bootstrap pedestrian weights.

## GATE A: FAILED
Frozen condition (F2 features): B-std's S1 minus S3 gap **and** B-lm's S3 minus S1 gap both have CIs excluding 0.

| feats | B-std: S1 - S3 | B-lm: S3 - S1 | B-lm-2s: S3 - S1 | CR: S3 - S1 |
|---|---|---|---|---|
| F0 | 0.502 [0.467, 0.535] | 0.002 [-0.026, 0.029] | -0.004 [-0.030, 0.022] | 0.028 [-0.001, 0.057] |
| F1 | 0.460 [0.426, 0.495] | -0.023 [-0.049, 0.003] | 0.041 [0.014, 0.068] | 0.089 [0.061, 0.119] |
| F2 | 0.448 [0.414, 0.480] | 0.015 [-0.010, 0.040] | 0.052 [0.025, 0.079] | 0.112 [0.085, 0.141] |

- **B-std half: confirmed.** At F2 the gap is 0.448 [0.414, 0.480]; F0 and F1 are similar. This is not a seed effect.
- **B-lm half: not confirmed.** At F2 the gap is 0.015 [-0.010, 0.040] (F0 0.002, F1 -0.023, both CIs include 0). The binary "cross within 4 s" landmark model is roughly flat across S1-S3.
- The reverse profile does appear for **CR** (S3 - S1 = 0.112 [0.085, 0.141] at F2; 0.089 at F1) and for **B-lm-2s** (0.052 [0.025, 0.079] at F2; 0.041 at F1), but those are not the pre-registered B-lm test. Per the plan, Phase 3 (architecture) is not run; Phase 2 follows.

## Table 1: own windows and S1-S4 (mean of 5 seeds [95% CI])
| model | feats | own windows | S1 (cross vs pass 1-2 s) | S2 (cross vs pass <=2 s) | S3 (cross vs nothing in 2 s) | S4 (cross vs all other) |
|---|---|---|---|---|---|---|
| B-std | F0 | 0.866 [0.834, 0.896] | 0.894 [0.862, 0.924] | 0.918 [0.893, 0.941] | 0.392 [0.362, 0.423] | 0.465 [0.434, 0.497] |
| B-std | F1 | 0.926 [0.903, 0.946] | 0.959 [0.943, 0.974] | 0.967 [0.955, 0.977] | 0.500 [0.463, 0.534] | 0.564 [0.530, 0.597] |
| B-std | F2 | 0.879 [0.847, 0.908] | 0.908 [0.877, 0.936] | 0.922 [0.894, 0.947] | 0.459 [0.427, 0.492] | 0.523 [0.490, 0.557] |
| B-lm | F0 | 0.680 [0.641, 0.718] | 0.692 [0.651, 0.731] | 0.757 [0.721, 0.790] | 0.694 [0.660, 0.729] | 0.702 [0.669, 0.736] |
| B-lm | F1 | 0.769 [0.729, 0.808] | 0.790 [0.749, 0.829] | 0.850 [0.817, 0.880] | 0.766 [0.738, 0.796] | 0.778 [0.749, 0.807] |
| B-lm | F2 | 0.694 [0.651, 0.734] | 0.709 [0.663, 0.750] | 0.784 [0.745, 0.818] | 0.724 [0.689, 0.758] | 0.732 [0.697, 0.765] |
| B-lm-2s | F0 | 0.691 [0.651, 0.728] | 0.701 [0.661, 0.738] | 0.748 [0.712, 0.782] | 0.697 [0.662, 0.732] | 0.704 [0.670, 0.739] |
| B-lm-2s | F1 | 0.728 [0.686, 0.770] | 0.741 [0.698, 0.783] | 0.815 [0.781, 0.849] | 0.782 [0.753, 0.811] | 0.787 [0.758, 0.815] |
| B-lm-2s | F2 | 0.680 [0.635, 0.722] | 0.691 [0.644, 0.735] | 0.764 [0.724, 0.801] | 0.744 [0.709, 0.776] | 0.746 [0.712, 0.779] |
| CR | F0 | 0.750 [0.711, 0.788] | 0.703 [0.657, 0.748] | 0.755 [0.717, 0.793] | 0.730 [0.698, 0.764] | 0.734 [0.701, 0.768] |
| CR | F1 | 0.753 [0.712, 0.793] | 0.693 [0.647, 0.738] | 0.805 [0.773, 0.835] | 0.782 [0.753, 0.811] | 0.785 [0.756, 0.814] |
| CR | F2 | 0.707 [0.670, 0.742] | 0.641 [0.597, 0.682] | 0.741 [0.707, 0.774] | 0.753 [0.725, 0.783] | 0.752 [0.723, 0.780] |
| B-std | G_ego | 0.825 [0.787, 0.860] | 0.839 [0.801, 0.877] | 0.848 [0.813, 0.882] | 0.548 [0.512, 0.584] | 0.589 [0.553, 0.626] |
| B-std | G_hgt | 0.881 [0.854, 0.906] | 0.922 [0.902, 0.942] | 0.938 [0.923, 0.952] | 0.446 [0.413, 0.481] | 0.514 [0.483, 0.547] |
| B-std | G_xyv | 0.923 [0.900, 0.944] | 0.949 [0.931, 0.966] | 0.954 [0.940, 0.967] | 0.603 [0.563, 0.643] | 0.652 [0.613, 0.688] |

Observed: window-trained B-std scores 0.87-0.93 on its own windows and 0.89-0.97 on S1/S2, but 0.39-0.50 on S3 and 0.47-0.56 on S4 (at or below chance). Landmark-trained models are lower on windows (0.68-0.77) and flat-to-higher on S3.

## Phase controls (matched windows and frames-to-end-stratified AUC)
Matched windows are the reference rule reproduced earlier (`results_P5`); frames-to-end alone scores **0.823 [0.791, 0.854]** on this test set. Landmark-trained models are scored on the matched test windows without retraining; B-std appears twice (trained on original windows; retrained on matched windows).

| model | feats | matched-test AUC | frames-to-end-stratified AUC |
|---|---|---|---|
| B-std (trained on original windows) | F0 | 0.532 [0.486, 0.577] | 0.417 [0.361, 0.470] |
| B-std (trained on original windows) | F1 | 0.484 [0.440, 0.528] | 0.433 [0.384, 0.479] |
| B-std (trained on original windows) | F2 | 0.592 [0.549, 0.633] | 0.489 [0.442, 0.537] |
| B-lm (landmark-trained) | F0 | 0.757 [0.719, 0.795] | 0.739 [0.694, 0.783] |
| B-lm (landmark-trained) | F1 | 0.826 [0.794, 0.858] | 0.821 [0.785, 0.858] |
| B-lm (landmark-trained) | F2 | 0.769 [0.730, 0.807] | 0.761 [0.715, 0.805] |
| B-lm-2s (landmark-trained) | F0 | 0.776 [0.738, 0.811] | 0.751 [0.707, 0.794] |
| B-lm-2s (landmark-trained) | F1 | 0.856 [0.828, 0.884] | 0.850 [0.817, 0.881] |
| B-lm-2s (landmark-trained) | F2 | 0.804 [0.769, 0.840] | 0.803 [0.762, 0.842] |
| CR (landmark-trained) | F0 | 0.822 [0.788, 0.855] | 0.801 [0.762, 0.840] |
| CR (landmark-trained) | F1 | 0.840 [0.808, 0.871] | 0.839 [0.803, 0.872] |
| CR (landmark-trained) | F2 | 0.805 [0.772, 0.838] | 0.801 [0.763, 0.837] |
| B-std (retrained on matched windows) | F0 | 0.862 [0.833, 0.889] | 0.839 [0.803, 0.875] |
| B-std (retrained on matched windows) | F1 | 0.883 [0.856, 0.906] | 0.861 [0.827, 0.893] |
| B-std (retrained on matched windows) | F2 | 0.857 [0.827, 0.887] | 0.826 [0.786, 0.866] |
| B-std (trained on original windows) | G_ego | 0.749 [0.709, 0.787] | 0.677 [0.631, 0.725] |
| B-std (trained on original windows) | G_hgt | 0.457 [0.415, 0.497] | 0.381 [0.334, 0.426] |
| B-std (trained on original windows) | G_xyv | 0.634 [0.586, 0.683] | 0.579 [0.523, 0.634] |
| B-std (retrained on matched windows) | G_ego | 0.736 [0.696, 0.773] | 0.668 [0.622, 0.716] |
| B-std (retrained on matched windows) | G_hgt | 0.876 [0.849, 0.901] | 0.865 [0.835, 0.894] |
| B-std (retrained on matched windows) | G_xyv | 0.842 [0.810, 0.874] | 0.808 [0.768, 0.847] |

Observed: B-std trained on the original windows collapses on matched windows (0.48-0.59; stratified 0.42-0.49); retrained on matched windows it recovers (0.86-0.88). Landmark-trained B-lm and CR score 0.76-0.86 on matched windows without retraining, and stratifying by frames-to-end barely changes them (e.g. B-lm F2 0.769 vs 0.761).

## What carries the signal: single-feature-group B-std (5 seeds)
| B-std features | own windows | S1 | S3 | S4 | matched-test (matched-trained) | stratified (matched-trained) |
|---|---|---|---|---|---|---|
| ego speed + acceleration only | 0.825 [0.787, 0.860] | 0.839 [0.801, 0.877] | 0.548 [0.512, 0.584] | 0.589 [0.553, 0.626] | 0.736 [0.696, 0.773] | 0.668 [0.622, 0.716] |
| box height + height growth only (distance proxy) | 0.881 [0.854, 0.906] | 0.922 [0.902, 0.942] | 0.446 [0.413, 0.481] | 0.514 [0.483, 0.547] | 0.876 [0.849, 0.901] | 0.865 [0.835, 0.894] |
| box centre x/y + velocity only | 0.923 [0.900, 0.944] | 0.949 [0.931, 0.966] | 0.603 [0.563, 0.643] | 0.652 [0.613, 0.688] | 0.842 [0.810, 0.874] | 0.808 [0.768, 0.847] |
| F0 = ego + height (4 features) | 0.866 [0.834, 0.896] | 0.894 [0.862, 0.924] | 0.392 [0.362, 0.423] | 0.465 [0.434, 0.497] | 0.862 [0.833, 0.889] | 0.839 [0.803, 0.875] |
| F1 = box only (7) | 0.926 [0.903, 0.946] | 0.959 [0.943, 0.974] | 0.500 [0.463, 0.534] | 0.564 [0.530, 0.597] | 0.883 [0.856, 0.906] | 0.861 [0.827, 0.893] |
| F2 = all (9) | 0.879 [0.847, 0.908] | 0.908 [0.877, 0.936] | 0.459 [0.427, 0.492] | 0.523 [0.490, 0.557] | 0.857 [0.827, 0.887] | 0.826 [0.786, 0.866] |

Observed:
- **Box height + growth alone** gives own windows 0.881, S1 0.922 and, when retrained on matched windows, 0.876 (stratified 0.865). On S3 it is 0.446, below chance.
- **Box centre x/y + velocity alone** is the strongest on windows (0.923) and keeps 0.808 stratified; S3 0.603.
- **Ego speed + acceleration alone** is the weakest cross-vs-pass signal (own 0.825, S1 0.839; stratified matched 0.668) but, together with box x/y + velocity (0.603), is one of the two groups above chance on S3 (ego-only 0.548).
- So the earlier reading "F0 = ego-speed exposure" attributes too much to ego speed: the box-height (distance) part of F0 carries most of its window AUC. Hypothesis, not tested here: box height acts as a time-until-passed proxy.

## S3 hypothesis: does "slow ego + small box" get scored as crossing?
B-std (F0) 5-seed mean logit on S3 (n positives = 719, controls = 12158). Figure: `results/figs/s3_bstd_f0.png`. Small box = bottom tercile of box height (height <= 0.053 of image height); slow = ego <= 5 km/h at the landmark; median positive logit = 1.36.

| cell | S3 controls | S3 positives | controls scored above the median positive | mean logit, controls | mean logit, positives |
|---|---|---|---|---|---|
| slow ego (<=5 km/h) & small box (bottom tercile height) | 1970 | 36 | 98.3% | 2.34 | 2.24 |
| slow ego & larger box | 5527 | 487 | 79.6% | 1.75 | 1.17 |
| faster ego & small box | 2258 | 30 | 23.4% | 0.13 | -0.19 |
| faster ego & larger box | 2403 | 166 | 19.1% | -0.33 | -0.71 |

- Spearman correlation of the score with ego speed: **-0.68** among controls, -0.40 among positives; with box height: -0.17 (controls), -0.49 (positives).
- Within-cell AUC (positives vs controls): slow&small 0.33, slow&large 0.30, fast&small 0.44, fast&large 0.46. All are below 0.5: even within a cell, controls outrank positives.
- **Observed:** the answer is yes for the slow-ego/small-box cell (98% of its 1,970 controls outscore the median positive; mean logit 2.34 vs 2.24 for the 36 positives there). But slow ego with a *larger* box is nearly as bad (80%), while fast-ego cells are 19-23%. Ego speed, not box size, is the main driver of high scores on S3 controls; box size adds to it.
- **Hypothesis (not tested):** B-std learned "slow ego => about to cross" because every window negative in the benchmark is a fast-moving car-passing event.

## Limits
- Annotation features only; GRU only (LR hazard heads were under-trained earlier and are not used here).
- S3's positives in the extreme cell are few (n = 36), so cell-level means are noisy even though the share of controls is based on 1,970.
- B-lm's flat profile is one pre-registered model; B-lm-2s and CR show a profile, so "landmark training reverses the trade-off" is not a general finding of this phase.
- Test set is a single official split (set03); pedestrians are clustered, landmarks within a pedestrian are not independent (the bootstrap handles that).

## Appendix: per-seed values
| model | feats | metric | seed0 | seed1 | seed2 | seed3 | seed4 | mean |
|---|---|---|---|---|---|---|---|---|
| B-std | F0 | own | 0.866 | 0.869 | 0.864 | 0.864 | 0.867 | 0.866 |
| B-std | F0 | S1 | 0.895 | 0.898 | 0.892 | 0.893 | 0.895 | 0.894 |
| B-std | F0 | S2 | 0.918 | 0.923 | 0.919 | 0.916 | 0.915 | 0.918 |
| B-std | F0 | S3 | 0.387 | 0.398 | 0.391 | 0.392 | 0.393 | 0.392 |
| B-std | F0 | S4 | 0.461 | 0.470 | 0.464 | 0.464 | 0.465 | 0.465 |
| B-std | F1 | own | 0.927 | 0.920 | 0.927 | 0.926 | 0.928 | 0.926 |
| B-std | F1 | S1 | 0.961 | 0.955 | 0.958 | 0.959 | 0.963 | 0.959 |
| B-std | F1 | S2 | 0.967 | 0.963 | 0.968 | 0.966 | 0.969 | 0.967 |
| B-std | F1 | S3 | 0.493 | 0.526 | 0.489 | 0.494 | 0.496 | 0.500 |
| B-std | F1 | S4 | 0.559 | 0.586 | 0.555 | 0.559 | 0.562 | 0.564 |
| B-std | F2 | own | 0.885 | 0.869 | 0.869 | 0.890 | 0.880 | 0.879 |
| B-std | F2 | S1 | 0.916 | 0.898 | 0.899 | 0.919 | 0.907 | 0.908 |
| B-std | F2 | S2 | 0.928 | 0.918 | 0.914 | 0.929 | 0.922 | 0.922 |
| B-std | F2 | S3 | 0.538 | 0.414 | 0.413 | 0.499 | 0.433 | 0.459 |
| B-std | F2 | S4 | 0.592 | 0.483 | 0.482 | 0.559 | 0.500 | 0.523 |
| B-lm | F0 | own | 0.724 | 0.667 | 0.628 | 0.692 | 0.691 | 0.680 |
| B-lm | F0 | S1 | 0.742 | 0.676 | 0.635 | 0.706 | 0.702 | 0.692 |
| B-lm | F0 | S2 | 0.802 | 0.752 | 0.681 | 0.783 | 0.764 | 0.757 |
| B-lm | F0 | S3 | 0.696 | 0.692 | 0.697 | 0.690 | 0.696 | 0.694 |
| B-lm | F0 | S4 | 0.710 | 0.700 | 0.695 | 0.702 | 0.705 | 0.702 |
| B-lm | F1 | own | 0.727 | 0.773 | 0.790 | 0.788 | 0.767 | 0.769 |
| B-lm | F1 | S1 | 0.745 | 0.793 | 0.809 | 0.815 | 0.785 | 0.790 |
| B-lm | F1 | S2 | 0.815 | 0.847 | 0.857 | 0.873 | 0.856 | 0.850 |
| B-lm | F1 | S3 | 0.761 | 0.772 | 0.759 | 0.770 | 0.768 | 0.766 |
| B-lm | F1 | S4 | 0.768 | 0.782 | 0.773 | 0.784 | 0.780 | 0.778 |
| B-lm | F2 | own | 0.681 | 0.639 | 0.723 | 0.716 | 0.711 | 0.694 |
| B-lm | F2 | S1 | 0.689 | 0.647 | 0.743 | 0.737 | 0.730 | 0.709 |
| B-lm | F2 | S2 | 0.768 | 0.729 | 0.813 | 0.808 | 0.799 | 0.784 |
| B-lm | F2 | S3 | 0.729 | 0.734 | 0.720 | 0.722 | 0.715 | 0.724 |
| B-lm | F2 | S4 | 0.734 | 0.734 | 0.733 | 0.734 | 0.727 | 0.732 |
| B-lm-2s | F0 | own | 0.694 | 0.731 | 0.668 | 0.707 | 0.653 | 0.691 |
| B-lm-2s | F0 | S1 | 0.704 | 0.746 | 0.677 | 0.722 | 0.655 | 0.701 |
| B-lm-2s | F0 | S2 | 0.757 | 0.802 | 0.740 | 0.783 | 0.659 | 0.748 |
| B-lm-2s | F0 | S3 | 0.698 | 0.691 | 0.704 | 0.697 | 0.694 | 0.697 |
| B-lm-2s | F0 | S4 | 0.707 | 0.706 | 0.709 | 0.709 | 0.689 | 0.704 |
| B-lm-2s | F1 | own | 0.735 | 0.704 | 0.712 | 0.723 | 0.768 | 0.728 |
| B-lm-2s | F1 | S1 | 0.751 | 0.711 | 0.728 | 0.731 | 0.785 | 0.741 |
| B-lm-2s | F1 | S2 | 0.827 | 0.795 | 0.806 | 0.800 | 0.849 | 0.815 |
| B-lm-2s | F1 | S3 | 0.782 | 0.779 | 0.781 | 0.781 | 0.787 | 0.782 |
| B-lm-2s | F1 | S4 | 0.788 | 0.781 | 0.785 | 0.784 | 0.795 | 0.787 |
| B-lm-2s | F2 | own | 0.699 | 0.668 | 0.646 | 0.648 | 0.741 | 0.680 |
| B-lm-2s | F2 | S1 | 0.715 | 0.683 | 0.653 | 0.652 | 0.755 | 0.691 |
| B-lm-2s | F2 | S2 | 0.796 | 0.760 | 0.732 | 0.721 | 0.811 | 0.764 |
| B-lm-2s | F2 | S3 | 0.746 | 0.748 | 0.739 | 0.738 | 0.748 | 0.744 |
| B-lm-2s | F2 | S4 | 0.753 | 0.749 | 0.738 | 0.736 | 0.757 | 0.746 |
| CR | F0 | own | 0.762 | 0.742 | 0.775 | 0.766 | 0.703 | 0.750 |
| CR | F0 | S1 | 0.721 | 0.690 | 0.742 | 0.731 | 0.631 | 0.703 |
| CR | F0 | S2 | 0.771 | 0.747 | 0.788 | 0.792 | 0.677 | 0.755 |
| CR | F0 | S3 | 0.733 | 0.725 | 0.733 | 0.730 | 0.730 | 0.730 |
| CR | F0 | S4 | 0.739 | 0.728 | 0.741 | 0.738 | 0.723 | 0.734 |
| CR | F1 | own | 0.793 | 0.716 | 0.696 | 0.762 | 0.798 | 0.753 |
| CR | F1 | S1 | 0.770 | 0.627 | 0.610 | 0.703 | 0.753 | 0.693 |
| CR | F1 | S2 | 0.861 | 0.771 | 0.742 | 0.800 | 0.849 | 0.805 |
| CR | F1 | S3 | 0.789 | 0.778 | 0.777 | 0.778 | 0.786 | 0.782 |
| CR | F1 | S4 | 0.799 | 0.777 | 0.772 | 0.781 | 0.795 | 0.785 |
| CR | F2 | own | 0.764 | 0.752 | 0.764 | 0.512 | 0.742 | 0.707 |
| CR | F2 | S1 | 0.718 | 0.686 | 0.696 | 0.409 | 0.696 | 0.641 |
| CR | F2 | S2 | 0.805 | 0.776 | 0.785 | 0.537 | 0.801 | 0.741 |
| CR | F2 | S3 | 0.759 | 0.766 | 0.757 | 0.737 | 0.749 | 0.753 |
| CR | F2 | S4 | 0.765 | 0.768 | 0.761 | 0.709 | 0.756 | 0.752 |
| B-std | G_ego | own | 0.826 | 0.825 | 0.823 | 0.826 | 0.823 | 0.825 |
| B-std | G_ego | S1 | 0.841 | 0.839 | 0.838 | 0.841 | 0.838 | 0.839 |
| B-std | G_ego | S2 | 0.849 | 0.848 | 0.847 | 0.850 | 0.847 | 0.848 |
| B-std | G_ego | S3 | 0.548 | 0.547 | 0.548 | 0.548 | 0.548 | 0.548 |
| B-std | G_ego | S4 | 0.589 | 0.589 | 0.589 | 0.590 | 0.589 | 0.589 |
| B-std | G_hgt | own | 0.897 | 0.885 | 0.866 | 0.880 | 0.876 | 0.881 |
| B-std | G_hgt | S1 | 0.938 | 0.927 | 0.907 | 0.921 | 0.917 | 0.922 |
| B-std | G_hgt | S2 | 0.953 | 0.941 | 0.926 | 0.935 | 0.934 | 0.938 |
| B-std | G_hgt | S3 | 0.407 | 0.467 | 0.434 | 0.484 | 0.440 | 0.446 |
| B-std | G_hgt | S4 | 0.482 | 0.532 | 0.502 | 0.546 | 0.509 | 0.514 |
| B-std | G_xyv | own | 0.921 | 0.924 | 0.922 | 0.923 | 0.924 | 0.923 |
| B-std | G_xyv | S1 | 0.947 | 0.949 | 0.949 | 0.948 | 0.950 | 0.949 |
| B-std | G_xyv | S2 | 0.952 | 0.957 | 0.951 | 0.953 | 0.958 | 0.954 |
| B-std | G_xyv | S3 | 0.620 | 0.591 | 0.607 | 0.600 | 0.597 | 0.603 |
| B-std | G_xyv | S4 | 0.666 | 0.641 | 0.655 | 0.649 | 0.647 | 0.652 |
