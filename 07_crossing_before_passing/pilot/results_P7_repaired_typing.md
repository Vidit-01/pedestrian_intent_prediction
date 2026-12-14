# Results: P1-P3 re-run under the repaired typing (after G0)

Run 2026-11-20 on the local RTX 3050. Typing rule: **border exit = pass for every non-crossing track, no PIE speed condition, "irrelevant" tracks typed by the end rule** (variant `rep`, `code/common.py`). Everything else (features, models, seeds, gates, thresholds) is unchanged from the frozen config. Old-typing outputs are kept in `old_typing/`. Rule change logged as D11/D12 in `deviations.md`. G0 behind this repair is a model-rater check (`results_P6_G0.md`), narrowly passed.

## What changed in the data
- PIE landmarks 37,455 -> 37,469; test passes 3,477 -> 3,583; track-end censoring before the horizon 433 -> 238 landmarks. JAAD landmarks 17,228 -> 17,224; censored before horizon 6,115 -> 6,345.
- Crossing events and window datasets are identical (typing does not touch crossers or WACV windows).

## Gates: old vs repaired typing

| Gate | Old typing | Repaired typing | Outcome |
|---|---|---|---|
| G1 (a) F0-only B-std AUC, P-std | 0.871 [0.840, 0.901] | 0.871 [0.840, 0.901] | pass (unchanged) |
| G1 (b) drop P-std to P-lm (2 s) | 0.284 [0.250, 0.318] | 0.283 [0.249, 0.317] | pass (unchanged) |
| G2 CR minus B-std, P-std (need >= -0.02) | -0.202 [-0.248, -0.165] | -0.118 [-0.158, -0.084] | **fail** (gap shrinks to about 0.12) |
| G2 CR minus B-lm, P-lm AUC 2 s (need >= +0.02, CI > 0) | 0.002 [-0.019, 0.023] | 0.031 [0.014, 0.049] | **now passes** |
| G2 CR minus B-lm-2s, P-lm AUC 2 s (extra) | -0.017 [-0.038, 0.005] | 0.018 [0.001, 0.035] | CI now excludes 0 |
| G2 CR minus B-lm, Brier 4 s | -0.003 [-0.006, -0.000] | -0.004 [-0.006, -0.002] | pass |
| **G2 overall** (non-inferior AND gain) | fail | **fail** (non-inferiority only) | |
| G3 ego added, cause 1 / cause 2 concordance change | -0.039 [-0.053, -0.028] / -0.007 [-0.015, +0.000] | -0.018 [-0.032, -0.004] / -0.003 [-0.010, +0.004] | **fail** (unchanged) |
| G4 AJ minus naive, 3 s (need >= 3 pp) | 0.80 pp [0.65, 0.99] | 0.81 pp [0.64, 1.00] | **fail** (unchanged) |

Decision table: G0 (model-rated, passed after repair) + G1 pass + G2 fail on non-inferiority only + G3 fail + G4 fail. That is still the **measurement-paper** branch. The stop rule is not triggered.

## The G2 change is mostly not a typing effect
- **B-lm F2 barely moved** (landmark AUC at 2 s: 0.739 -> 0.733). What moved is **CR (GRU, F2)**: 0.740 -> 0.764.
- The earlier CR F2 result was pulled down by one unstable seed (seed 0: 0.688 on landmarks, 0.479 on windows). In this run its three seeds are 0.765 / 0.767 / 0.761 on landmarks and 0.764 / 0.752 / 0.764 on windows (`results/pie_gru_per_seed.csv`). Training is non-deterministic in the sense that the same seed gives different weights when the target typing changes slightly, so I cannot separate "typing helped" from "that seed no longer failed".
- The CR-vs-B-lm edge is **F2-specific**: with F1 features CR 0.783 vs B-lm 0.775 at 2 s (no difference). CR keeps its advantage over B-lm only when ego features are present, which is the case where B-lm degrades (F1 -> F2: 0.775 -> 0.733 while CR 0.783 -> 0.764).
- S-cens F2 now has its own bad seed (landmarks 0.735 / 0.560 / 0.746; windows 0.592 / 0.221 / 0.563), so single-seed instability is a property of these small models, not of CR specifically.
- Non-inferiority on benchmark windows still fails: CR 0.760 vs B-std 0.878 (gap about 0.12; all three CR seeds are below 0.79). The benchmark-window protocol still favours the model trained on it.

## What this does and does not change
- **G1 and the diagnostic story stand**: exposure-type features reach 0.87 on benchmark windows and fall to about 0.48 on landmarks; the cross-vs-pass vs cross-vs-nothing contrast from `results_P4_diagnostic.md` was not re-run but depends on the same B-std models, whose numbers did not move.
- **G2 is closer but not passed**, and the part that flipped should be re-tested with more seeds before anyone leans on it (5 seeds per the full study, 3 here).
- **G3**: adding ego features still hurts cause-1 concordance (smaller drop this time, CI still excludes 0).
- **G4 unchanged**: JAAD crossing incidence is unaffected by how non-crossing tracks end.
- P-phase numbers in `results/g1_exposure.csv` / `pie_all_models.csv` remain the invalid train/test-mismatch version (see `results_P5_phase_control.md`); ignore them.
- Limits as before: 3 seeds, annotation features only, one typing repair derived from a model-rater G0.
