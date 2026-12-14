# Results: Phase 2 (models, local GPU)

Run date: 2026-11-20. Hardware: NVIDIA GeForce RTX 3050 6GB Laptop GPU (torch 2.9.0+cu126). Code: `code/p2_train.py`. Log: `work/p2_log.txt`. Predictions: `work/preds/` (108 runs).

## What was trained
- PIE: heads B-std (WACV windows), B-lm, S-cens, CR, plus an extra B-lm-2s (binary "cross within 2 s", added so the binary baseline has the same horizon as the 2 s metric) x encoders {E-LR, E-GRU(128)} x feature sets {F0, F1, F2} x 3 seeds = 90 runs.
- JAAD (F1 only): CR, Naive-cens, B-lm x {E-LR, E-GRU} x 3 seeds = 18 runs.
- AdamW (lr 2e-3, weight decay 1e-3), batch 512, up to 80 epochs, patience 8 on validation NLL (hazard heads) or validation AUC (binary). No class or hazard weighting. Total wall time about 6 minutes on the GPU.
- Training splits: PIE set01/02/06 train, set04/05 val, set03 test (test never used for early stopping). JAAD: WACV default split.

## Convergence warning
Hazard heads with E-LR (CR and S-cens, PIE and JAAD) **hit the 80-epoch cap in all 24 runs** (`epochs=80` in the log; validation NLL still improving). Their best validation NLL is clearly worse than the GRU's (CR, PIE: about 2.17 for LR vs about 1.3 for GRU; lower is better), which points to under-training rather than a real encoder gap. I did not tune the optimiser for the LR encoder. **Treat all E-LR hazard results as under-trained**. Gates are therefore evaluated on E-GRU, which converged (stopped by patience in 44 of 45 PIE GRU runs; one S-cens GRU run hit the cap).

## Test-set point estimates (mean of 3 seeds; PIE set03)
`auc_std`: AUC on WACV windows (CR/S-cens scored by F1 at 4 s). `auc_phase`: AUC on phase-matched windows (unverified reimplementation). `auc_lm2s`/`auc_lm4s`: IPCW cause-1 cumulative/dynamic AUC on all test landmarks at 2 s / 4 s (controls = event-free or cause-2 within t; binary models use their single output). `brier_4s`: IPCW Brier of the 4 s cross probability. `ibs_3s`: integrated Brier over 0-3 s (hazard heads only).

| head | enc | fs | auc_std | auc_phase | auc_lm2s | auc_lm4s | brier_4s | ibs_3s |
|---|---|---|---|---|---|---|---|---|
| B-std | LR | F0 | 0.869 | 0.380 | 0.489 | 0.511 | 0.416 |  |
| B-std | LR | F1 | 0.903 | 0.502 | 0.589 | 0.605 | 0.345 |  |
| B-std | LR | F2 | 0.866 | 0.434 | 0.523 | 0.547 | 0.374 |  |
| B-std | GRU | F0 | 0.871 | 0.367 | 0.478 | 0.503 | 0.464 |  |
| B-std | GRU | F1 | 0.926 | 0.418 | 0.560 | 0.562 | 0.480 |  |
| B-std | GRU | F2 | 0.878 | 0.475 | 0.594 | 0.590 | 0.470 |  |
| B-lm (cross within 4 s) | LR | F0 | 0.699 | 0.693 | 0.691 | 0.691 | 0.106 |  |
| B-lm (cross within 4 s) | LR | F1 | 0.729 | 0.740 | 0.722 | 0.716 | 0.233 |  |
| B-lm (cross within 4 s) | LR | F2 | 0.683 | 0.709 | 0.707 | 0.699 | 0.223 |  |
| B-lm (cross within 4 s) | GRU | F0 | 0.681 | 0.688 | 0.701 | 0.694 | 0.081 |  |
| B-lm (cross within 4 s) | GRU | F1 | 0.785 | 0.772 | 0.780 | 0.770 | 0.079 |  |
| B-lm (cross within 4 s) | GRU | F2 | 0.708 | 0.721 | 0.739 | 0.724 | 0.080 |  |
| B-lm-2s (cross within 2 s; extra) | LR | F0 | 0.636 | 0.716 | 0.690 | 0.686 | 0.128 |  |
| B-lm-2s (cross within 2 s; extra) | LR | F1 | 0.657 | 0.756 | 0.724 | 0.711 | 0.235 |  |
| B-lm-2s (cross within 2 s; extra) | LR | F2 | 0.610 | 0.726 | 0.702 | 0.687 | 0.217 |  |
| B-lm-2s (cross within 2 s; extra) | GRU | F0 | 0.673 | 0.701 | 0.707 | 0.701 | 0.080 |  |
| B-lm-2s (cross within 2 s; extra) | GRU | F1 | 0.736 | 0.795 | 0.791 | 0.770 | 0.075 |  |
| B-lm-2s (cross within 2 s; extra) | GRU | F2 | 0.712 | 0.752 | 0.757 | 0.735 | 0.076 |  |
| S-cens | LR | F0 | 0.134 | 0.727 | 0.591 | 0.557 | 0.628 | 0.300 |
| S-cens | LR | F1 | 0.160 | 0.664 | 0.509 | 0.518 | 0.604 | 0.277 |
| S-cens | LR | F2 | 0.140 | 0.661 | 0.494 | 0.506 | 0.610 | 0.286 |
| S-cens | GRU | F0 | 0.590 | 0.743 | 0.683 | 0.679 | 0.080 | 0.036 |
| S-cens | GRU | F1 | 0.590 | 0.807 | 0.744 | 0.724 | 0.078 | 0.035 |
| S-cens | GRU | F2 | 0.618 | 0.784 | 0.740 | 0.725 | 0.080 | 0.038 |
| CR | LR | F0 | 0.752 | 0.670 | 0.677 | 0.675 | 0.127 | 0.058 |
| CR | LR | F1 | 0.675 | 0.642 | 0.620 | 0.639 | 0.127 | 0.057 |
| CR | LR | F2 | 0.696 | 0.636 | 0.614 | 0.642 | 0.128 | 0.058 |
| CR | GRU | F0 | 0.747 | 0.739 | 0.730 | 0.728 | 0.076 | 0.035 |
| CR | GRU | F1 | 0.742 | 0.797 | 0.780 | 0.769 | 0.074 | 0.033 |
| CR | GRU | F2 | 0.676 | 0.762 | 0.740 | 0.729 | 0.076 | 0.035 |

Details and bootstrap CIs for gate quantities are in `results_P3.md`.

## Observations (descriptive, no gate decisions here)
- B-std on its own windows reaches AUC 0.87-0.93 for every feature set, including **F0 (exposure proxies only): 0.87 (GRU) and 0.87 (LR)**.
- The same B-std models fall to 0.37-0.50 AUC on phase-matched windows and 0.48-0.59 on landmarks at 2 s (table above).
- Landmark-trained models score 0.64-0.81 on landmarks, i.e. a harder but different task.
