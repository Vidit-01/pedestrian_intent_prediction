# Final results: pedestrian crossing intent on JAAD

Written for: Siddhesh and collaborators (final record of what was trained and what it scored).
Date: 2026-10-17. Test = official JAAD test split (171 pedestrians in JAAD_beh, 612 in JAAD_all). Details of the earlier models are in `docs/RESULTS.md`.

Metric notes
* `AUC` = AUC of predicted probabilities. `bench AUC` = AUC of rounded (0/1) predictions, the benchmark convention the papers most likely report. Acc/F1/P/R at threshold 0.5.
* Majority baselines: JAAD_beh test is 62.6% positive (always "crosses": acc 0.626, F1 0.770). JAAD_all test is 17.5% positive (always "no crossing": acc 0.825).
* Small test set: AUC differences below about 0.04-0.05 are not distinguishable.

---

## 1. GTransPDM (faithful reimplementation, 2x T4 on Kaggle)

Paper: Xie, Lin, Zheng, Gong, Lopez, "GTransPDM", IEEE SPL 2025, arXiv 2409.20223. Code: `pedgraph/gtranspdm.py`. No public code exists; written from the paper text.
Model without the skeleton encoder has 132,692 parameters (paper Table II: 0.13 M); the full model has 245,690 (paper: 0.23 M).
Faithful settings: feed-forward width 64, 2-class softmax head, AdamW lr 5e-5, batch 64, 32 epochs, wd 1e-4, official split, last epoch, **no BatchNorm on the position/ego inputs** (the paper does not mention one; this was the one change in the final run, "paper-literal").
Run: Kaggle notebook `kaggle/E` (version 2). Results: `results/round2/gtranspdm_v3_literal/`.

### JAAD_all, mean over seeds (std in brackets); paper = Table IV, full model

| Protocol | Acc | bench AUC | F1 | Precision | Recall | AUC (prob.) |
|---|---|---|---|---|---|---|
| **Paper** | 0.8743 | 0.7816 | 0.6400 | 0.6411 | 0.6389 | not reported |
| Ours, paper protocol (official split, 5 seeds) | 0.858 (0.005) | 0.782 (0.013) | 0.621 (0.013) | 0.582 (0.018) | 0.666 (0.036) | 0.892 (0.005) |
| Ours, 5-fold CV ensemble (3 seeds) | 0.874 (0.003) | 0.791 (0.008) | 0.648 (0.011) | 0.635 (0.006) | 0.662 (0.017) | 0.909 (0.004) |

Our numbers reproduce the paper: bench AUC 0.782 vs 0.7816 under the paper protocol, and accuracy/F1/precision/recall within about 1 point under CV. Accuracy is only about 3-5 points above the majority baseline (0.825); the probability AUC (0.89-0.91) is the better skill measure.

### JAAD_beh (the paper does not report this dataset)

| Protocol | Acc | bench AUC | F1 | Precision | Recall | AUC (prob.) |
|---|---|---|---|---|---|---|
| Paper protocol (5 seeds) | 0.676 (0.007) | 0.598 (0.014) | 0.778 (0.003) | 0.681 (0.009) | 0.909 (0.018) | 0.703 (0.013) |
| 5-fold CV ensemble (3 seeds) | 0.672 (0.007) | 0.585 (0.009) | 0.780 (0.004) | 0.672 (0.005) | 0.929 (0.004) | 0.722 (0.004) |

Accuracy is 5 points over the majority baseline, but recall is 0.91-0.93, so the model leans toward "crosses".

### Sensitivity to the choices the paper leaves open (earlier run, v1: 3 seeds, official split)

| Variant | JAAD_all bench AUC / F1 | JAAD_beh bench AUC / F1 |
|---|---|---|
| Corrected default (BatchNorm on inputs) | 0.763 / 0.602 | 0.569 / 0.772 |
| **No BatchNorm on position/ego inputs (kept)** | **0.781 / 0.626** | 0.589 / 0.782 |
| FF width 256 | 0.768 / 0.606 | 0.582 / 0.782 |
| Perpendicular reference point | 0.763 / 0.602 | 0.569 / 0.772 |
| One-hot ego state | 0.769 / 0.608 | 0.567 / 0.778 |
| Learned positional encoding | 0.771 / 0.613 | 0.591 / 0.784 |
| Head dropout 0.1 | 0.764 / 0.603 | 0.569 / 0.775 |

Removing the input BatchNorm was the only change that moved JAAD_all toward the paper; the others are within noise. Caveat: the reference-point rule, Conv2D kernel, skeleton edges, positional encoding type, ViTPose (instead of AlphaPose) and the scalar ego state are our guesses, not the paper's.

---

## 2. VIT-Ped (faithful reimplementation, 2x T4 on Kaggle)

Paper: arXiv 2601.01989. Code: `vitped/`. Mean over 3 seeds, official split; the 24 trained weights (`model.pt`, git-ignored) are in `results/round2/vitped_v2/out/runs/`, and reloading them reproduces the recorded predictions exactly (max difference 0.0).
Paper sizes are not specified; the Ours 4 "small" and "large" recipes are our choices.

| Dataset | Variant | Acc | bench AUC | AUC | F1 |
|---|---|---|---|---|---|
| JAAD_all | Ours 2 (0.3 MB) | 0.847 | 0.744 | 0.849 | 0.573 |
| JAAD_all | Ours 4 small | 0.851 | 0.741 | 0.839 | 0.573 |
| JAAD_all | Ours 4 large | 0.830 | 0.735 | 0.819 | 0.544 |
| JAAD_all | Ours 6 | 0.825 | 0.500 | 0.549 | 0.000 |
| JAAD_beh | Ours 2 | 0.507 | 0.472 | 0.472 | 0.594 |
| JAAD_beh | Ours 4 small | 0.560 | 0.494 | 0.480 | 0.682 |
| JAAD_beh | Ours 4 large | 0.629 | 0.524 | 0.546 | 0.760 |
| JAAD_beh | Ours 6 | 0.626 | 0.500 | 0.536 | 0.770 |

* JAAD_all: Ours 2 and Ours 4 learn something real, but accuracy is only about 2 points over the majority baseline.
* JAAD_beh: nothing is clearly above chance; Ours 4 large predicts "crosses" almost always (recall 0.94).
* Ours 6 collapses to a constant prediction on both datasets. Cause not established (hypothesis: input scale about 0.01 against a positional encoding of amplitude 1 at d_model = 4; untested).

---

## 3. Earlier models, JAAD_beh (round 2: 5-fold video-grouped CV, fixed budget, no test selection)

Details and caveats in `docs/RESULTS.md`.

| Model | Test AUC (ensemble) |
|---|---|
| A. Dense ViT (not a faithful reimplementation) | 0.674 [0.600, 0.751] |
| B. Routed ViT: B-soft / B-sparse / FiLM | 0.694 / 0.634 / 0.644 |
| C. Pedestrian Graph+ (from the authors' code, not the paper): released recipe / regularised default / tuned | 0.693 / 0.720 / 0.671 (tuned OOF 0.779) |
| D. GTransPDM, earlier run (v1 settings) | 0.713 (paper protocol), 0.721 (CV) |

* Routing does not help: B-soft is level with A (dAUC +0.003, CI [-0.022, +0.028]); routers are collapsed.
* Tuning Pedestrian Graph+ raised cross-validated AUC (0.607 to 0.779) but not test AUC (0.693 to 0.671); the reason is unexplained.
* Pedestrian Graph+ on JAAD_all is paused (about 40 GPU hours remain).

---

## 4. Overall comparison (same test split, probability AUC)

| Model | JAAD_beh | JAAD_all |
|---|---|---|
| GTransPDM (faithful, CV ensemble) | **0.722** | **0.909** |
| GTransPDM (faithful, paper protocol) | 0.703 | 0.892 |
| Pedestrian Graph+ (regularised default) | 0.720 | not run |
| Routed ViT B-soft | 0.694 | not run |
| Dense ViT | 0.674 | not run |
| VIT-Ped faithful, best variant | 0.546 (Ours 4 large) | 0.849 (Ours 2) |

The pose-based GTransPDM is best on both datasets. The faithful VIT-Ped reimplementation is near chance on JAAD_beh; it is not a successful reproduction of the paper's claims.

## 5. Caveats

* Pedestrian Graph+ is not faithful to the paper (paywalled); the routed ViT and dense ViT use our own backbone, not VIT-Ped.
* VIT-Ped sizes, Ours 6 behaviour and GTransPDM's guessed details are unverified against the authors' code.
* Single official split for the faithful models (3 to 5 seeds); test CIs are wide (about ±0.07 AUC on JAAD_beh).
* The Kaggle GTransPDM run ran only the paper-literal variant (no input BatchNorm); the BatchNorm and other variants come from the earlier run.
