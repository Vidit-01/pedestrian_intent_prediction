# Target-grounding feasibility (frozen Qwen2.5-VL-3B, PIE): Stage 1 result

## Outcome and recommendation
- **Stage 1 (does predicted walking add information?): gate FAILED. NO-GO for the cue-conditioned direction on the current evidence.**
  Δ_walking on phase-matched PIE = **−0.013 AUC, 95% clip-bootstrap CI [−0.023, −0.003]** (gate: ≥ +0.03 with CI lower bound > 0). The CI excludes the +0.03 gate, so the point estimate is not merely uncertain: a predicted-walking scalar does not help here, and may slightly hurt. It does not settle the broader target-grounding hypothesis.
- **Stage 2 (target selection and learned pooling): not run.** It was gated on Stage 1. Independently, it would have been **BLOCKED**: every cache stores group-pooled states (ENC [8 groups × 2048], VIS [8 layers × 8 groups × 2048], Q); there are no per-token spatial states or token-to-pixel maps. Dependency: a Kaggle GPU re-extraction of per-token visual states for the person and scene views (no account was authorised for this study; none was used). The same-scene pair check was already shown infeasible from annotations (`target_switch`: 12 encounters from 4 videos).
- Recommendation: do not build a walking-conditioned readout or pursue Stage 2 on this evidence. If target grounding is pursued, it needs spatial-token extraction and a separately approved protocol.
- All results are on already-inspected PIE test sets: feasibility evidence only.

## 1. Protocol and checks
Protocol, thresholds and config were committed before any check (`e0b9cd5`: `prereg_target_grounding.md`, `frozen_target_grounding.json`). Validation (`results/validation.json`, commit after `e0b9cd5`), criteria fixed beforehand:
| Check | Result |
|---|---|
| V1 provenance: windows and samples sha256 equal `manifest_PM.json`; revision 66285546… (also the probe revision) | PASS |
| V1 IDs/labels: 694 = 694 = 694 tracks, 19 clips, labels identical across standard, PM and cue tables | PASS |
| V1w walking-label alignment: PM cue-table (f0, f1) equals the PM window for all 694; unchanged windows identical to standard; "changed" flag matches exactly. 76 of 494 re-sampled windows have a different walking label from the standard window, so PM-window labels (257 walkers) are used for PM scoring, not the standard ones (217) | PASS |
| Coverage: person, scene views and walking-pass Q present and finite for all 494 changed windows and the 10 anchors | PASS |
| V2 anchors (max rel L2 ≤ 1e-2, cos ≥ 0.9999) on the mean-pooled vectors actually consumed | PASS for all 20 streams (max rel L2 0.0008–0.0025; 7/10 anchors bit-identical) |
| V3 not a copy (changed-window median rel L2 > 10× anchor max) | PASS |

Eligibility is source-specific and was declared before use: ENC, VIS@4–27 (person and scene) and Q@4–27 qualify; VIS@32/36 were excluded a priori (they failed in the temporal-order study). Group-mean pooling averages out the anchor drift that failed V2 for deep layers on per-group vectors. The whole-cache claim is not made. The SCR hold (SC-06) and `scr/` are untouched; no prompt scores are used.

## 2. Features and readouts
- **Visual baseline:** [PCA64(person view, mean over 8 groups) ‖ PCA64(scene view, mean over 8 groups)], 128 d, one source for both views. Source selected on train/val using the **baseline arm only**: VIS@18 (val 0.8036; ENC 0.7714, VIS@4 0.7870, @9 0.7861, @14 0.7863, @23 0.7882, @27 0.7833).
- **Walking-augmented:** same plus one scalar s. Head Linear(d,64)–ReLU–Dropout–Linear(64,1): **8,321 parameters (baseline)**, **8,385 (augmented, and oracle)** (TG-01 corrects the prereg arithmetic). AdamW lr 1e-3, batch 64, ≤100 epochs, patience 15 on val AUC; grid wd {1e-3, 1e-2, 1e-1} × dropout {0.2, 0.5} per arm (same budget, 6 configs × 5 seeds); seeds 0–4. Configs: baseline #5, augmented #0, oracle #0.
- **Walking score:** StandardScaler → PCA(≤256) → L2 logistic regression on the person-view walking-pass Q states; source and C selected by inner clip-grouped CV among the 13 eligible candidates. Train scores are **out-of-fold**: outer GroupKFold(5) by clip (4–5 clips per held-out fold), whole pipeline refitted without the held-out clips. Val and test use the full-train predictor, frozen (pickle sha256 fde60911…) and committed before test features were read. Final predictor: Q@27, C = 1e-3 (folds chose Q@27 four times, Q@23 once). Platt calibration on OOF train decisions; s = standardised logit. Walking labels never enter a primary crossing head.
- **Walking-score quality:** OOF train AUC 0.830, val 0.860; held-out-fold AUCs 0.856, 0.798, 0.846, 0.803, 0.857. On test: **PM windows AUC 0.835** (changed 0.807, unchanged 0.868), standard windows 0.864. s alone predicts crossing with AUC 0.611 (PM) and 0.615 (standard). So the cue predictor is reasonable; the lack of gain is not explained by a weak cue score.

## 3. Results (AUC; `results/seed_aucs.csv`, per-track scores in `results/scores.npz`)
| Arm | Seed 0 | 1 | 2 | 3 | 4 | Mean |
|---|---|---|---|---|---|---|
| **PM test** baseline | .664 | .649 | .655 | .644 | .649 | **.652** |
| **PM test** augmented | .629 | .651 | .643 | .633 | .641 | **.639** |
| PM test oracle (diagnostic) | .698 | .689 | .679 | .672 | .673 | .682 |
| Standard test baseline | .833 | .807 | .818 | .824 | .827 | .822 |
| Standard test augmented | .828 | .822 | .826 | .823 | .826 | .825 |
| Standard test oracle (diagnostic) | .865 | .858 | .860 | .855 | .854 | .858 |

Paired contrasts (mean of seed differences; 2000 clip-cluster bootstrap replicates, same clips across arms and seeds):
| Contrast | PM (primary) | Standard (secondary) |
|---|---|---|
| **Δ_walking = augmented − baseline** | **−0.013 [−0.023, −0.003]**; seeds −.035, +.002, −.012, −.011, −.008 | +0.003 [−0.003, +0.010] |
| oracle − baseline (diagnostic; true window walking label as input) | +0.030 [+0.004, +0.061] | +0.037 [+0.019, +0.058] |

- Annotated walkers (PM-window label = 1; 257 tracks, 19 clips; 115 crossing / 142 not): augmented − baseline = −0.010 [−0.028, +0.009]; arm AUCs ≈ 0.49–0.52 (baseline) and 0.48–0.51 (augmented), i.e. chance among walkers for both. Descriptive only.
- Reading: with the true walking label as input the gain is about +0.03, so even a perfect walking cue is worth roughly the gate on PM windows; the predicted score recovers none of it. The predicted cue is a function of the same person-view features as the baseline target input (walking-pass Q states are LM states over the same person video), so it carries little that the baseline does not already encode. The standard-test level (0.82) vs PM (0.65) is the known phase-shortcut gap for visual readouts, not a grounding effect.

## 4. Limits
- The walking predictor is fixed in the bootstrap; its fitting uncertainty, and fold-assignment variability of the OOF scores, are not propagated. Seeds vary only the crossing head.
- 19 test clips; the PM test and standard test were already inspected by earlier studies, so these are feasibility results, not confirmatory.
- The baseline source (VIS@18) was selected on val with a small margin over alternatives.
- One head family; frozen Qwen only; no token insertion. Not comparable to the VLM prompt-score or JAAD results.

## 5. Reproduce and resources
From `pilot/`: `python target_grounding/src/build_pooled.py; validate_inputs.py; walking_predictor.py; build_xv.py --stage trainval; select_crossing.py; build_xv.py --stage test; run_final.py; analysis.py`. CPU only (about 35 min wall time, dominated by the nested-CV walking predictor); no GPU, no Kaggle use. `cache/` is not committed. Deviations: `deviations_target.md` (TG-01 parameter count, TG-02 four workers). Unfinished: Stage 2 (not reached; blocked on spatial tokens).
