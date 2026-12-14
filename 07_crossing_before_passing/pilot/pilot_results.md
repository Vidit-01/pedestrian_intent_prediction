# Pilot results: Crossing Before Passing (all phases in one file)

Run 2026-11-20 on the local RTX 3050 6GB. This file consolidates every phase report. Per-phase originals are still in this folder (`results_P0.md` ... `results_P10_architecture.md`); this file is the one to read. (The latest request called it `pilot_results_all.md`; the file is `pilot_results.md`.)

## 1. Where things stand (read this first)

### Latest round (plan: S1-S4 with 5 seeds, external models, architecture gate)
Frozen before modelling: `phase2_config.json`, SHA-256 `182a63aa4651a57fb0992603dfd7828e3899b9d7927244c1ec958094bf218466`.

| Item | Status |
|---|---|
| **Human G0** | **Pending.** Blind kit built: `p0b_human_blind.csv` (80 shuffled tracks: 30 fresh PIE + 30 new slow-ego PIE border exits + 20 JAAD "irrelevant"; columns track_id, montage_path, true_end_reason only; images in `p0b_human_blind/`). Scoring script `code/p0b_human_scoring.py` (agreement and kappa vs the `rep` rule and vs the model-rater labels, by stratum). I did not label any of it; the key file `p0b_human_key.csv` must stay unopened by the rater. The model-rater G0 below remains the only G0 result. |
| **GATE A** (5-seed S1-S4 trade-off) | **FAILED under the frozen rule.** B-std half confirmed: S1 minus S3 = 0.448 [0.414, 0.480] at F2. B-lm half not confirmed: S3 minus S1 = 0.015 [-0.010, 0.040]. The reverse profile is present for CR (0.112 [0.085, 0.141]) and B-lm-2s (0.052 [0.025, 0.079]) but those were not the pre-registered test. Section 10. |
| **External published models** | **Blocked, no scores, nothing substituted.** No set03 imagery or keypoints locally (set03 videos about 27 GB at 2.9 MB/s vs 23 GB free disk); the Pedestrian Graph+ Drive sample has only set01/set02 and 3D keypoints from an unreleased pipeline; PIEPredict is Keras 2.2.1 needing VGG16 context features; Yao needs the same VGG16 features. All five checkpoints do load with `weights_only=True`. Needs your decision on the download and porting. Section 11. |
| **GATE C** (architecture) | **Not run**, because Gate A failed (no M0-M6 trained). Section 12. |
| **Decision (pre-registered branch)** | **(iv) stop**, because Gate A fails. Caveats on that line: the window-protocol collapse of B-std is confirmed at 5 seeds and is large; what failed is that the *binary* landmark model does not show the mirror image. Whether published window-trained models collapse on S3 (branch (iii) vs (ii)) is **unanswered** because of the external-model blocker. |

### Earlier status (unchanged by the latest round)
| Item | Status |
|---|---|
| **G0** event typing | Done by a **model rater (Claude), not a human**. The frozen rule **failed** (65% agreement, kappa 0.31); one repair (border exit = pass for every non-crossing track, no PIE speed condition, "irrelevant" typed by the end rule) **passed narrowly** on a fresh PIE sample (90%, kappa 0.80, n = 30). Section 8. |
| **G1** exposure explains binary scores | **Pass.** F0-only AUC 0.871 on benchmark windows; B-std drops by 0.28 (CI 0.25-0.32) when scored on landmarks. Narrower than the headline: see sections 5, 6 and 10. |
| **G2** formulation viable | **Fail** on non-inferiority (CR 0.76 vs B-std 0.88 on windows). Under the repaired typing CR passes its AUC (+0.031) and Brier criteria, but that flip is mostly seed stability. Section 9. |
| **G3** ego speed in lambda_pass | **Fail.** Adding ego features lowered cause-1 concordance (-0.018, CI excludes 0). |
| **G4** censoring in JAAD | **Fail.** +0.81 pp (needs 3 pp). |
| Phase-matched control | First number (0.475) was **invalid**; reconciled with the reference to four decimals; a properly retrained control gives 0.83-0.88. Section 7. |

### Which numbers to trust
- **Sections 2-5 (P0-P3) used the OLD typing rule** (the one that failed G0). Section 9 re-runs P1-P3 under the repaired rule. Section 10 (5 seeds, repaired typing) supersedes the 3-seed S1-S4 numbers in section 6.
- **Any "P-phase" number in sections 4 and 5 (0.475, drop 0.40) is withdrawn.** See section 7.
- Statements in sections 2-4 such as "G0 not run" describe the state when that phase was written; section 8 supersedes them.

### Headline findings so far (observed vs hypothesis)
Observed:
1. On PIE benchmark windows, window-trained B-std reaches 0.87-0.93 and scores 0.89-0.97 on cross-vs-pass landmark subsets (S1/S2), but 0.39-0.50 on cross-vs-nothing (S3), at 5 seeds. Frames-to-end matching does **not** remove the window signal (retrained matched control 0.83-0.88).
2. On S3, B-std's high scores track **slow ego speed** (Spearman -0.68 among controls): 98% of controls in the slow-ego/small-box cell outscore the median positive, as do 80% with slow ego and a larger box (19-23% for fast-ego cells).
3. By feature group, box height and box x/y + velocity carry most of the window AUC; ego speed alone is the weakest window signal.
4. The landmark-trained binary model (B-lm) is flat across S1-S3; CR and B-lm-2s degrade on S1 relative to S3.
5. The pre-registered typing rule was partly wrong (irrelevant = pass; PIE ego > 5 km/h); fixed and re-checked by a model rater.

Hypotheses (not tested): the window protocol teaches "slow ego => about to cross"; box height acts as a time-until-passed proxy; published window-trained models share the pattern.

### Evidence-level caveats
Annotation features only; GRU models; one model rater for G0 (human G0 pending); the typing repair was derived after seeing the first G0 sample; PIE test set is a single official split; external models not scored.

---

## 2. Phase 0: audit reproduction, config freeze, P0b kit (OLD typing)

*(source: `results_P0.md`)*


Run date: 2026-11-20. Hardware: local (CPU only in this phase). Code: `code/parse_ann.py`, `code/common.py`, `code/p0_audit.py`.

### What was done
- Parsed raw PIE annotations (downloaded from the public `aras62/PIE` GitHub repo; only the XML was used, none of its code was executed) and local JAAD annotations with my own XML parsers (`code/parse_ann.py`). Result: 1,842 PIE tracks, 2,703 JAAD tracks (686 behaviour + 2,017 extra), matching `idea.md` section 3.
- Re-ran the end-reason audit and typed every track under the main rule and the sensitivity variants (2b no speed condition, 2c corridor exit, margins 2/3/5%).
- Froze `pilot_config.json` (SHA-256 in `pilot_config.sha256`: `eb77b182...`) **before any model was trained**.
- Built the P0b labelling kit: `p0b_sample.csv` (60 PIE + 60 JAAD tracks stratified by heuristic end reason) and `p0b_jaad_strips/` (60 three-frame strips at end-60/-20/-0 with the box drawn).

### Reproduction check
The PIE audit table reproduces `idea.md` section 3 exactly where the rules are unambiguous: border exits 474 / 841 / 449, 98.4% of non-crossers at the border, 94.5% with ego > 5 km/h, median ego speed at track end 22.9 vs 2.0 km/h. Minor differences: occluded/interior counts for crossers (24/17 here vs 31/10 in the idea) and JAAD occlusion (69 full-occlusion here vs 14.1% "occluded" in the idea, which appears to use any occlusion tag, not full occlusion over the last 3 frames). I followed the rule written in `experimental_setup.md` 2.1 (full occlusion over the last 3 frames). This is logged in `deviations.md`.

#### PIE end-reason audit (reproduced from raw annotations)
| group | n | border | border_pct | occluded | clip_end | interior | ego_end_median | ego_end_q25 | ego_end_q75 | ego_gt5_pct |
|---|---|---|---|---|---|---|---|---|---|---|
| crossers | 519 | 474 | 91.3 | 24 | 4 | 17 | 2.03 | 0.177 | 8.55 | 35.5 |
| non-crossers | 855 | 841 | 98.4 | 5 | 0 | 9 | 22.9 | 13.7 | 30.6 | 94.5 |
| irrelevant | 468 | 449 | 95.9 | 14 | 1 | 4 | 13.7 | 7.33 | 22 | 83.1 |

Crossers: ego speed at crossing onset median 1.35 km/h (IQR 0.19-8.16).

#### PIE typed outcomes, main rule (K: 1 cross, 2 pass, 0 censored)
| crossing | K_main | n |
|---|---|---|
| -1 | 2 | 468 |
| 0 | 0 | 60 |
| 0 | 2 | 795 |
| 1 | 1 | 519 |

#### JAAD end-reason audit and typed outcomes
| group | n | border | clip_end | occluded | interior | clip_end_pct | K_pass | K_cens | K_cross |
|---|---|---|---|---|---|---|---|---|---|
| JAAD_beh crossers | 495 | 299 | 187 | 6 | 3 | 37.8 | 0 | 0 | 495 |
| JAAD_beh non-crossers | 91 | 82 | 9 | 0 | 0 | 9.89 | 82 | 9 | 0 |
| JAAD_beh irrelevant | 100 | 69 | 27 | 4 | 0 | 27 | 100 | 0 | 0 |
| JAAD_all extras | 2017 | 921 | 766 | 69 | 261 | 38 | 921 | 1096 | 0 |

#### Sensitivity of event typing (agreement of pass-vs-censored label on non-crossing tracks)
| dataset | comparison | agreement_pass_vs_cens_pct | n |
|---|---|---|---|
| PIE | K_main vs K_2b | 96.5 | 1323 |
| PIE | K_main vs K_2c | 96.9 | 1323 |
| PIE | K_main vs K_m0.02 | 99.6 | 1323 |
| PIE | K_main vs K_m0.05 | 99.8 | 1323 |
| JAAD | K_main vs K_2b | 100 | 2208 |
| JAAD | K_main vs K_2c | 84.6 | 2208 |
| JAAD | K_main vs K_m0.02 | 97.6 | 2208 |
| JAAD | K_main vs K_m0.05 | 96.6 | 2208 |

JAAD beh crossers: crossing_point minus first per-frame crossing frame: 0 -> 215, -1 -> 182, other -> 98 (n=495).
JAAD beh non-crossers/irrelevant that still carry per-frame cross==1 labels: 29 of 191 (kept as non-crossers in the main typing).

### Findings
- **PIE**: non-crossers are typed pass (795) or censored (60); all 468 irrelevant are typed pass by rule. Genuine censoring is rare (60 of 1,323 non-crossing tracks, 4.5%), so PIE is a competing-risks dataset, as the idea says.
- **JAAD_all extras**: 921 pass (border exit, 45.7%) and 1,096 censored (54.3%): clip end 766 (38.0%), interior disappearance 261, full occlusion 69. Censoring dominates, as the idea says.
- **Typing is stable on PIE**: 96.5-99.8% agreement on pass-vs-censored across variants and margins. On JAAD the corridor variant 2c disagrees with the main rule on 15.4% of non-crossing tracks, so JAAD results must be reported under both.
- JAAD label quirk: `crossing_point` equals the first per-frame crossing frame in 215/495 crossers and is one frame earlier in 182; 98 differ by more. 29 of 191 JAAD behaviour non-crossers/irrelevant tracks carry per-frame `cross == 1` labels (kept as non-crossers, matching the benchmark).

### Gate G0 status: NOT RUN
G0 needs the author's own manual labels (agreement >= 90% and kappa >= 0.8, intra-rater kappa from 30 repeats). I cannot supply that: it is a human-rater requirement, and the PIE videos (about 30 videos for this sample) are not on this machine. What I provide instead is the kit above. Fill the `true_end_reason` column in `p0b_sample.csv` (JAAD strips are ready to use; PIE needs the 30 listed videos).

**Consequence for the rest of the pilot:** phases 1-3 were run with the typing treated as provisional. Every downstream claim is conditional on G0, and the final decision table in `results_P3.md` says so.

### Evidence-level reminder
The audit shows that on these annotations negative PIE labels coincide with border exits while the ego is moving. It does not show that these are "car passed" events (that is G0).

---

## 3. Phase 1: landmark and window builds (OLD typing)

*(source: `results_P1.md`)*


Run date: 2026-11-20. CPU only. Code: `code/p1_build.py`. Outputs: `pp_pie.parquet`, `pp_jaad.parquet`, `windows_pie.parquet` (+ feature arrays in `work/`).

### What was built
- **Landmark (person-period) datasets** per `experimental_setup.md` 2.2: 6-frame bins, a 16-frame history ending at each landmark, landmarks every 15 frames from the first bin with 16 observed frames until the event/last observable bin, horizon H = 20 bins (4 s), events beyond H administratively censored. Landmarks with zero fully observed event-free bins and no event are dropped.
- **WACV windows** (PIE): 16-frame observation, event 30-60 frames after the window end, overlap 0.6 (stride 6), label = `crossing > 0`, built up to the annotated `crossing_point`.
- **Phase pool** (PIE negatives only): every 16-frame window ending at least 30 frames before the negative's `crossing_point`, with `r` = frames from the window end to the end of the full track. Used for the phase-matched control (P-phase).
- Features per frame: F1 = box centre, size, centre velocity, relative height growth (7); F2 adds ego speed and acceleration (9); F0 = ego speed, ego acceleration, box height, height growth (4). JAAD has F1 only.

### Output
```

== pie: landmarks 37455, pedestrians 1833
           n  peds  cross  passed  cens_all
split                                      
test   14873   717   1328    3477     10068
train   9224   442    879    2168      6177
val    13358   674    990    3725      8643
censoring before horizon (track-end censoring, T<H): 433
landmarks per pedestrian: median 13.0 mean 20.4

== jaad: landmarks 17228, pedestrians 2182
          n  peds  cross  passed  cens_all
split                                     
test   6971   872    454    1959      4558
train  8799  1142    596    2263      5940
val    1458   168     76     334      1048
censoring before horizon (track-end censoring, T<H): 6115
landmarks per pedestrian: median 6.0 mean 7.9

== WACV windows / pool
kind  split  y
pool  test   0    19108
      train  0    13612
      val    0    23392
std   test   0     2875
             1     1122
      train  0     1766
             1      757
      val    0     2956
             1      814
WACV std: pedestrians per split/label
split  y
test   0    497
       1    197
train  0    300
       1    133
val    0    502
       1    147
r (frames from window end to full track end), std windows: crossers median 284 [82,6606], non-crossers median 44 [30,63]
PIE crossers with fewer than 46 frames up to onset (silently dropped by WACV windows): 42 of 519
```

### Findings
- **The class-dependent anchor effect is present in my reimplementation.** For WACV windows, the frames from the window end to the end of the track are 82-6,606 (median 284) for crossers and 30-63 (median 44) for non-crossers. This lines up with the ranges quoted in `idea.md` (88-6,606 vs 32-62), so the nuisance variable the idea relies on exists in the windows I built.
- 42 of 519 crossers have fewer than 46 pre-onset frames and cannot form a WACV window (idea.md says 45; the small difference comes from using the annotated `crossing_point` index directly).
- PIE yields 37,455 landmarks from 1,833 pedestrians (higher than the 15-25k estimate in `experimental_setup.md`, because many tracks are long; the estimate should be revised). JAAD yields 17,228 from 2,182 pedestrians.
- **JAAD is censoring-heavy at landmark level**: 6,115 of 17,228 JAAD landmarks (35%) are censored by the track ending before the 4 s horizon; PIE has 433 of 37,455 (1.2%).
- PIE splits are unbalanced as a result of the official set split (train 9,224 landmarks, val 13,358, test 14,873). Early stopping uses the validation split; this is an official-split artefact, not a choice.

### Caveats
- 63 PIE and 19 JAAD tracks have gaps in their frame lists; windows are index-based, so a 16-frame history in those tracks can span more than 16 real frames. Small effect, not corrected.
- The phase-matched control is my own reimplementation (the temporal-validity repository is not available here), so the required check "reproduces the repo's numbers within 0.01 AUC" **could not be done**. P-phase results are therefore labelled as unverified.
- G0 is still unrun; typing is provisional.

---

## 4. Phase 2: models on the local GPU (OLD typing)

*(source: `results_P2.md`)*


Run date: 2026-11-20. Hardware: NVIDIA GeForce RTX 3050 6GB Laptop GPU (torch 2.9.0+cu126). Code: `code/p2_train.py`. Log: `work/p2_log.txt`. Predictions: `work/preds/` (108 runs).

### What was trained
- PIE: heads B-std (WACV windows), B-lm, S-cens, CR, plus an extra B-lm-2s (binary "cross within 2 s", added so the binary baseline has the same horizon as the 2 s metric) x encoders {E-LR, E-GRU(128)} x feature sets {F0, F1, F2} x 3 seeds = 90 runs.
- JAAD (F1 only): CR, Naive-cens, B-lm x {E-LR, E-GRU} x 3 seeds = 18 runs.
- AdamW (lr 2e-3, weight decay 1e-3), batch 512, up to 80 epochs, patience 8 on validation NLL (hazard heads) or validation AUC (binary). No class or hazard weighting. Total wall time about 6 minutes on the GPU.
- Training splits: PIE set01/02/06 train, set04/05 val, set03 test (test never used for early stopping). JAAD: WACV default split.

### Convergence warning
Hazard heads with E-LR (CR and S-cens, PIE and JAAD) **hit the 80-epoch cap in all 24 runs** (`epochs=80` in the log; validation NLL still improving). Their best validation NLL is clearly worse than the GRU's (CR, PIE: about 2.17 for LR vs about 1.3 for GRU; lower is better), which points to under-training rather than a real encoder gap. I did not tune the optimiser for the LR encoder. **Treat all E-LR hazard results as under-trained**. Gates are therefore evaluated on E-GRU, which converged (stopped by patience in 44 of 45 PIE GRU runs; one S-cens GRU run hit the cap).

### Test-set point estimates (mean of 3 seeds; PIE set03)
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

### Observations (descriptive, no gate decisions here)
- B-std on its own windows reaches AUC 0.87-0.93 for every feature set, including **F0 (exposure proxies only): 0.87 (GRU) and 0.87 (LR)**.
- The same B-std models fall to 0.37-0.50 AUC on phase-matched windows and 0.48-0.59 on landmarks at 2 s (table above).
- Landmark-trained models score 0.64-0.81 on landmarks, i.e. a harder but different task.

---

## 5. Phase 3: gates G1-G4 and decision (OLD typing)

*(source: `results_P3.md`)*


Run date: 2026-11-20. Test sets only for reporting (PIE set03; JAAD WACV test split). Pedestrian-clustered bootstrap, B = 1,000, 95% percentile CIs, paired across models; each model value is the mean of 3 seeds. Code: `code/p3_analysis.py` (plus `sanity.py`, `perseed.py`). Frozen config hash unchanged since P0: yes. Tables: `results/*.csv`, `results/gates.json`.

### Gate table (thresholds from `pilot_config.json`, frozen before training)

| Gate | Quantity | Result | Pass condition | Outcome |
|---|---|---|---|---|
| **G0** event typing reliable | P0b labels by a model rater (Claude), see `results_P6_G0.md` | frozen rule: 65% / kappa 0.31; repaired rule: 90% / 0.80 on a fresh PIE sample (n = 30) | agreement >= 90%, kappa >= 0.8 | **FAILED on the frozen rule; PASSED narrowly after one repair** (model-rated, not human) |
| **G1** exposure explains binary scores | (a) F0-only B-std AUC on P-std (GRU) | 0.871 [0.840, 0.901] | >= 0.80 | pass |
| | (b) B-std (GRU, F2) AUC drop, P-std to P-lm (2 s) | 0.284 [0.250, 0.318] | >= 0.05, CI > 0 | pass |
| | same drop to P-phase (reimplementation, unverified) | 0.403 [0.367, 0.442] | info only | n/a |
| **G1 overall** | (a) or (b) | | | **PASS** (with caveats below) |
| **G2** formulation viable | CR minus B-std on P-std (non-inferiority) | -0.202 [-0.248, -0.165] | >= -0.02 | **fail** |
| | CR minus B-lm, P-lm AUC at 2 s | 0.002 [-0.019, 0.023] | >= +0.02, CI > 0 | fail |
| | CR minus B-lm, IPCW Brier at 4 s | -0.003 [-0.006, -0.000] | < 0, CI excl. 0 | pass (small) |
| **G2 overall** | non-inferior AND (AUC gain OR Brier lower) | | | **FAIL** (non-inferiority fails) |
| **G3** ego speed sits in lambda_pass | GRU change in concordance when ego is added (F2 - F1): cause 1 / cause 2 | -0.039 [-0.053, -0.028] / -0.007 [-0.015, +0.000] | cause-2 loss >= 2x cause-1 loss, > 0 | **fail** |
| **G4** censoring matters in JAAD | Aalen-Johansen minus naive crossing incidence at 3 s (all JAAD peds, entry origin) | 0.80 pp [0.65, 0.99] | >= 3 pp, CI > 0 | **fail** |

(Negative means adding the ego features did not help. Both changes are negative here, clearly so for cause 1; so the "loss from removing ego" that G3 needs is zero or negative for both causes.)

### Decision (pilot.md section 3)
G0 passed narrowly after one repair (model-rated): G1 passes, G2 fails, G3 fails, G4 fails.
- "G0 and G1 pass, G2 fails" gives the **measurement paper** outcome (audit + exposure decomposition + landmark protocol; the formulation reported as a tool, not as a better model).
- "G3 fails": drop H3 from the headline.
- "G4 fails": JAAD becomes secondary; the censoring claim narrows to typed outcomes.
- The stop rule (G1, G2 and G4 all fail) is **not** triggered, because G1 passes.

**G0 is provisional.** It was done by a model rater, not by you, and it passed only on a re-check after repairing the typing rule (it failed once, not twice, so the stop rule is not triggered). A human pass is still advisable. The tables below are the OLD-typing run; the repaired-typing re-run is in `results_P7_repaired_typing.md`.

### What the numbers do and do not support

**G1 (supported, but narrower than the headline).**
- Exposure-type features alone (ego speed/acceleration + box height/growth) give AUC 0.87 on the benchmark windows, about as high as the full-feature model (0.88). On landmarks the same B-std models give 0.48 (F0), 0.55 (F1), 0.59 (F2): they do not transfer to an unanchored sampling scheme. So benchmark-window AUC is strongly shaped by the window construction. This holds across all 3 seeds.
- It does **not** show that the signal is "time until the car passes". F0 includes box height and growth, which carry pedestrian-distance information; I ran no speed-only model and no mediation test (E2b partial R2 not run). The drop from P-std to P-lm also mixes in a train/test mismatch (B-std was trained on event-anchored windows only), so the drop is not purely an exposure effect.
- Exposure proxies still carry signal on landmarks: B-lm with F0 only reaches 0.70 AUC at 2 s (CR F0: 0.73), against 0.78 for F1.
- P-phase: B-std falls to 0.475 [0.431, 0.520], below chance. That is far lower than the 0.79 the temporal-validity write-up reports for its control. My control is a reimplementation I could not check against that repository, so I do not rely on it.

**G2 (fails, with unstable seeds).**
- CR scored by its 4 s crossing probability gets 0.676 [0.636, 0.711] on benchmark windows vs 0.878 [0.848, 0.908] for B-std. Per seed, CR (GRU, F2) gives 0.479, 0.786, 0.762 (seed 0 stopped early at epoch 20 with a worse validation NLL), so the seed mean is unreliable; even the two good seeds are about 0.1 below B-std. The pre-registered rule uses the mean, and it fails.
- On landmarks, CR and the binary landmark baseline are statistically indistinguishable on AUC at 2 s (0.002 [-0.019, 0.023]); against the stricter 2-second binary baseline CR is slightly lower (-0.017 [-0.038, 0.005], CI includes 0). Only the 4 s Brier score favours CR (-0.0034). The pilot gives no evidence that the competing-risks head ranks crossing better than a binary landmark classifier. Its remaining advantage is a full time-to-event distribution, which these metrics do not reward.
- Per-model numbers for S-cens, F0/F1/F2 and both encoders are in `results/pie_all_models.csv` and `results/pie_gru_per_seed.csv`.

**G3 (fails).** Adding ego speed/acceleration to the box features lowered cause-1 concordance (0.757 to 0.718, CI of the change excludes 0) and left cause 2 unchanged within noise (0.917 to 0.911). At face value this argues against H3 in this setup. Caveat: the PIE train split (set01/02/06) is much smaller than the test set (set03), so ego speed may simply not generalise across sets; F2 models also vary more between seeds.

**G4 (fails at the pre-registered horizon).** Over all of JAAD, 16% of tracks are censored before 3 s, but the effect on crossing incidence at 3 s is only about +0.8 pp (Aalen-Johansen 7.7% vs naive 6.9%), because the population is dominated by extra pedestrians who almost never cross. In the behaviour-annotated subset (n = 412 with a landmark) no track is censored before 3 s, so the difference is zero. A secondary landmark-pooled check (sanity.py) gives about +1.0 pp, with 28% of landmarks censored before 3 s. The JAAD model check below is also close to null.

JAAD test landmarks (F1 features, mean of 3 seeds, no CIs):

| head | enc | AUC@2s | Brier@4s | mean pred @4s | IPCW observed @4s |
|---|---|---|---|---|---|
| cr | LR | 0.632 | 0.131 | 0.314 | 0.080 |
| cr | GRU | 0.852 | 0.063 | 0.085 | 0.080 |
| naive | LR | 0.653 | 0.123 | 0.301 | 0.080 |
| naive | GRU | 0.848 | 0.062 | 0.071 | 0.080 |
| blm | LR | 0.785 | 0.213 | 0.454 | 0.080 |
| blm | GRU | 0.856 | 0.069 | 0.075 | 0.080 |

For the GRU rows, CR, Naive-cens and B-lm have the same discrimination (0.85-0.86). Calibration-in-the-large at 4 s: observed 0.080 (IPCW); CR 0.085, Naive-cens 0.071, B-lm 0.075. The direction matches H4 (Naive-cens under-predicts) but the gaps are small and have no uncertainty estimate. LR hazard rows are under-trained; ignore them.

### Deviations and limitations (full list in `deviations.md`)
- G0 done by a model rater only (see `results_P6_G0.md`); the typing rule used in the tables below is the one that FAILED G0 and was later repaired.
- B = 1,000 bootstrap resamples (the pilot spec is silent; the full study says 2,000-10,000). Only 3 seeds; CR F2 shows seed instability.
- E-LR hazard models hit the 80-epoch cap and are under-trained; gates use E-GRU, as set in the frozen config. The LR and GRU conclusions differ, so the encoder choice matters.
- The G2 Brier criterion is at 4 s (B-lm's horizon), not integrated, because binary models give one horizon only. I added a 2-second binary baseline (B-lm-2s) that is not in the frozen config; it is reported as an extra and changes no gate.
- Concordance is an unweighted Wolbers-type version (no IPCW) at tau = 4 s on landmarks of the same pedestrians (the clustered bootstrap handles the dependence).
- JAAD G4 uses an entry-time origin on all JAAD pedestrians; this choice affects the effect size and was varied only by the beh-only and landmark-pooled checks.
- Annotation features only: nothing here speaks to visual models.
- All training ran on the local RTX 3050 6GB (about 6 minutes); analysis (bootstrap) ran on CPU plus GPU for concordance.

### Suggested next steps
1. **Optional human G0 pass:** review `p0b_labels_model_rater.csv` (it shows my labels, so it is not blind) or label `p0b_sample.csv` fresh. G0 was already done once by a model rater (`results_P6_G0.md`).
2. If continuing: train the LR hazard models longer, use 5 seeds, and run a speed-only B-std to separate ego speed from the box-height cues in F0.
3. Check the phase-matched control against the temporal-validity repository's own numbers.

---

## 6. Diagnostic: why benchmark-window AUC collapses on landmarks (3 seeds)

*(source: `results_P4_diagnostic.md`)*


Run 2026-11-20, `code/diag_gap.py`, table in `results/diag_gap.csv`. Same B-std / B-lm / CR GRU models (mean of 3 seeds), PIE test set. No retraining. Question: is the 0.87 (windows) to ~0.5 (landmarks) drop an implementation or sample-selection artifact, or a real difference in what is being scored?

| Subset of test landmarks (positives = crossing within 2 s) | B-std F0 | B-std F1 | B-std F2 | B-lm F2 | CR F2 |
|---|---|---|---|---|---|
| Own WACV windows (reference) | 0.871 | 0.926 | 0.878 | 0.708 | 0.676 |
| S1: cross vs pass, both 1-2 s before outcome | 0.895 | 0.957 | 0.904 | 0.737 | 0.604 |
| S2: cross vs pass, both within 2 s | 0.916 | 0.965 | 0.923 | 0.806 | 0.676 |
| S3: cross vs event-free beyond 2 s | 0.410 | 0.497 | 0.543 | 0.728 | 0.750 |
| S4: cross vs all non-cross (P-lm, unweighted) | 0.478 | 0.560 | 0.594 | 0.739 | 0.740 |

(counts: 719 crossing landmarks, 1,888 pass-within-2 s, 12,151 event-free beyond 2 s)

### Reading
- **Not an implementation artifact.** When the landmark pipeline is restricted to the window-like contrast (cross vs pass shortly before the outcome), B-std scores 0.90-0.92, matching its window AUC. The feature and landmark code reproduce the window result.
- **The collapse comes from one comparison: crossing vs pedestrians with no outcome in the next 2 s (S3).** There B-std is at or below chance (F0 0.41). Windows never contain that contrast: every window negative is 30-60 frames from its track end (the class-dependent anchor; AUC of `r` alone on these windows is 1.00).
- **So what the benchmark-window AUC rewards is cross-vs-pass discrimination, and exposure-only features (F0, ego speed and box size) do that well (0.90-0.92 on S1/S2).** That fits the "crossing before passing" account for the PIE label. It does not say benchmark windows are "wrong": the two protocols answer different questions, and the review's caution holds that the drop alone does not prove the protocol caused it.
- **The landmark-trained models show the reverse profile.** B-lm and CR are good at S3 (0.73-0.75) but weaker on S1 (B-lm 0.74, CR 0.60): they rank "crossing soon" above "nothing soon" but do not separate crossing from passing among imminent events. CR's weakness on S1 is a real limitation of the current formulation, not just a benchmark mismatch.
- Not tested here: what B-std learns on S3 (why F0 goes below 0.5; plausibly low ego speed far from the car looks like "crossing" to a model trained only against fast-moving passes). This is a hypothesis, not a result.

### Not done (still open from the review)
- **G0**: needs the author's labels (`p0b_sample.csv`, `p0b_jaad_strips/`; 30 PIE videos to download).
- **Phase-matched control**: cannot be checked without the temporal-validity repository's code or numbers. Treat P-phase (0.475) as unverified.

---

## 7. Phase-matched control, reconciled with the temporal-validity reference

*(source: `results_P5_phase_control.md`)*


Run 2026-11-20. Code: `code/p5a_reproduce_ref.py`, `code/p5b_phase_control.py`. Tables: `results/phase_control_*.{csv,json}`. The reference repository (`arifshekhk8/pedestrian-crossing-temporal-validity`) is cloned to `ref_tv/` as read-only reference; none of its code was run, and its `meta.pkl` was loaded with an unpickler that refuses all classes and functions.

### 1. Why my earlier P-phase number (0.475) was not comparable
Two mistakes of mine, both now corrected:
1. **The reference's 0.79 is not a model AUC.** It is the AUC of the nuisance variable (frames-to-track-end) *after* matching (0.7919 overall; 0.766 / 0.801 / 0.824 train / val / test). Its trained models score 0.88-0.91 on the matched data (GRU 0.882, LR bbox+ego 0.905, LR ego-speed only 0.831). My idea/pilot notes had read the 0.79 as a performance figure, and I then expected my model AUC to land near it.
2. **The reference retrains on matched data; I evaluated a model trained on the original windows on matched windows.** That is a train/test sampling mismatch, and it is what produced 0.475.

### 2. Reproduction of the reference from its released arrays
Using its `X.npy`, `y.npy`, `meta.pkl` and its official-style split (train set01/02/04, val set05/06, test set03):

| Quantity | Mine | Reference |
|---|---|---|
| frames-to-end AUC, overall / train / val / test | 0.7919 / 0.7664 / 0.8007 / 0.8241 | 0.7919 / 0.7664 / 0.8007 / 0.8241 |
| LR bbox + ego-speed, test AUC | 0.9053 | 0.9053 |
| LR ego-speed only | 0.8309 | 0.8309 |
| LR bbox only | 0.8979 | 0.8979 |

All agree to four decimals (required: within 0.01).

### 3. Their rule applied to my pipeline (official PIE split: train set01/02/06, test set03)
Rule frozen from training positives only: floor = 82 frames, median 292. Each negative keeps its original window count; its target frames-to-end is drawn from the train-positive distribution and clipped to what its track allows; 133 negative pedestrians with tracks too short for the floor are dropped (1,166 kept); 16 consecutive frames required.

- Frames-to-end alone: original windows 1.000 / 1.000 / 1.000 (train/val/test); matched **0.759 / 0.727 / 0.823**. This mirrors the reference (0.766 / 0.801 / 0.824). The matching is incomplete in the same way, for the same reason (short negative tracks, clipping).
- Retrained-on-matched models (mean of 3 seeds; matched test; pedestrian-bootstrap 95% CI for the GRU seed-ensemble):

| Features | Train orig, test orig | Train orig, **test matched** (my old P-phase) | Train matched, test orig | **Train matched, test matched (valid control)** |
|---|---|---|---|---|
| F0 exposure proxies, GRU | 0.866 | 0.531 | 0.477 | **0.863** [0.832, 0.890] |
| F0, LR | 0.868 | 0.555 | 0.538 | 0.833 |
| F1 box only, GRU | 0.925 | 0.484 | 0.548 | **0.884** [0.858, 0.907] |
| F2 box + ego, GRU | 0.874 | 0.588 | 0.569 | **0.858** [0.827, 0.885] |
| F2, LR | 0.870 | 0.587 | 0.556 | 0.848 |

The matched-trained GRU values (0.86-0.88) and F0 LR (0.833, vs the reference's 0.831 for LR ego-speed only) agree with the reference's reported range.

### 4. Independent control that does not rely on the matching being perfect
Because frames-to-end still has residual power (0.82 on test), I also computed **AUC stratified by frames-to-end** (6 quantile strata of the matched test set, weighted by positive-negative pairs). Within strata the nuisance alone scores only 0.57.

| Matched-trained model | Stratified AUC [95% CI] |
|---|---|
| F0 exposure proxies, GRU | 0.840 [0.802, 0.874] |
| F1 box only, GRU | 0.864 [0.830, 0.893] |
| F2 box + ego, GRU | 0.826 [0.785, 0.864] |

(LR: 0.806, 0.865, 0.826.) Per-stratum AUCs stay between 0.75 and 0.95.

### 5. What this changes
- **P-phase = 0.475 is withdrawn.** It was a train/test mismatch, not a control. The "drop P-std to P-phase = 0.40" row in the G1 table of `results_P3.md` should be disregarded. G1 (a) and (b-to-landmarks) do not use it and stand as computed.
- **Phase matching does not remove the signal.** With frames-to-end matched or stratified, exposure-only features (F0) still reach 0.83-0.86 and box-only features 0.86-0.88. So the high benchmark AUC from simple features is **not explained by the frames-to-end sampling nuisance alone**. This weakens a purely "sampling artifact" reading of the 0.87 and agrees with the reference's own conclusion (the control reduces but does not eliminate it).
- **Models are sensitive to how windows are sampled even when AUC stays high.** A model trained on one sampling scheme scores 0.48-0.59 on the other (both directions). The cues that work under original sampling are not the ones that work under matched sampling.
- **Consistent with the diagnostic in `results_P4_diagnostic.md`:** the signal separates crossing from passing/waiting pedestrians; it does not separate crossing from pedestrians far from any outcome, for models trained on window protocols.

### Caveats
- Matched negatives are earlier in their tracks (median frames-to-end 190 vs 297 for positives) and come from the 1,166 pedestrians with long-enough tracks, so the matched population differs from the original negatives; some of that shift is the selection effect of dropping short tracks.
- Matching and stratification control one nuisance variable (frames-to-end). Other class-dependent differences between positives and negatives (track length before the anchor, pedestrian distance, ego state) are not controlled.
- The reference's split differs from the official split I use (set04 is train there, set06 is val). The reproduction in section 2 used its own split; section 3 uses mine.
- 3 seeds; CIs are pedestrian-bootstrap on the seed ensemble (B = 500).

---

## 8. G0: visual verification of event typing (model rater)

*(source: `results_P6_G0.md`)*


Run 2026-11-20. Code: `code/p0b_render.py`, `code/p0b_render2.py`, `code/p6_g0_score.py`. Labels: `p0b_labels_model_rater.csv` (120 tracks), `p0b_labels2_model_rater.csv` (30 fresh PIE tracks). Images: `p0b_img/`, `p0b_img2/`. Scores: `results/g0_scores.csv`, `results/g0_validation_scores.csv`, `results/g0_disagreements.csv`.

### Read this first: who did the labelling
**I (Claude) labelled the tracks, not you.** `pilot.md` specifies the author as the rater, with an intra-rater kappa from 30 repeats a day apart. What I did instead:
- Rendered a 2x2 montage per track (frames end-90, -60, -30, 0, pedestrian boxed). PIE frames were fetched by HTTP range requests from the York server, so no videos were downloaded.
- Labelled all 120 tracks of `p0b_sample.csv` looking only at the images (not the stratum, end-reason or speed columns), with categories ego_passed / occluded / clip_end / other. A pedestrian at an image border while the scene moves = ego_passed; hidden behind a vehicle/crowd = occluded; visible in the interior = other (cannot tell from frames).
- **No intra-rater kappa:** I cannot re-rate "a day later" with no memory. The kappa below is heuristic-vs-my-labels only.
- I cannot see GPS speed, and "ego was moving" is judged from how the scene shifts. For slow or stopped ego that judgement is uncertain.
Treat this as a **model-rater G0**. It does not replace your own check, but it is a real look at the footage and it found real problems.

### Result 1: the pre-registered typing rule fails G0
Pass = ego_passed; censored = occluded / clip_end / other. Tracks whose type is decided by the end rule (non-crossers and "irrelevant"; n = 78):

| Rule | Agreement | Kappa |
|---|---|---|
| Frozen main rule (border exit + PIE ego > 5 km/h; "irrelevant" always pass) | 65.4% | 0.31 |
| Same, PIE only (n = 39) | 56.4% | 0.07 |
| Same, JAAD only (n = 39) | 74.4% | 0.44 |

Gate: >= 90% and kappa >= 0.8, so **G0 fails on the frozen rule.** Two causes:
1. **"Irrelevant pedestrians are pass" is wrong.** 18 false passes (8 PIE, 10 JAAD): irrelevant tracks often end occluded or visible in the interior, not at a border.
2. **The PIE ego > 5 km/h condition misses real border exits.** Of 36 PIE non-crossing border exits in both samples, 13 are labelled ego_passed with ego <= 5 km/h. GPS speed and my labels overlap with no clean threshold (the 5 km/h cut gives 64% agreement; no cut at all gives 92%).

### Result 2: one repair, re-checked on fresh data
Repair (the single allowed by `pilot.md`): **pass = the track ends at an image border, for every non-crossing track (variant 2b, no speed condition); "irrelevant" tracks are typed by the same end rule instead of being forced to pass.**

| Check | n | Agreement | Kappa |
|---|---|---|---|
| In-sample (the 78 non-crossing tracks the repair was derived from) | 78 | 92.3% | 0.84 |
| of which JAAD | 39 | 100% | 1.00 |
| of which PIE | 39 | 84.6% | 0.70 |
| **Fresh PIE sample, never seen before the repair** (stratified: 10 slow-ego border exits, 7 fast-ego, 13 non-border) | 30 | **90.0%** | **0.80** |

By stratum on the fresh sample: fast-ego border exits 7/7 correct; non-border tracks 13/13 correct (11 occluded, 2 other, none were border exits); slow-ego border exits 7/10 correct. The 3 misses are slow-ego exits where the ego was stopped (queued at a light or behind a tram) and I labelled "other"; these are the cases the speed condition was meant for. A speed threshold would not separate them (their GPS speeds, 0.8-2.8 km/h, overlap with 1.0-4.4 km/h for real passes).

### Decision
- **G0 passes after one repair, narrowly.** The fresh-sample result sits exactly on both thresholds with n = 30 (agreement 27/30, 95% CI roughly 74-97%), and it was a deliberately hard sample (slow-ego exits over-represented).
- Pilot rule: "G0 fails twice -> stop". It failed once (frozen rule) and passed on the re-check, so the competing-risks framing is **not stopped by G0**.
- The repaired typing is not frozen into the pilot results yet. **Every number in `results_P0.md` to `results_P5_phase_control.md` used the old rule** (ego > 5 km/h; irrelevant = pass). In particular PIE "pass" counts and the 60 PIE censored tracks change. The pilot's own limitation note ("GPS speed used for typing and for features") is removed by the repair.

### Limits of this G0
- One rater, a model, with the labelling procedure above; no intra-rater kappa.
- The repair was designed after seeing sample 1, and the JAAD half of the repair (irrelevant by end rule) is validated only in-sample (39/39).
- The fresh sample is PIE only and small.
- "other" mixes "cannot tell" with "visible interior"; collapsing it into censored is a judgement call.
- Your own pass over `p0b_labels_model_rater.csv` (it shows my label next to each track, so it is not blind) or a fresh blind pass would still be the proper G0.

### Suggested next step
Re-run P1-P3 under the repaired typing (about 25 minutes on the local GPU, no new design decisions), and compare against the old results. That is the sensitivity the pilot already required (variant 2b), now justified by evidence.

---

## 9. P1-P3 re-run under the repaired typing

*(source: `results_P7_repaired_typing.md`)*


Run 2026-11-20 on the local RTX 3050. Typing rule: **border exit = pass for every non-crossing track, no PIE speed condition, "irrelevant" tracks typed by the end rule** (variant `rep`, `code/common.py`). Everything else (features, models, seeds, gates, thresholds) is unchanged from the frozen config. Old-typing outputs are kept in `old_typing/`. Rule change logged as D11/D12 in `deviations.md`. G0 behind this repair is a model-rater check (`results_P6_G0.md`), narrowly passed.

### What changed in the data
- PIE landmarks 37,455 -> 37,469; test passes 3,477 -> 3,583; track-end censoring before the horizon 433 -> 238 landmarks. JAAD landmarks 17,228 -> 17,224; censored before horizon 6,115 -> 6,345.
- Crossing events and window datasets are identical (typing does not touch crossers or WACV windows).

### Gates: old vs repaired typing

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

### The G2 change is mostly not a typing effect
- **B-lm F2 barely moved** (landmark AUC at 2 s: 0.739 -> 0.733). What moved is **CR (GRU, F2)**: 0.740 -> 0.764.
- The earlier CR F2 result was pulled down by one unstable seed (seed 0: 0.688 on landmarks, 0.479 on windows). In this run its three seeds are 0.765 / 0.767 / 0.761 on landmarks and 0.764 / 0.752 / 0.764 on windows (`results/pie_gru_per_seed.csv`). Training is non-deterministic in the sense that the same seed gives different weights when the target typing changes slightly, so I cannot separate "typing helped" from "that seed no longer failed".
- The CR-vs-B-lm edge is **F2-specific**: with F1 features CR 0.783 vs B-lm 0.775 at 2 s (no difference). CR keeps its advantage over B-lm only when ego features are present, which is the case where B-lm degrades (F1 -> F2: 0.775 -> 0.733 while CR 0.783 -> 0.764).
- S-cens F2 now has its own bad seed (landmarks 0.735 / 0.560 / 0.746; windows 0.592 / 0.221 / 0.563), so single-seed instability is a property of these small models, not of CR specifically.
- Non-inferiority on benchmark windows still fails: CR 0.760 vs B-std 0.878 (gap about 0.12; all three CR seeds are below 0.79). The benchmark-window protocol still favours the model trained on it.

### What this does and does not change
- **G1 and the diagnostic story stand**: exposure-type features reach 0.87 on benchmark windows and fall to about 0.48 on landmarks; the cross-vs-pass vs cross-vs-nothing contrast from `results_P4_diagnostic.md` was not re-run but depends on the same B-std models, whose numbers did not move.
- **G2 is closer but not passed**, and the part that flipped should be re-tested with more seeds before anyone leans on it (5 seeds per the full study, 3 here).
- **G3**: adding ego features still hurts cause-1 concordance (smaller drop this time, CI still excludes 0).
- **G4 unchanged**: JAAD crossing incidence is unaffected by how non-crossing tracks end.
- P-phase numbers in `results/g1_exposure.csv` / `pie_all_models.csv` remain the invalid train/test-mismatch version (see `results_P5_phase_control.md`); ignore them.
- Limits as before: 3 seeds, annotation features only, one typing repair derived from a model-rater G0.

---

## 10. New plan, phase 1: S1-S4 trade-off with 5 seeds (GATE A)

*(source: `results_P8_S1S4_5seeds.md`)*


Run 2026-11-20 on the local RTX 3050. Config frozen before any modelling: `phase2_config.json` (SHA-256 `182a63aa4651a57fb0992603dfd7828e3899b9d7927244c1ec958094bf218466`). Repaired typing (`rep`), official PIE split, **test = set03 only**; early stopping on validation only. E-GRU, seeds 0-4. Pedestrian-clustered bootstrap, **B = 2000**, 95% percentile CIs, resampled pedestrians shared across models (paired). Every cell below is the **mean of 5 seeds** with the CI of that mean; per-seed values are in the appendix. Code: `code/p8_build_matched.py`, `p8_train.py`, `p8_eval.py`. Raw numbers: `results/p8_summary.json`, `results/p8_tables.md`.

Subsets (landmarks of set03; 2 s = 10 bins): S1 = cross vs pass, both 1-2 s before the outcome; S2 = cross vs pass within 2 s; S3 = cross within 2 s vs no outcome in the next 2 s; S4 = cross within 2 s vs all other landmarks. Scores: probability outputs for the binary models, cumulative crossing incidence at 2 s for CR. AUC unweighted apart from the bootstrap pedestrian weights.

### GATE A: FAILED
Frozen condition (F2 features): B-std's S1 minus S3 gap **and** B-lm's S3 minus S1 gap both have CIs excluding 0.

| feats | B-std: S1 - S3 | B-lm: S3 - S1 | B-lm-2s: S3 - S1 | CR: S3 - S1 |
|---|---|---|---|---|
| F0 | 0.502 [0.467, 0.535] | 0.002 [-0.026, 0.029] | -0.004 [-0.030, 0.022] | 0.028 [-0.001, 0.057] |
| F1 | 0.460 [0.426, 0.495] | -0.023 [-0.049, 0.003] | 0.041 [0.014, 0.068] | 0.089 [0.061, 0.119] |
| F2 | 0.448 [0.414, 0.480] | 0.015 [-0.010, 0.040] | 0.052 [0.025, 0.079] | 0.112 [0.085, 0.141] |

- **B-std half: confirmed.** At F2 the gap is 0.448 [0.414, 0.480]; F0 and F1 are similar. This is not a seed effect.
- **B-lm half: not confirmed.** At F2 the gap is 0.015 [-0.010, 0.040] (F0 0.002, F1 -0.023, both CIs include 0). The binary "cross within 4 s" landmark model is roughly flat across S1-S3.
- The reverse profile does appear for **CR** (S3 - S1 = 0.112 [0.085, 0.141] at F2; 0.089 at F1) and for **B-lm-2s** (0.052 [0.025, 0.079] at F2; 0.041 at F1), but those are not the pre-registered B-lm test. Per the plan, Phase 3 (architecture) is not run; Phase 2 follows.

### Table 1: own windows and S1-S4 (mean of 5 seeds [95% CI])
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

### Phase controls (matched windows and frames-to-end-stratified AUC)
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

### What carries the signal: single-feature-group B-std (5 seeds)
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

### S3 hypothesis: does "slow ego + small box" get scored as crossing?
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

### Limits
- Annotation features only; GRU only (LR hazard heads were under-trained earlier and are not used here).
- S3's positives in the extreme cell are few (n = 36), so cell-level means are noisy even though the share of controls is based on 1,970.
- B-lm's flat profile is one pre-registered model; B-lm-2s and CR show a profile, so "landmark training reverses the trade-off" is not a general finding of this phase.
- Test set is a single official split (set03); pedestrians are clustered, landmarks within a pedestrian are not independent (the bootstrap handles that).

### Appendix: per-seed values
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

---

## 11. New plan, phase 2: published open-weight models (BLOCKED)

*(source: `results_P9_external_models.md`)*


Run 2026-11-20. **No external-model number is reported in this file, and none has been substituted.** Everything below is what I verified and what blocked each model. Repos are cloned read-only in `ext_repos/` (not modified; none of their code was executed). There is no conda on this machine, so isolated environments would be `python -m venv`; only a small `gdown` venv was created (`venvs/gd`).

### What was verified
| Check | Result |
|---|---|
| All checkpoints load with `torch.load(weights_only=True)` | **Yes**, for Pedestrian Graph+ `pie-23-h2d`, `pie-23-VF`, `pie-23-VS`, `pie-23-IVFT-h2d` (72-108 tensors each) and Yao `all_relation_original_PIE.pth` (39 tensors). No full unpickling is needed for any of them. |
| Yao SF-GRU weights | Not touched (per the rules). |
| PIEPredict intention model | `data/pie/intention/context_loc_pretrained/model.h5` is a Keras 2.2.1 / TF-backend ConvLSTM: 15 observed frames of VGG16 context features + box, trained on the annotated `intention_binary` target (`seq_type: intention`). Readable with h5py; running it needs a rebuilt architecture or a legacy TF 1.x environment. |
| PG+ Google Drive "pre-processed data" | 22,083 files. The PIE part has 5,500 frames in `PIE/data` and 5,500 in `PIE/imgs`, covering **set01 and set02 only. There is no set03.** All are pickle files (restricted unpickling would be needed). |

### Why each model is blocked
**Common blocker: no set03 imagery or keypoints on this machine.**
- Every external model needs per-frame inputs derived from the PIE images (VGG16 context features for PIEPredict and Yao; pose keypoints for Pedestrian Graph+). The PIE videos are 1.3-1.7 GB files on the York server; the 19 set03 videos total about **27 GB**. Measured download speed from this machine: **2.9 MB/s**, so roughly **2.6 hours** on one stream. Free disk is **23 GB**, so videos would have to be downloaded, processed and deleted one at a time.
- Landmark scoring needs a 15- or 32-frame history ending at each of about 14,900 set03 landmarks, so extraction covers essentially all pedestrian-visible set03 frames. HTTP frame seeking (about 10 s per frame) is far too slow for that.

**Pedestrian Graph+ (`pie-23-h2d`, then VF / VS / IVFT-h2d)**
- Its own-window reproduction needs their benchmark-window data for **set03**. Their Drive sample has set01/set02 only, which are *training* sets in the official split, so it cannot be used for scoring or for the "all test IDs are set03" check.
- The keypoints in their pickles are **3D** (x, y, depth, confidence; 19 joints) from a pose pipeline whose code is not in the repo. The `h2d` checkpoints use the 2D channels, but "regenerating keypoints in their exact format" means reproducing an unreleased estimator and joint ordering. The F (forecast), V, S and I variants additionally need forecast keypoints, ego speed, segmentation maps and image crops.
- Their test script also needs the `pcpa_*` result pickles from the same Drive folder.
- Under your rule (windows must reproduce within 0.02 before landmark results are trusted), this model cannot get past the reproduction step with what is available.

**PIEPredict intention model (the control)**
- Needs VGG16 context-pad-resize features for every frame in each 15-frame history (set03 imagery, above), plus either a legacy-TF environment or a weight conversion verified to give identical outputs on 100 samples.

**Yao et al. (`all_relation_original_PIE.pth`)**
- The dataset class loads VGG16 context features (`saved_output/.../features_context_pad_resize/vgg16_none`), local box patches and traffic features (crosswalks, lights, signs). Traffic features are derivable from annotations I have; the VGG16 features again need set03 images.

**Yang et al. 2022 (optional)**: not attempted (the plan makes it conditional on items 1-3).

### What it would take to proceed (needs your decision)
1. Download the 19 set03 videos one by one (about 2.6 hours of transfer), extract the pedestrian context crops / keypoints needed, and delete each video afterward. This is the only practical route to set03 imagery.
2. Port PIEPredict's context pipeline (pad-resize crops, Keras VGG16 features) and the h5 weights; run Yao through its own repo code in a venv with an adapter in `code/ext/`.
3. Pedestrian Graph+: either locate the exact keypoint pipeline that produced their data, or accept it cannot be reproduced and drop it. I would not substitute a different pose estimator and call the result "Pedestrian Graph+".

I have not started the download: it is a multi-hour, about 27 GB transfer onto a disk with 23 GB free, and the payoff (some of the planned external models) depends on the porting steps above.

### Consequence for the decision
The external question ("do published window-trained models collapse on S3?") is **unanswered**, so decision branch (ii) vs (iii) cannot be chosen. Branch (iv) is what the pre-registered Gate A rule produces (see `results_P8_S1S4_5seeds.md`); this phase neither supports nor contradicts it.

---

## 12. New plan, phase 3: architecture gate (NOT RUN)

*(source: `results_P10_architecture.md`)*


Phase 3 runs only if GATE A passes. **GATE A failed** (see `results_P8_S1S4_5seeds.md`): B-std's S1-minus-S3 gap is confirmed (0.448 [0.414, 0.480] at F2), but B-lm's S3-minus-S1 gap is not (0.015 [-0.010, 0.040]). Per the frozen `phase2_config.json`, no M0-M6 model was trained and GATE C was not evaluated.

Two observations from Phase 1 that bear on the architecture question (they do not replace the gate):
- The reverse profile (better on S3 than on S1) is present for **CR** (0.112 [0.085, 0.141] at F2) and **B-lm-2s** (0.052 [0.025, 0.079]), absent for B-lm. CR's S1 value (0.641 at F2) is the weak spot that a factorised "when vs which" head, or the mixed-batch fixes (M2/M3), would target.
- If the project continues, the next step would be a revised Gate A that names CR as the landmark comparator. That revision is made after seeing these results, so it would need a fresh test (for example a different split) rather than another run on set03 under the present rule.

---
