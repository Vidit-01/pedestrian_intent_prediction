# Pedestrian crossing intention: all ideas and results

Compiled 3 December 2026 from the idea documents, pilot reports, the literature map and saved notes in this folder. Nothing was re-run to write it. Each section links to its sources, which hold the full tables and deviation logs.

## Contents

1. [Overview](#1-overview)
2. [Shared background: task, datasets, metrics](#2-shared-background)
3. [Findings that recur across projects](#3-findings-that-recur-across-projects)
4. [Literature map](#4-literature-map)
5. [A. Paper reimplementations](#a-paper-reimplementations-on-jaad)
6. [B. Dense vs routed ViT](#b-dense-vs-routed-vit)
7. [C. Reading the Driver (RP)](#c-reading-the-driver-rp)
8. [D. LIA-JEPA](#d-lia-jepa)
9. [E. RF-JEPA and its diagnostic](#e-rf-jepa)
10. [F. ICE-PRISM](#f-ice-prism)
11. [G. Crossing Before Passing](#g-crossing-before-passing)
12. [Open items](#12-open-items)
13. [Possible directions](#13-possible-directions)
14. [How much to trust this](#14-how-much-to-trust-this)

---

## 1. Overview

| # | Line of work | Core idea | What was run | Outcome |
|---|---|---|---|---|
| A | Reimplementations | Reproduce published methods on one shared setup | GTransPDM, Pedestrian Graph+, VIT-Ped, VLFM, CLIP; ACIT coded only | GTransPDM matches its paper. VIT-Ped does not |
| B | Routed ViT (own design) | Route each sample to different attention heads | Dense vs routed ViT on JAAD | Routing does not help; routers collapse |
| C | Reading the Driver (RP) | Models may predict the driver's braking, not the pedestrian | v1 gates, v2 timing study | v1 failed G1–G4. v2 waits for human annotation |
| D | LIA-JEPA | Intent as a latent response type of a world model | Full pilot on PIE | **STOP** |
| E | RF-JEPA | Per-agent response policies in a world model | Simulator and PushT pilot | **STOP** |
| E2 | Responsiveness vs stochasticity | Do world models confuse the two? | 33 + 3 training runs | **INCONCLUSIVE** |
| F | ICE-PRISM | Response signature across hypothetical vehicle behaviours | Gates 0, 1, 1b | Signature added nothing; human gates not run |
| G | Crossing Before Passing | Label = "crossed before the car passed" | Pilot, 5-seed study, G0 | Pre-registered Gate A failed: **stop** branch, with open items |

### How the ideas led to each other

- **RP** asked whether ego-vehicle behaviour leaks the crossing label.
- **LIA-JEPA** tried to remove that leak by construction: ego motion enters only the predictor, never the intent encoder.
- **LIA-JEPA's failure** taught three things that shaped RF-JEPA: frozen features already encode crossing (AUC 0.94); latent modes chosen by winner-take-all were empty; and the PIE benchmark is saturated and shortcut-prone. So RF-JEPA moved to simulation, where ground truth exists.
- **ICE-PRISM** returned to "how does the pedestrian respond to the vehicle?" with explicit hypothetical vehicle profiles and behavioural stages.
- **Crossing Before Passing** went back to the label itself and asked what a benchmark negative means.

### Approximate timeline

| When (2026) | Work |
|---|---|
| October | JAAD reimplementations; dense vs routed ViT; literature map (3 Oct) |
| 1 November | RP pilot v1 and v2 timing study |
| 7–8 November | LIA-JEPA pilot |
| 8–9 November | RF-JEPA pilot and diagnostic; ICE-PRISM gates |
| 19 November | Reimplementation report ([draft.pdf](draft.pdf)) |
| 20 November | Crossing Before Passing pilot and follow-up study; set03 download and PIEPredict port begun |

---

## 2. Shared background

**Task.** From a short observation of a pedestrian seen from the ego vehicle (commonly 16 frames at 30 fps), predict whether they will cross. The standard protocol (Kotseruba et al., WACV 2021) ends the observation 1–2 s before the event. The event is crossing onset, or, for non-crossers, the last frame the pedestrian is observable.

**Datasets**

| Dataset | What it has | Limits found in this work |
|---|---|---|
| **PIE** | 1,842 pedestrian tracks (519 crossers, 855 non-crossers, 468 "irrelevant"), GPS and OBD speed. Official split: train set01/02/04, validation set05/06, test set03 | Non-crosser tracks nearly always end at the image border; OBD speed updates at only 1.64 Hz; no participant IDs; no behavioural-stage labels |
| **JAAD** | 346 clips; "beh" subset (behaviour-annotated) and "all" subset | Ego motion only as categories; many tracks end with the clip or under occlusion |
| **ReactGrid** | Own 64×64 simulator with ground-truth reactions | Results may not carry to real video |
| **PushT** | LeWM's released robotics benchmark | Used only as a no-regression check |

**Split error in pilot G.** G's reports and frozen config call its split "official", but it is not. G trained on set01/02/**06** and validated on set**04**/05. The PIE data loader's split is train set01/02/04, validation set05/06. The test set (set03) is correct, so no test data leaked into training. G's numbers are still not directly comparable with results that use the official split.

**Metrics**

- **AUC** from predicted probabilities is the main number.
- **Benchmark AUC** is computed from rounded 0/1 predictions, which several papers appear to report.
- **Majority baselines:** JAAD_beh test is 62.6% positive (always "crosses": accuracy 0.626, F1 0.770). JAAD_all test is 17.5% positive (always "no": accuracy 0.825).
- Intervals are mostly bootstraps that resample whole pedestrians or videos.

---

## 3. Findings that recur across projects

Each holds only for the setting where it was measured.

1. **PIE and JAAD windows are confounded by how tracks end.** LIA-JEPA's crossing AUC fell from 0.94 to 0.37 on phase-matched windows. RP's base model reached AUC 1.0 with track-end timing among its covariates. In G, frames-to-track-end alone separates the classes (AUC 1.00 on original windows).
2. **Window-trained models separate "crossing" from "car passes", not from "nothing happens".** G's window model: 0.89–0.97 cross-vs-pass, 0.39–0.50 cross-vs-nothing.
3. **Simple inputs are already strong.** Box and ego features reach 0.87–0.93 on PIE benchmark windows.
4. **Added structure rarely beat the matched simple baseline:** routing (B), intent modes (D), response signature (F), competing-risks head on benchmark windows (G).
5. **JAAD_beh is close to chance for most models.**
6. **Cross-validation gains may not transfer.** Tuning Pedestrian Graph+ raised CV AUC from 0.607 to 0.779 while test AUC went from 0.693 to 0.671.
7. **Dataset signals need checking before use.** OBD speed is too coarse for onset timing; GPS-to-video lag could not be measured.
8. **A single unstable seed can flip a gate** (G's competing-risks model; RF-JEPA's reactivity score).

---

## 4. Literature map

Source: [PIP_Literature_Map.docx](pedestrian_intent_prediction/PIP_Literature_Map.docx), compiled 3 October 2026: 122 unique papers in 15 clusters. I read its overview and parts of the tables, not every entry.

| # | Cluster | Papers | Years |
|---|---|---|---|
| 1 | Surveys and reviews | 9 | 2019–2026 |
| 2 | Behavioural theory and classical models | 5 | 2009–2022 |
| 3 | Datasets | 8 | 2017–2025 |
| 4 | Benchmark protocols, shortcuts, generalisation | 5 | 2021–2025 |
| 5 | Skeleton / pose graph models | 11 | 2018–2025 |
| 6 | Recurrent and multi-stream fusion | 6 | 2015–2022 |
| 7 | 3D-CNN and video backbones | 11 | 2014–2024 |
| 8 | Transformer / attention fusion | 16 | 2021–2026 |
| 9 | Graph, interaction, social context | 8 | 2020–2026 |
| 10 | Multi-task intention, action, trajectory | 12 | 2018–2025 |
| 11 | Uncertainty-aware models | 5 | 2023–2026 |
| 12 | Generative, diffusion, synthetic data | 3 | 2024–2026 |
| 13 | Vision-language and LLM approaches | 14 | 2023–2026 |
| 14 | Explainable models | 5 | 2023–2024 |
| 15 | Novel approaches (JEPA world models, MoE planning, wearables) | 4 | 2022–2026 |

---

## A. Paper reimplementations on JAAD

Sources: [Final.md](Siddhesh/Final.md), [RESULTS.md](Siddhesh/docs/RESULTS.md), [VITPED.md](Siddhesh/docs/VITPED.md), [draft.tex](draft.tex) / [draft.pdf](draft.pdf).

### A.1 Setup

| Item | Value |
|---|---|
| Samples | 16 frames, last one 30–60 frames before the event, stride 3 |
| JAAD_beh | train 2134 windows / 194 pedestrians; validation 242 / 22; test 1881 / 171 |
| JAAD_all | train 8613 / 783; validation 1265 / 115; test 6732 / 612 |
| Pose | ViTPose-B on annotated boxes (17 COCO joints + neck + pelvis); papers used AlphaPose or OpenPose |
| Compute | Kaggle 2×T4, local RTX 3050, Colab T4 |

Two training protocols were used. **Paper protocol:** official train split with the paper's settings, 3–5 seeds. **CV protocol:** train and validation pooled, 5 folds grouped by video, fixed epoch budget, no checkpoint selection, test never used for choices. CV was added because the 22-pedestrian validation set made epoch selection unreliable (validation AUC jumped between 0.47 and 0.88 from one epoch to the next).

### A.2 Headline test AUC

| Model | JAAD_beh | JAAD_all |
|---|---|---|
| GTransPDM, CV ensemble | **0.722** | **0.909** |
| GTransPDM, paper protocol | 0.703 | 0.892 |
| Pedestrian Graph+, regularised default | 0.720 | not run |
| Pedestrian Graph+, authors' recipe | 0.693 | not run |
| Pedestrian Graph+, tuned | 0.671 | paused |
| VIT-Ped, best variant | 0.546 | 0.849 |
| ACIT | not run | not run |

AUC differences below about 0.04–0.05 are not distinguishable on this test set.

### A.3 GTransPDM (IEEE SPL 2025, arXiv 2409.20223)

**Method.** Skeleton (20 keypoints) through 4 graph-convolution layers; a positional decoupling module (offsets to reference lines, area-ratio depth cue, displacement, velocity); ego motion; a 4-layer transformer.

**Built from** the paper text (no public code). Parameters 245,690 (paper: 0.23 M); without the skeleton encoder 132,692 (paper: 0.13 M).

| JAAD_all | Acc | Bench AUC | F1 | Precision | Recall | AUC |
|---|---|---|---|---|---|---|
| Paper | 0.874 | 0.782 | 0.640 | 0.641 | 0.639 | not reported |
| Ours, paper protocol (5 seeds) | 0.858 | 0.782 | 0.621 | 0.582 | 0.666 | 0.892 |
| Ours, CV (3 seeds) | 0.874 | 0.791 | 0.648 | 0.635 | 0.662 | 0.909 |

| JAAD_beh (not in the paper) | Acc | Bench AUC | F1 | Precision | Recall | AUC |
|---|---|---|---|---|---|---|
| Paper protocol | 0.676 | 0.598 | 0.778 | 0.681 | 0.909 | 0.703 |
| CV | 0.672 | 0.585 | 0.780 | 0.672 | 0.929 | 0.722 |

**Choices the paper leaves open** (benchmark AUC / F1 on JAAD_all, 3 seeds): corrected default with input BatchNorm 0.763 / 0.602; **no input BatchNorm 0.781 / 0.626 (kept)**; feed-forward width 256, 0.768 / 0.606; perpendicular reference point 0.763 / 0.602; one-hot ego state 0.769 / 0.608; learned positional encoding 0.771 / 0.613; head dropout 0.1, 0.764 / 0.603.

### A.4 Pedestrian Graph+ (IEEE T-ITS 2022)

**Method.** Adaptive graph convolution over the skeleton plus temporal convolution, gated by an image crop branch and an ego-speed branch; about 70 k parameters. Built from the authors' code (the paper was not accessible).

**Search.** 120 Optuna trials by 5-fold CV, top 8 re-scored with fresh seeds. Winner: box-relative pose with keypoint velocity, no side branch, 2 graph stages. Adding an image branch lowered CV AUC (0.814 vs 0.825).

| Model (JAAD_beh) | Out-of-fold AUC | Test AUC [95% CI] |
|---|---|---|
| Released recipe | 0.600 | 0.693 [0.618, 0.760] |
| Regularised default | 0.690 | 0.720 [0.652, 0.784] |
| Tuned | 0.779 | 0.671 [0.595, 0.745] |
| Top-3 ensemble | 0.771 | 0.666 [0.587, 0.739] |

- Box-relative pose and augmentation mattered in CV (absolute pose 0.637; no augmentation 0.746). EMA, label smoothing and test-time flipping did not.
- **Why CV did not transfer** is unexplained. Untested candidates: different test videos and class balance; adaptation of the search to 216 pooled pedestrians; test noise.
- **JAAD_all is paused:** 18 complete and 5 pruned trials; baselines 0.843 (released) and 0.896 (default) in CV; about 40 GPU hours remain.

### A.5 VIT-Ped (arXiv 2601.01989)

**Method.** A transformer over non-visual features (boxes, centres, pose, speed) plus separate video transformers over surround and whole-frame images. Sizes are unspecified in the paper, so many choices are guesses.

| Dataset | Variant | Acc | Bench AUC | AUC | F1 |
|---|---|---|---|---|---|
| JAAD_all | Ours 2 (non-visual) | 0.847 | 0.744 | 0.849 | 0.573 |
| JAAD_all | Ours 4 small | 0.851 | 0.741 | 0.839 | 0.573 |
| JAAD_all | Ours 4 large | 0.830 | 0.735 | 0.819 | 0.544 |
| JAAD_all | Ours 6 (boxes only) | 0.825 | 0.500 | 0.549 | 0.000 |
| JAAD_beh | Ours 2 | 0.507 | 0.472 | 0.472 | 0.594 |
| JAAD_beh | Ours 4 small | 0.560 | 0.494 | 0.480 | 0.682 |
| JAAD_beh | Ours 4 large | 0.629 | 0.524 | 0.546 | 0.760 |
| JAAD_beh | Ours 6 | 0.626 | 0.500 | 0.536 | 0.770 |

The paper reports AUC 0.73–0.81 on JAAD_all and 0.53–0.61 on JAAD_beh. "Ours 6" collapses to a constant output on both; a suspected cause (input scale about 0.01 against a positional encoding of amplitude 1) is untested.

### A.6 ACIT (arXiv 2511.20020): written, not run

Six inputs (crop, crop flow, segmentation, frame flow, speed, box) through a frozen Swin-V2-B, cross-modal attention and a temporal transformer. 5.20 M trainable parameters (paper: 5.15 M). Still needed: cache RAFT flow, SegFormer maps and Swin features, then train.

### A.7 VLFM (arXiv 2507.04141) and CLIP

A vision-language model sees 16 frames with the pedestrian boxed and is asked whether they will cross, with prompts built in levels and an automatic prompt search. Run with Qwen2.5-VL-3B in the smallest setting (24 validation and about 40 balanced test samples).

| Model | Setting | JAAD_all acc / AUC | JAAD_beh acc / AUC |
|---|---|---|---|
| Qwen2.5-VL-3B | Best searched prompt | 0.526 / 0.506 | 0.487 / 0.663 |
| Qwen2.5-VL-3B | Hand-written, with vehicle state | 0.605 / 0.578 | 0.744 / 0.747 |
| CLIP | Zero-shot | 0.575 / 0.565 | 0.600 / 0.522 |
| CLIP | Classifier + vehicle state | 0.775 / 0.857 | 0.525 / 0.582 |

- The searched prompts answered "Yes" to every sample.
- A first version had a labelling bug (every sample "not crossing"), since fixed.
- Not done: full search (365 validation samples, 40 iterations), Gemma 3, comparison with the paper's numbers.

### A.8 Team repository baseline plan

[Vidit.md](pedestrian_intent_prediction/Vidit.md) defines **Baseline A** (compact multimodal GRU, with PCPA as reference) and **Baseline B** (ACIT), meant as fair reference points for a later model with JEPA-style or decision-oriented objectives. I found no GRU baseline results in the documents read.

---

## B. Dense vs routed ViT

Sources: [specification](Siddhesh/docs/idea.md), [results](Siddhesh/docs/RESULTS.md).

### B.1 Idea

Two models identical except for how attention heads are combined in the later layers.

- **Dense:** every head contributes equally for every sample.
- **Routed:** a router reads an early representation and assigns each sample a weight per head.
  - **B-soft:** all heads active, reweighted.
  - **B-sparse:** only the top-k heads; the only variant that truly routes.
  - **FiLM control:** unconstrained scaling, to separate "selection" from "conditioning".

The specification proves that B-soft with a zero router equals the dense model, and that B-soft is a restricted form of FiLM.

**Setup.** ViT-S/16 per frame, 2-layer temporal transformer, box branch; 24.16 M parameters; blocks 7–12 routed; 3 seeds × 5 folds; recipe chosen on out-of-fold AUC (first 6 blocks frozen).

### B.2 Results (JAAD_beh)

| Variant | Out-of-fold AUC | Test AUC [95% CI] | Difference vs dense |
|---|---|---|---|
| Dense | 0.644 | 0.674 [0.600, 0.751] | — |
| B-soft | 0.650 | 0.694 [0.624, 0.767] | +0.003 [−0.022, +0.028] |
| B-sparse | 0.625 | 0.634 [0.557, 0.717] | −0.039 [−0.097, +0.014] |
| FiLM | 0.612 | 0.644 [0.563, 0.729] | −0.039 [−0.095, +0.015] |

| Hypothesis | Result |
|---|---|
| H1 routing helps | Not supported |
| H2 routing not collapsed | Collapsed (routing entropy share 0.002 soft, 0.001 sparse) |
| H3 routes track context | Beyond the null in 90% / 68% of cells, but with H2 failed this probably reflects scene appearance |
| H4 swapping routes has context-specific effects | Not supported |
| H5 selection drives specialisation | Nominally lower gradient entropy, but should not be read as support |

- A box-only control scores 0.498 out-of-fold and 0.616 on test.
- Round 1 (single split) was discarded as a basis: the dense model peaked at epoch 1 and memorised the training set by epoch 4.
- Suggested if pursued: give the router an informative input (box size, ego state) or a stronger anti-collapse objective.

---

## C. Reading the Driver (RP)

Sources: [idea](<RP/idea (4).md>), [pilot plan](RP/pilot.md), [v1 memo](RP/pilot_v1_outputs/gate_failure_memo.md), [OBD report](RP/pilot_v2/obd_resolution_report.md), [v2 deviations](RP/pilot_v2/deviations.md).

### C.1 Idea

In logged data the human driver reacts to the pedestrian before the pedestrian acts. A model that sees ego speed partly predicts the **driver**. Every sample is therefore aligned to the driver's deceleration onset *t_r*.

**Primary question:** how much does prediction depend on vehicle behaviour observed after the driver's response begins, once confounds are controlled?

### C.2 Planned design

- **Onset:** first time deceleration exceeds 0.7 m/s² for at least 0.3 s; threshold sweeps; red-light and lead-vehicle brakings excluded.
- **Attribution:** two annotators classify each onset as pedestrian-responsive, other cause, or ambiguous.
- **Pre-reaction split:** cut reacting tracks 0.2 s before the onset.
- **Controls:** time-to-event matching; phase-matched negatives; box height, occlusion, scene matching; placebo onsets (braking for lights) to separate "reads braking" from "reads the driver's judgement".
- **"Not less, earlier":** keep speed up to the onset and freeze it afterwards, in offline and causal online forms; controls include random truncation of matched length and copycat-problem fixes.
- **Anticipation gain:** how long before the driver's onset a model raises a sustained alarm at a fixed false-alarm rate.
- **Driver-as-teacher (conditional):** time-to-onset as a training-only target.
- **Transfer (exploratory):** PIE to IDD-PeD and JAAD.

**Experiments and cost:** E0 feasibility gates (CPU), E1 diagnosis, E2 speed variants, E3 anticipation and teacher, E4 transfer; estimated 40–50 GPU hours.

**Kill rules** included: if truncated speed does no better than random truncation, the onset-specific claim fails; if post-onset signals add nothing beyond track phase, stop or pivot.

**Follow-ups:** plan-conditioned crossing prediction; the same leak in motion forecasting.

### C.3 Pilot v1 results

| Gate | Question | Result | Key values |
|---|---|---|---|
| G0 | Are windows contaminated? | **Pass** | 16.5% of crossing windows end after onset (threshold 10%); 28.6% of non-crossing |
| G1 | Enough valid onsets? | **Fail** | Coverage 17.8% of test crossing tracks (27.0% all splits); needed 30%. No human timing labels |
| G2 | Signal beyond confounds? | **Fail** | Base AUC 1.000, full 0.999, difference −0.001 [−0.005, 0.000]; 1,149 windows, 222 tracks |
| G3 | Enough power? | **Fail** | Minimum detectable effect undefined |
| G4 | Step at onset? | **Fail** | Pedestrian vs placebo onset: speed-only 0.135 vs −0.091; box-only −0.048 vs −0.109; box+speed 0.009 vs −0.115 |

All results are provisional, using detector-defined onsets with no human attribution. Feature extraction was skipped.

### C.4 Pilot v2: timing study

| Signal | Effective update rate |
|---|---|
| OBD speed | **1.64 Hz** (about 0.6 s resolution) |
| GPS speed | 12.59 Hz (2 of 53 videos below 10 Hz) |
| Accelerometer axes | about 12.3–12.5 Hz |

- First lag measurement (optical flow, 10 braking clips): correlation peaks about 0.25 and very broad, so lag was unmeasurable. The pre-committed rule could not be applied, and work stopped for a decision.
- Stronger instrument (road-plane homography, 30 clips): only 20% of clips reached r ≥ 0.8 (needed 80%); peak-lag interval 10 frames wide (needed ≤ 7). **Failed.**
- Pre-committed fallback: GPS is the provisional onset source with no shift, to be judged by human timing labels.
- Other registered changes: phase-matched negatives because track length encodes the label (median standard window sits 44 frames from track end for non-crossers, 326 for crossers); a separability probe (AUC must be ≤ 0.75); 5-fold cross-validation.

### C.5 Where it stands

The [annotation package](RP/pilot_v2/annotation_package/README.md) (onset attribution and timing clips) needs **two independent human annotators**. I found no v2 gate result.

---

## D. LIA-JEPA

Sources: [idea](Satoru_Gojo/idea.md), [experiment design](Satoru_Gojo/experiment_design.md), [architecture and results](Satoru_Gojo/LIA_JEPA_ARCHITECTURE_AND_RESULTS.md).

### D.1 Idea

*"Intent is what the driver can't explain."* A latent world model of the pedestrian:

- a frozen video encoder (V-JEPA 2.1) embeds pedestrian-centred, background-stabilised clips;
- a predictor forecasts future latents given the **ego plan** and a discrete **response type** z;
- the intent posterior q(z | past) **never sees ego data**;
- crossing probability is read from the predicted futures; the difference between "yield" and "maintain" plans gives a per-pedestrian **yield sensitivity**.

Version 2, after a novelty check, changed z from outcome modes to response policies, conditioned the predictor jointly on type and plan, and added plan dropout. It dropped "crossing/non-crossing modes" and "plan-conditioned prediction" as claims because close precedents exist.

**Stated caveat:** explaining-away is not identified in general, because logged ego actions are still confounded by intent.

### D.2 Hypotheses

H1 imagination helps; H2 label efficiency; H3 leakage resistance; H4 explaining away; H5 counterfactual validity; H6 intent emerges without labels; H7 generalisation; H8 surprise marks intent change; H9 types differ in plan sensitivity.

### D.3 What was built for the pilot

A reduced version: 4 response types, 12.7 M trainable parameters, past of 2 segments, horizon of 4 (about 1.1 s), self-supervised stage on all tracks, then a linear crossing readout. Variants without joint conditioning, without types (K=1) and without ego input. PIE: 89,632 segments; test 3,072 windows over 512 pedestrians. 3 seeds, Kaggle 2×T4.

### D.4 Gates

| Gate | Result | Key number | Required |
|---|---|---|---|
| G1 world model learns | **Fail** | Error 0.79–0.83 of copy-last; walking-probe gain +0.002 [−0.004, +0.007] | ≥ 5% error reduction and +0.03 probe gain |
| G2 imagination helps | **Fail** | +0.022 [+0.005, +0.040] at 10% labels | ≥ +0.03 |
| G3 intent emerges | **Fail** | Modes 0.50–0.55 vs kNN 0.76 | ≥ 0.65 or 0.70 and beat kNN |
| G4 ego channel | **Fail** | No better than the no-ego model | Plan must be used more than without it |
| G5 response types | Pass, borderline | Spread 0.0030 vs null 0.0029 | Above null |

### D.5 Crossing AUC

| Model | 100% labels | Phase-matched | 10% labels | Phase-matched |
|---|---|---|---|---|
| LIA-κ (fine-tuned) | 0.9425 | 0.374 | 0.9305 | 0.489 |
| LIA-κ | 0.9421 | 0.374 | 0.9298 | 0.488 |
| LIA without intent modes | 0.9405 | 0.373 | 0.9304 | 0.510 |
| Linear probe on frozen features | 0.9420 | 0.534 | 0.9069 | 0.607 |
| Supervised head | 0.9322 | 0.457 | 0.9081 | 0.664 |
| Supervised head + speed | 0.9318 | 0.442 | 0.9129 | 0.632 |
| Re-implemented mode-aware CVAE | 0.9172 | 0.430 | 0.5996 | 0.472 |

### D.6 Debugging pass and reading

- One debugging pass found no implementation fault. Selecting the best of four modes with hindsight accounted for 5–9 points of the apparent gain; the single-mode model beat the four-mode model's own pick.
- Counterfactuals pointed the expected way for 90.6% of pedestrians, but the median difference was only 0.010 and the plan was not used more than in the no-ego model.
- **Works:** frozen features are very informative; short-range latent dynamics are learned.
- **Does not:** predicted futures add nothing about future walking; intent modes are empty; the ego channel does almost nothing.
- **Limits:** PIE only, no context clip, imprecise GPS timing, re-implemented baselines. A smoothing comparison on the exact gated models was not completed.

### D.7 Engineering lessons

- A no-gradient pass inside a mixed-precision region cached weight casts and silently stopped the predictor learning.
- Zero-initialised conditioning made all modes identical, so winner-take-all labels were noise.
- Predicting a residual over "copy the present" makes the world-model gate meaningful.

---

## E. RF-JEPA

Sources: [idea](Sukuna/idea.md), [results](Sukuna/pilot_results/RESULTS.md), [decision](Sukuna/pilot_results/decision_pilot.md), [runs and architectures](Sukuna/RUNS_AND_ARCHITECTURES.md).

### E.1 Idea

World models usually split change into **controllable** (caused by my action) and **uncontrollable** (independent of it). Other agents are a third kind, **reactive**: they choose, and their choice depends on what I do.

RF-JEPA gives each agent:

1. a **latent action** inferred by inverse dynamics, quantised to 64 codes;
2. a **response policy** conditioned on my planned actions, mixing an exogenous and a reactive head through a gate;
3. an unsupervised **reactivity score**: how much the agent's action distribution changes when my plan changes.

Planning rolls out candidate ego actions with sampled agent responses. Unlike CF-JEPA, there is deliberately no adversary removing ego information from the agent codes.

### E.2 Hypotheses

H1 reactive agents break current world models; H2 RF-JEPA fixes it, including against the trivial fix of giving the baseline the action; H3 per-agent factorisation is needed; H4 reactivity is recoverable without labels; H5 recovery depends on exploration noise; H6 calibrated stochastic responses; H7 planning benefit; H8 transfer to driving video.

### E.3 Pilot setup

Simulator with an agent and 6 entities (random walker, follower, avoider, probabilistic yielder); 1,000 episodes × 200 steps per composition; 300 held-out states × 8 intervened plans with exact ground truth; 60 of 60 runs; 3 seeds; plus 6 PushT runs.

### E.4 Gates

| Gate | Result | Key number | Required |
|---|---|---|---|
| G1 problem exists | **Fail** | Reactive/other error 1.08 (LeWM), 1.41 (CF-JEPA) | ≥ 1.5 for both |
| G2 beats trivial fix | Pass | 0.77× reactive error | ≤ 0.80× |
| G3 per-agent matters | Pass | 0.53× vs shared-latent version | ≤ 0.85× |
| G4 reactivity without labels | **Fail** | AUROC 0.64 | ≥ 0.85 |
| G5 tracks exploration | **Fail** | Higher at zero noise | Lower by ≥ 0.10 at zero noise |
| G6 PushT no regression | **Fail** | Reference reproduced at 88% vs 96% | Within 5 points |

### E.5 Detail

**Error at 8 steps, pixels (mixed scenes)**

| Model | Reactive | Exogenous | Follower | Avoider | Yielder |
|---|---|---|---|---|---|
| RF-JEPA | 2.69 | 2.71 | 2.55 | 2.80 | 2.78 |
| CF-JEPA given the action | 3.48 | 2.99 | 1.65 | 3.09 | 6.29 |
| LeWM (token) | 2.99 | 2.77 | 1.45 | 2.92 | 5.01 |
| CF-JEPA (token) | 4.33 | 3.07 | 3.38 | 3.27 | 6.54 |
| RF shared latent | 5.65 | 3.89 | 6.19 | 3.82 | 6.93 |
| Oracle (true types) | 2.84 | 2.83 | 2.84 | 2.87 | 2.89 |

- **G2** comes entirely from yielders; RF-JEPA is worse on followers. The reactive-error difference is +0.79 px [+0.51, +1.09] in RF-JEPA's favour. The yielder metric penalises any deterministic model, so this shows the value of sampling more than of factorisation.
- **G3** may reflect a capacity handicap: the gap is as large on ordinary scenes (0.48) as on look-alike ones.
- **G4** per seed: 0.34, 0.77, 0.80. A gradient-norm baseline is no worse (0.62).
- **G5** AUROC at noise 0 / 0.1 / 0.3 / 1.0: 0.81 / 0.74 / 0.64 / 0.74. The sweep is confounded by dataset size and one bad seed. Leakage probe was clean.
- **G6** trained models both reached 36% (difference 0.0 [−10.7, +10.0]); not a valid comparison under the plan.

**G1 caveat.** Baselines were token-level adaptations with ground-truth entity positions. A re-test of the published global-latent forms with 5× longer training left them at 18.8 px on a position probe (limit set in advance: 6 px), so G1 is unanswered for them.

**Problems fixed before gating:** avoiders ignored the agent; replay was inexact; token models lost position; the official PushT checkpoint silently loaded as a random encoder.

### E2. Responsiveness vs stochasticity diagnostic

[Plan](Sukuna/diagnostic/EXPERIMENT_PLAN.md), [results](Sukuna/diagnostic/RESULTS.md), [decision](Sukuna/diagnostic/DECISION.md).

**Question:** do existing world models confuse "responds to me" with "is random"?

**Design:** six entity categories crossing responsiveness and randomness (predictable walker, random walker, deterministic and stochastic follower, deterministic and stochastic yielder); simulator check passed.

**Verdict: INCONCLUSIVE.**

| Finding | Strength | Caveat |
|---|---|---|
| RF-JEPA's predicted spread does not track true randomness (AUROC 0.50) | Robust across seeds | One implementation, short training |
| Randomness reduces recovered follower response by 4–6% | Small | Far below the 25% threshold |
| More exploration cuts one baseline's response error by 42% | Strong | Formal criterion narrowly failed; confounded with action distribution |
| RF-JEPA is no better than baselines on paired response error | Consistent | One environment |
| RF-JEPA has the lowest false response on non-reactive entities | Consistent | It also recovers less real response |

Plan selection was near random for every model. Possible cheap follow-ups: whether the flat uncertainty is a training-length problem, and whether the exploration effect survives matched action distributions.

---

## F. ICE-PRISM

Sources: [idea](ICE/idea.md), [pilot plan](ICE/pilot.md), [results](ICE/pilot_results/RESULTS.md), [decision](ICE/pilot_results/decision_pilot.md), [audit](ICE/pilot_results/GATE0_AUDIT.md), [event handbook](ICE/pilot_results/EVENT_HANDBOOK.md), [intervention spec](ICE/pilot_results/INTERVENTION_SPEC.md), [v2 plan](ICE/next_steps_v2.md).

### F.1 Idea

A pedestrian's likely decision may depend on how they **would** respond to vehicle behaviours that did not happen.

- Three latent factors: physical motion, behavioural stage (waiting, assessing, preparing, initiating, crossing, aborting) and pedestrian–vehicle interaction.
- An action-conditioned predictor rolls out stage probabilities under several vehicle profiles.
- The differences between profiles form a **response signature** used for intention estimation.
- A paired **response loss** supervises those differences using randomised trials.

**Stated limitation from the start:** the signature is computed from the model's own predictions, so it adds no information; any benefit must come from inductive bias or the response loss.

### F.2 Hypotheses

Event prediction helps; action conditioning helps; the signature and its loss add value (central); randomised interventions generalise to unseen profiles; a JEPA objective helps.

### F.3 Gate 0: audit

Not passed. PIE and JAAD lack event labels and participant IDs; no open trial-level controlled-yielding dataset was confirmed; no ethics approval exists. Leads (unverified): Tian et al. 2023 and 2025 simulator data; Kalantari et al. distributed simulator data.

### F.4 Gate 1: observational (proxy event labels)

| Dataset | Direct classifier AUC | Event model AUC | Event model NLL | Markov baseline NLL |
|---|---|---|---|---|
| PIE | 0.762 | 0.760 | 0.490 | **0.469** |
| JAAD | 0.676 | 0.629 | 1.148 | **1.013** |

- Event models do not beat a Markov baseline; rare transition states are never predicted on PIE.
- On PIE only, event structure added signal over the ego-and-context model (+0.017 [+0.005, +0.029]), but not over the plain classifier.

### F.5 Gate 1b: synthetic ground truth

Simulated gap-acceptance pedestrians; six vehicle profiles with one interpolation and one extrapolation level held out. Contrast recovery: r = 0.72 (training levels), 0.69 (interpolation), 0.80 (extrapolation).

| Model (30 participants) | Held-out NLL | Crossing AUC |
|---|---|---|
| Direct classifier | — | 0.728 |
| No vehicle conditioning | 1.156 | 0.742 |
| Action-conditioned | 0.911 | 0.861 |
| + signature | 0.903 | 0.862 |
| + signature + response loss | 0.905 | 0.860 |
| Simple gap-acceptance GLM | — | **0.871** |

Across 20–120 participants the signature's gain shrank to zero. The response loss was verified to be active.

### F.6 Why the null is weaker than it looks (from the v2 plan)

- The signature model was mathematically equivalent to its baseline.
- The signature could barely affect the primary endpoint.
- Individual sensitivity to braking was unidentifiable from the observed history.
- The "yield" profile was not qualitatively distinct within the 2 s horizon.

**v2 (proposed, not started):** an oracle ladder to find which information would help; simulator worlds with identifiable individual differences (longer horizon, reaction delay); per-participant context trials, with no-context negative controls; GLM and Markov competitors.

**Needs from you:** a decision on a VR study, ethics approval, double annotation, contact with dataset authors. The pilot's recommendation: do not build the full architecture.

---

## G. Crossing Before Passing

Sources: [idea](Final/idea.md), [experimental setup](Final/experimental_setup.md), [pilot plan](Final/pilot.md), [consolidated results](Final/pilot/pilot_results.md), [deviations](Final/pilot/deviations.md).

### G.1 Idea

A PIE "non-crosser" means "had not crossed when the track ended", and the track usually ends because the car drove past. The binary label records **which happened first: crossing or passing**.

Model two hazards in 0.2 s steps:

- **cross:** crossing onset;
- **pass:** the interaction ends without crossing;
- other track endings are **censored**.

The benchmark quantity is then the cumulative incidence of crossing before passing. The claim to test: much of what binary models learn, including the ego-speed shortcut, is really the pass hazard. The method itself (discrete-time competing risks, landmarking) is standard; the novelty is the application.

**Not identifiable:** what a pedestrian would do if the car never passed. Results are predictive, not causal.

### G.2 Annotation audit

| PIE | Crossers | Non-crossers | Irrelevant |
|---|---|---|---|
| Tracks | 519 | 855 | 468 |
| End at image border | 91% | **98.4%** | 96% |
| Median ego speed at track end (km/h) | 2.0 | **22.9** | 13.7 |
| Ego above 5 km/h at end | 35.5% | **94.5%** | 83.1% |

In JAAD's extra pedestrians, 45.7% exit at a border and 54.3% are censored (38.0% clip end, plus occlusion and interior disappearance).

### G.3 Hypotheses

H1 exposure explains binary scores; H2 competing risks is a better formulation; H3 ego speed belongs to "pass"; H4 censoring biases JAAD; H5 horizon consistency; H6 advantage in pre-movement moments; H7 better transfer. H5–H7 were not tested.

### G.4 Label-type check (G0)

Rated by an AI model from image montages, **not by a human**.

| Rule | Agreement | κ |
|---|---|---|
| Original (border exit with ego > 5 km/h; "irrelevant" = pass) | 65.4% | 0.31 |
| Repaired, on the tracks it was derived from | 92.3% | 0.84 |
| Repaired, fresh PIE sample (n = 30) | 90.0% | 0.80 |

Repair: border exit = pass for every non-crossing track, no speed condition, "irrelevant" typed by the same rule. The pass is exactly at the thresholds. A blind kit of 80 tracks for a human rater is built but unlabelled.

### G.5 Pilot gates

Annotation features only; logistic and GRU encoders; four heads (window binary, landmark binary, censoring-aware, competing risks).

| Gate | Original typing | Repaired typing | Outcome |
|---|---|---|---|
| G1 exposure-only AUC on windows | 0.871 | 0.871 [0.840, 0.901] | **Pass** |
| G1 drop from windows to landmarks | 0.284 | 0.283 [0.249, 0.317] | **Pass** |
| G2 competing risks minus window model (need ≥ −0.02) | −0.202 | −0.118 [−0.158, −0.084] | **Fail** |
| G2 gain over landmark model | 0.002 | 0.031 [0.014, 0.049] | Passes after repair |
| G3 adding ego, crossing-hazard concordance | −0.039 | −0.018 [−0.032, −0.004] | **Fail** (ego hurts) |
| G4 JAAD censoring effect (need ≥ 3 points) | 0.80 | 0.81 [0.64, 1.00] | **Fail** |

The G2 improvement is mostly one previously unstable seed no longer failing, not the typing.

### G.6 Phase-matched control (a correction)

- An early figure of 0.475 was a **train/test mismatch and is withdrawn**.
- The temporal-validity reference was reproduced to four decimals from its released arrays.
- With matched training and testing: exposure features 0.863, box 0.884, box+ego 0.858 (stratified by frames-to-end: 0.840, 0.864, 0.826).
- So frames-to-end sampling alone does **not** explain the high benchmark AUC.
- A model trained under one sampling scheme scores 0.48–0.59 under the other.

### G.7 Five-seed trade-off study

Positives are "crosses within 2 s". **S1:** vs passes, both 1–2 s out. **S2:** vs passes within 2 s. **S3:** vs no outcome within 2 s. **S4:** vs everything else.

| Model (all features) | Own windows | S1 | S2 | S3 | S4 |
|---|---|---|---|---|---|
| Binary, window-trained | 0.879 | 0.908 | 0.922 | **0.459** | 0.523 |
| Binary, landmark-trained (4 s) | 0.694 | 0.709 | 0.784 | 0.724 | 0.732 |
| Binary, landmark-trained (2 s) | 0.680 | 0.691 | 0.764 | 0.744 | 0.746 |
| Competing risks | 0.707 | 0.641 | 0.741 | 0.753 | 0.752 |

**By feature group (window-trained)**

| Features | Own windows | S1 | S3 |
|---|---|---|---|
| Ego speed and acceleration | 0.825 | 0.839 | 0.548 |
| Box height and growth | 0.881 | 0.922 | 0.446 |
| Box position and velocity | 0.923 | 0.949 | 0.603 |

**Why it fails on S3**

| Cell (S3 controls) | Controls scoring above the median positive |
|---|---|
| Slow ego, small box | 98.3% |
| Slow ego, larger box | 79.6% |
| Faster ego, small box | 23.4% |
| Faster ego, larger box | 19.1% |

Score vs ego speed: rank correlation −0.68 among controls. The interpretation "slow ego means about to cross" is a hypothesis, not tested.

**Gate A (frozen in advance): failed.**

| Half | Result |
|---|---|
| Window model: S1 − S3 | 0.448 [0.414, 0.480], confirmed |
| Landmark model: S3 − S1 | 0.015 [−0.010, 0.040], **not** confirmed |

The mirror pattern does appear for competing risks (0.112 [0.085, 0.141]) and the 2 s landmark model (0.052 [0.025, 0.079]), but those were not the registered test. The architecture phase was therefore not run, and the decision branch is **(iv) stop**. Gate A should not be redefined and re-run on the same test set.

### G.8 Published models on the same subsets (unfinished)

The question "do published window-trained models also collapse on S3?" is **unanswered**.

| Model | State on 3 December |
|---|---|
| PIEPredict intention model | Ported to PyTorch; matches an independent NumPy version, but not checked against original Keras. All set03 videos downloaded. Features extracted on CPU for **14 of 19** videos; stopped when the session ended. Must first reproduce its published own-window score (reference value still to be verified) before S1–S4 counts |
| Yao et al. | Not run: needs traffic-object features from the authors' data pipeline |
| Pedestrian Graph+ | Not reproducible on set03: keypoint pipeline not released |
| Yang et al. 2022 | Not attempted |

The [older report](Final/pilot/results_P9_external_models.md) still says "blocked"; it predates the download and port.

### G.9 Limits

Training and validation sets differ from the official PIE split (see [section 2](#2-shared-background)); annotation features only (no pixels in the trained models); small GRUs; one test set; the typing check has no human rater; the repair was designed after seeing the first sample.

---

## 12. Open items

| Item | Project | Needs |
|---|---|---|
| Label the blind kit (`Final/pilot/p0b_human_blind.csv`), then run `code/p0b_human_scoring.py` | G | A human rater who does not open the key file |
| Finish 5 videos of extraction, score PIEPredict, check reproduction | G | A few CPU hours |
| Decide whether to port Yao et al. | G | Your decision |
| Annotate onsets and timing | C | Two human annotators |
| VR study, ethics, event double-annotation | F | You and collaborators |
| Train ACIT; full VLFM search; finish Pedestrian Graph+ on JAAD_all | A | GPU time (about 40 hours for the last) |
| Test why tuning did not transfer; test the VIT-Ped collapse cause | A | GPU time |
| Push VIT-Ped and the final GTransPDM run to the `Siddhesh` branch | A | Git push |
| Update the external-models report | G | After scoring |
| Correct the "official split" wording in G's reports, and decide whether to re-run on the official split | G | Your decision |

## 13. Possible directions

These are suggestions, not tested.

- **Measurement paper from G:** label audit, S1–S4 breakdown, landmark protocol. Any revised claim needs a fresh test split.
- **Finish the published-model scoring first:** if those models also fail on S3, the measurement claim is much stronger.
- **Combine C and G:** both concern what ego behaviour reveals about the label.
- **Reuse D's finding:** phase-matched evaluation as a standard report for any new model.
- **Do not revive D, E or F as specified;** each failed its own pre-set test.

## 14. How much to trust this

- Pilots are small: mostly 3 seeds, one test split, wide intervals.
- Several reimplementations rest on guessed details where papers are silent.
- Numbers were copied from existing reports, not recomputed from raw outputs.
- Some long source files were read only in part, including the literature map and some experimental-setup files.
