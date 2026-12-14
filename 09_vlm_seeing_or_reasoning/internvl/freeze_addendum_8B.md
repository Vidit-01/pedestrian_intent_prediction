# Freeze addendum: InternVL3-8B (cross-family replication)

**Status: FROZEN on val. Committed before any InternVL test score is opened** (brief Stage 1; IV-05). `internvl/frozen_8B.json` sha256 `9fee1abfc3909a7de31d5b3f69d067f1afdc69b88ae23bb098b91964a17c0713`; the analysis-format file `internvl/study_8b/frozen.json` sha256 `80e4485a5ae72d0db9637c618a2de437889afae1dbc8005481c9c9896c0619af`.

Test passes that need no frozen choice already ran before this commit (IV-05: all candidate views are scored, so nothing this addendum decides could be fitted to them). None of their scores has been opened. R4(a) on test, JAAD train perception and JAAD R4 are built from this file and run only after the commit.

## 1. What is frozen

| Field | Value |
|---|---|
| Model | `OpenGVLab/InternVL3-8B` @ `853e3a797a661694b1b8ece0cb72dc2b23e3dac9`, `trust_remote_code=True` |
| Preprocessing | Frozen 672×378 render with the red box; person/scene crops from the frozen crop files; each frame resized to 448×448 (bicubic, ImageNet normalisation), one tile, no thumbnail; 16 frames as `Frame1: <image>` … `Frame16: <image>`; 256 visual tokens per frame, 4,096 per pass (IV-01) |
| Answer tokens | Yes = 9454, No = 2753; s = log P(Yes) − log P(No), mean over both answer orders |
| Precision | fp16, fp32 final norm and lm_head (D14); D12 fp32 retry (0 retries on val) |
| **Best view** walking / looking / crosswalk / signal / intersection | **person / person / full / full / full** (same as Qwen-7B; Qwen-3B differs only in signal: scene) |
| Tercile edges (px) | 89.91, 132.35 (model-independent, identical to Qwen) |
| G threshold `t_balacc` | 0.1827 (model-independent, identical) |
| U30 fraction | 0.30 (identical) |
| Combiner R2_sp1 (coef on logit G, s; intercept) | 0.919, 0.799; 0.745 |
| Combiner R4_sp1 | 0.938, 0.211; 0.244 |
| Combiner C1 | 0.984, 0.312; −0.119 |
| Perceived-control rule | 2 if p_signal > 0.5, else 1 if p_crosswalk > 0.5, else 0 (identical) |

**Everything else stays as frozen for Qwen:** prompts, job texts, cue definitions, both answer orders, the speed sentence (C1) and no-speed (C2), the 3-level control rule as primary, the G and R1 models (fitted on train), the combiner form, the U30 cut-off, estimands, slices, outcome rules, and the analysis code `seeing_or_reasoning/src/analysis.py` at `48b16c8` (sha256 prefix `c5abcf19`, unchanged).

**How it was produced** (as S7-24 for Qwen-7B): unchanged `stageD.py perception` → `stageC.py` → `stageD.py final` → `analysis.py freeze`, run on `internvl/study_8b/`, a copy of the model-independent study inputs. In that copy only, C1/C2 of `stageB_val_predictions.csv` are this model's val R0 scores (mean over both orders) and the pilot-only C3–C6 and BLR are blank. The VCR0 run holds R2 and R0 rows together, so it was split into `scores_*_R2.parquet` (stageC input) and `scores_*_R0.parquet` (freeze input). Script: `internvl/setup_study.py`.

## 2. Val runs behind the freeze (12–13 Dec 2026)

| Run | Account | Passes | NaN | fp32 retries | Determinism max \|Δs\| | GPU-h |
|---|---|---|---|---|---|---|
| I8_VD3 (perception, all views) | rushabh26 | 4,780 / 4,780 | 0 | 0 | 0 | 8.38 |
| I8_VCR0 (R2 + flips, R0 C1/C2) | rushabh26 | 6,692 / 6,692 | 0 | 0 | 0 | — |
| I8_VR4 (R4(a), frozen views) | rushabh26 | 956 / 956 | 0 | 0 | 0 | 0.12 |

Every run is complete, with exit 0 and no time-guard stop. The val data on each account is verified against the reference build (IV-04).

## 3. Val observations (recorded, not acted on)

- **R0 (end-to-end video) ranks below chance on val:** C1 0.452, C2 0.423 (Qwen-3B 0.599, Qwen-7B 0.628).
- **Looking is almost never answered yes:** 1 % (person) and 3 % (full) against a prevalence of 18 %. The ranking is still informative (AUC 0.793 on person).
- **R4(a) is almost never yes:** 4.2 % of tracks with speed on, 0 % with speed off (2.4 % of passes). Its ranking still gives AUC 0.661.
- **Perceived control vs annotation** (rows true, columns perceived): 0 → (70, 5, 8); 1 → (2, 3, 0); 2 → (20, 10, 121). Level 1 is almost never perceived.
- **Answer mass:** the Yes+No mass is at least 0.989 on every val pass (perception, R2, R0, R4); the signal-mass issue seen for Qwen-7B (S7-23) does not appear.

## 4. Val results (descriptive; clip-bootstrap 95% CI; n = 239, 53 crossers, 11 clips)

| Score | InternVL3-8B val | Qwen-7B val | Qwen-3B val |
|---|---|---|---|
| G (geometry) | 0.908 | 0.908 | 0.908 |
| R0 = C1 (video + speed) | 0.452 [0.264, 0.577] | 0.628 | 0.599 |
| C2 (video, no speed) | 0.423 [0.248, 0.551] | — | — |
| R1-cues (oracle cues, LR) | 0.804 | 0.804 | 0.804 |
| R2, speed on | 0.767 [0.717, 0.823] | 0.767 | 0.761 |
| R2, speed off | 0.682 [0.622, 0.740] | 0.734 | 0.728 |
| R3 (perceived cues, R1 LR) | 0.595 [0.462, 0.672] | 0.617 | 0.498 |
| R4, speed on | 0.661 [0.572, 0.775] | 0.697 | 0.517 |
| R4, speed off | 0.564 [0.466, 0.644] | 0.579 | 0.509 |
| **P1 = R2_sp1 − R4_sp1** | **+0.105 [+0.005, +0.178]** | +0.070 | +0.244 |
| Oracle-to-VLM gap R1 − R2 (speed off) | +0.122 [+0.015, +0.191] | | |
| S1 = R1 − R3 | +0.209 [+0.147, +0.255] | | |
| R4 − R0 | +0.210 [+0.050, +0.454] | | |

| Cue / view | AUC vs oracle | yes-rate | prevalence |
|---|---|---|---|
| walking / person | 0.855 | 55% | 32% |
| walking / full | 0.544 | 84% | 32% |
| looking / person | 0.793 | 1% | 18% |
| looking / full | 0.511 | 3% | 18% |
| crosswalk / full | 0.870 | 49% | 64% |
| crosswalk / scene | 0.818 | 25% | 64% |
| signal / full | 0.901 | 54% | 63% |
| signal / scene | 0.890 | 41% | 63% |
| intersection / full | 0.880 | 86% | 68% |
| intersection / scene | 0.844 | 79% | 68% |

None of these numbers was used to choose anything except what the frozen rules prescribe: the best view per cue (highest all-track val AUC) and the val-fitted combiners.

## 5. After the commit

- PIE test R4(a): `analysis.py perception --split test` on this study copy (2,776 text jobs).
- JAAD: train perception on the frozen views, then the tuned JAAD R4, as for Qwen-7B (S7-26 to S7-31).
- Then the frozen analysis (Stage 3) with the merged I8_TR0A1 + I8_TR0A1_top file for the 8B (IV-09).

## 6. What the results mean (from the brief)

| Pattern across 4 models | Paper reading |
|---|---|
| S1 > 0, walking the costliest cue, the small-pedestrian concentration, and "looking means crossing" all repeat in InternVL | The diagnosis is not Qwen-specific |
| InternVL shows a different costly cue or no perception cost | Report it; the diagnosis depends on the model, and the swap method is what reveals it |
| T1 − C0 > 0 in InternVL | The walking-statement response generalises across families |
| InternVL's yes/no answers are miscalibrated but its ranking is good (like Qwen-7B) | Supports the readout-failure story and motivates CBH for this family (follow-up) |
