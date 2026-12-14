# Freeze addendum: InternVL3-2B (cross-family replication)

**Status: FROZEN on val. Committed before any InternVL test score is opened** (brief Stage 1; IV-05). `internvl/frozen_2B.json` sha256 `9469fa983592e230dccd821730af2730e0bc91349ccba6c74b7dca2e35574702`; the analysis-format file `internvl/study_2b/frozen.json` sha256 `bed3b9738935c9a2ea3bbf51fc0fcfeda84458ce34d30c86eaeba098041d118b`.

Test passes that need no frozen choice already ran before this commit (IV-05: all candidate views are scored, so nothing this addendum decides could be fitted to them). None of their scores has been opened. R4(a) on test, JAAD train perception and JAAD R4 are built from this file and run only after the commit.

## 1. What is frozen

| Field | Value |
|---|---|
| Model | `OpenGVLab/InternVL3-2B` @ `899155015275a9b7338c7f4677e19c784e0e5a21`, `trust_remote_code=True` |
| Preprocessing | Frozen 672×378 render with the red box; person/scene crops from the frozen crop files; each frame resized to 448×448 (bicubic, ImageNet normalisation), one tile, no thumbnail; 16 frames as `Frame1: <image>` … `Frame16: <image>`; 256 visual tokens per frame, 4,096 per pass (IV-01) |
| Answer tokens | Yes = 9454, No = 2753; s = log P(Yes) − log P(No), mean over both answer orders |
| Precision | fp16, fp32 final norm and lm_head (D14); D12 fp32 retry (0 retries on val) |
| **Best view** walking / looking / crosswalk / signal / intersection | **person / person / full / full / full** (same as Qwen-7B; Qwen-3B differs only in signal: scene) |
| Tercile edges (px) | 89.91, 132.35 (model-independent, identical to Qwen) |
| G threshold `t_balacc` | 0.1827 (model-independent, identical) |
| U30 fraction | 0.30 (identical) |
| Combiner R2_sp1 (coef on logit G, s; intercept) | 0.980, 1.803; 1.921 |
| Combiner R4_sp1 | 0.955, 0.525; 0.606 |
| Combiner C1 | 0.933, −0.179; −0.173 |
| Perceived-control rule | 2 if p_signal > 0.5, else 1 if p_crosswalk > 0.5, else 0 (identical) |

**Everything else stays as frozen for Qwen:** prompts, job texts, cue definitions, both answer orders, the speed sentence (C1) and no-speed (C2), the 3-level control rule as primary, the G and R1 models (fitted on train), the combiner form, the U30 cut-off, estimands, slices, outcome rules, and the analysis code `seeing_or_reasoning/src/analysis.py` at `48b16c8` (sha256 prefix `c5abcf19`, unchanged).

**How it was produced** (as S7-24 for Qwen-7B): unchanged `stageD.py perception` → `stageC.py` → `stageD.py final` → `analysis.py freeze`, run on `internvl/study_2b/`, a copy of the model-independent study inputs. In that copy only, C1/C2 of `stageB_val_predictions.csv` are this model's val R0 scores (mean over both orders) and the pilot-only C3–C6 and BLR are blank. The VCR0 run holds R2 and R0 rows together, so it was split into `scores_*_R2.parquet` (stageC input) and `scores_*_R0.parquet` (freeze input). Script: `internvl/setup_study.py`.

## 2. Val runs behind the freeze (12–13 Dec 2026)

| Run | Account | Passes | NaN | fp32 retries | Determinism max \|Δs\| | GPU-h |
|---|---|---|---|---|---|---|
| I2_VD3 (perception, all views) | siddheshnadkarni | 4,780 / 4,780 | 0 | 0 | 0 | — |
| I2_VCR0 (R2 + flips, R0 C1/C2) | siddheshnadkarni | 6,692 / 6,692 | 0 | 0 | 0 | — |
| I2_VR4 (R4(a), frozen views) | siddheshnadkarni | 956 / 956 | 0 | 0 | 0 | 0.05 |

Every run is complete, with exit 0 and no time-guard stop. The val data on each account is verified against the reference build (IV-04).

## 3. Val observations (recorded, not acted on)

- **R0 (end-to-end video) ranks well below chance on val:** C1 0.298, C2 0.333 (Qwen-3B 0.599, Qwen-7B 0.628). The model's video answer is inversely related to crossing on val.
- **Looking is almost never answered yes:** 1 % (person) and 0 % (full) against a prevalence of 18 %. The ranking is still informative (AUC 0.834 on person).
- **R4(a) is never yes on val:** 0 % of tracks with speed on or off (0.1 % of passes). Its ranking gives AUC 0.578.
- **Perceived control vs annotation** (rows true, columns perceived): 0 → (70, 1, 12); 1 → (3, 2, 0); 2 → (25, 1, 125). Level 1 is almost never perceived.
- **Signal answer mass (the 2B low-mass note):** for signal/full the median Yes+No mass is 0.924, minimum 0.497, and 0.2 % of passes fall below 0.5; for signal/scene median 0.986, minimum 0.729. Every other cue/view, R2, R0 and R4 has mass ≥ 0.98 (median 1.000). This is milder than Qwen-7B's signal mass issue (S7-23: 41 % below 0.5 for signal/full). Reported, with no prompt change.

## 4. Val results (descriptive; clip-bootstrap 95% CI; n = 239, 53 crossers, 11 clips)

| Score | InternVL3-2B val | Qwen-7B val | Qwen-3B val |
|---|---|---|---|
| G (geometry) | 0.908 | 0.908 | 0.908 |
| R0 = C1 (video + speed) | 0.298 [0.164, 0.384] | 0.628 | 0.599 |
| C2 (video, no speed) | 0.333 [0.184, 0.420] | — | — |
| R1-cues (oracle cues, LR) | 0.804 | 0.804 | 0.804 |
| R2, speed on | 0.752 [0.695, 0.806] | 0.767 | 0.761 |
| R2, speed off | 0.724 [0.651, 0.776] | 0.734 | 0.728 |
| R3 (perceived cues, R1 LR) | 0.595 [0.486, 0.658] | 0.617 | 0.498 |
| R4, speed on | 0.578 [0.497, 0.667] | 0.697 | 0.517 |
| R4, speed off | 0.550 [0.480, 0.648] | 0.579 | 0.509 |
| **P1 = R2_sp1 − R4_sp1** | **+0.174 [+0.087, +0.231]** | +0.070 | +0.244 |
| Oracle-to-VLM gap R1 − R2 (speed off) | +0.080 [−0.018, +0.150] | | |
| S1 = R1 − R3 | +0.209 [+0.140, +0.255] | | |
| R4 − R0 | +0.280 [+0.164, +0.446] | | |

| Cue / view | AUC vs oracle | yes-rate | prevalence |
|---|---|---|---|
| walking / person | 0.824 | 66% | 32% |
| walking / full | 0.593 | 83% | 32% |
| looking / person | 0.834 | 1% | 18% |
| looking / full | 0.548 | 0% | 18% |
| crosswalk / full | 0.872 | 28% | 64% |
| crosswalk / scene | 0.790 | 7% | 64% |
| signal / full | 0.866 | 57% | 63% |
| signal / scene | 0.860 | 45% | 63% |
| intersection / full | 0.865 | 78% | 68% |
| intersection / scene | 0.826 | 77% | 68% |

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
