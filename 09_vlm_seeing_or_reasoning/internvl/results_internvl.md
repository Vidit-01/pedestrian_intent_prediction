# InternVL3 replication: PIE test and JAAD, step by step

**Tag: frozen replication with a second model family (InternVL3-2B and InternVL3-8B).**
- **Models:**
  - InternVL3-8B, revision `853e3a79`, 2×T4.
  - InternVL3-2B, revision `89915501`, one T4 per worker.
  - Both use 448 px tiles, 256 image tokens per tile, and the `internvl2_5` chat template.
  - The score is s = log P(Yes) − log P(No), with Yes/No token ids 9454/2753, averaged over the YN and NY answer orders.
- **Freeze addenda:** `frozen_8B.json`, `frozen_2B.json` and `freeze_addendum_{8B,2B}.md` (commit `aceac79`). They were written from PIE val only, before any InternVL test score was opened (IV-10).
  - **Views:** chosen on each model's own val. Both models pick person / person / full / full / full, the same as Qwen-7B.
  - **Combiners:** refitted on val, as for Qwen-7B.
  - **Unchanged from Qwen:** prompts, cues, the control rule, the U30 cut-off, the analysis code (`seeing_or_reasoning/src/analysis.py`, sha `c5abcf19`, last changed in `48b16c8`) and the outcome rules.
- **Sources of every number:**
  - `study_{8b,2b}/analysis_test.{md,json}` (PIE test).
  - `jaad_ivl/{8b,2b}/results/results_jaad.json` (JAAD).
  - `addons/a1_result_*.json`, `addons/a2_result_*.json` and `addons/cross_model.{md,json}`.
  - All were run on 13 Dec 2026 (IV-12).
  - The frozen script writes the title "(Qwen2.5-VL-3B)" into `analysis_test.md`. That string is hard-coded; the content is InternVL.
- **Test set:** the same 694 tracks, 197 crossers and 19 clips as the Qwen studies.
- **Run health:** every run finished with 0 NaN, 0 retries and determinism 0.0 (§9).

In every table, **Q3B** and **Q7B** are the frozen Qwen results (RESULTS_OVERALL §7 and §19).

## 1. Step 1: Model-free references (unchanged)

G (geometry) = **0.931**, R1 (true cues, logistic) = **0.777** and R1-full = 0.952, as in every study.

## 2. Step 2: Can the model use correct cues? (R2)

| | I8 | I2 | Q7B | Q3B |
|---|---|---|---|---|
| **R2**, VLM + true cues, speed on | **0.768** [0.71, 0.81] | **0.734** [0.68, 0.78] | 0.782 | 0.680 |
| R2, speed off | 0.619 [0.57, 0.67] | 0.672 [0.62, 0.72] | 0.706 | 0.694 |
| **Gap R1 − R2** (speed off) | **+0.158 [+0.08, +0.24]** | **+0.105 [+0.04, +0.17]** | +0.071 [+0.00, +0.14] | +0.083 [+0.02, +0.15] |

**What it shows:**
- **Both InternVL models use the speed sentence, as Qwen-7B does.** Speed lifts R2 by +0.15 for the 8B and +0.06 for the 2B.
- **Without speed, the gap to the supervised model is the largest of the four models.** For the 8B it is about twice Qwen's: the model's own reading of what the five cues mean is further from PIE's than Qwen's is.

## 3. Step 3: Does the model use its own perceived cues? (R4, R3)

| | I8 | I2 | Q7B | Q3B |
|---|---|---|---|---|
| **R4**, VLM + own perceived cues, speed on | **0.775** [0.70, 0.83] | **0.572** [0.49, 0.64] | 0.742 | 0.577 |
| R4, speed off | 0.568 [0.51, 0.63] | 0.544 [0.47, 0.62] | 0.593 | 0.585 |
| **R3**, supervised model on perceived cues | **0.609** [0.54, 0.68] | **0.614** [0.54, 0.68] | 0.686 | 0.614 |

**What it shows:**
- **The 8B's two-step route is as good with its own perceived cues as with the true cues** (R4 0.775 against R2 0.768).
  - Most of that comes from speed: without the speed sentence, R4 falls to 0.568.
- **The 2B's two-step route behaves like Qwen-3B's** (0.572 against 0.577).
- **R3 is about 0.61 for both InternVL models, the same as Qwen-3B.**
  - So a supervised reader on InternVL's perceived cues is no better than on Qwen-3B's, even though the 8B ranks every scene cue better (Step 4).
  - The two R3 score vectors are different (correlation 0.37); the equal AUCs are a coincidence.

## 4. Step 4: How well does the model see each cue?

| Cue | Frozen view | AUC I8 | AUC I2 | AUC Q7B | AUC Q3B | Yes I8 | Yes I2 | Yes Q7B | Yes Q3B | Truly yes |
|---|---|---|---|---|---|---|---|---|---|---|
| walking | person crop | **0.829** [0.79, 0.86] | 0.803 [0.76, 0.84] | 0.800 | 0.771 | 54% | 66% | 38% | 67% | 31% |
| looking | person crop | 0.650 [0.60, 0.69] | 0.704 [0.65, 0.75] | 0.635 | 0.660 | 4% | **0%** | 1% | 4% | 26% |
| crosswalk | full frame | **0.944** [0.90, 0.97] | 0.885 [0.83, 0.94] | 0.907 | 0.882 | 68% | **34%** | 3% | 79% | 76% |
| signal | full frame | **0.943** [0.90, 0.98] | 0.909 [0.87, 0.95] | 0.934 | 0.841 | 73% | 76% | 9% | 50% | 75% |
| intersection | full frame | **0.950** [0.91, 0.98] | 0.928 [0.86, 0.98] | 0.911 | 0.835 | 88% | 84% | 69% | 95% | 75% |

Brier scores against the base-rate Brier, I8 / I2:

| Cue | I8 | I2 | Base rate |
|---|---|---|---|
| walking | 0.222 | 0.317 | 0.215 |
| looking | 0.182 | 0.224 | 0.190 |
| crosswalk | 0.097 | 0.292 | 0.185 |
| signal | 0.090 | 0.087 | 0.188 |
| intersection | 0.101 | 0.090 | 0.187 |

**Ranking vs calibration:**
- **The 8B is the best perceiver of the four models on every cue except looking.** Its scene cues reach AUC 0.94–0.95, and its yes-rates for crosswalk, signal and intersection sit close to the truth.
  - Unlike Qwen-7B, its scene-cue scores are not stuck on "no".
- **Walking is over-called by every model except Qwen-7B.** The 8B says yes 54% of the time and the 2B 66%, against 31% true. Both InternVL Brier scores for walking are no better than the base rate.
- **Looking is close to never "yes"** (8B 4%, 2B 0%), as for Qwen.
- **The 2B under-calls crosswalk** (34% against 76%) but ranks it well (0.885).
- **Apparent scale:** perception is again worse for small pedestrians. Small vs large for the 8B:

| Cue | Small | Large |
|---|---|---|
| walking | 0.744 | 0.884 |
| signal | 0.868 | 0.988 |
| intersection | 0.800 | 0.988 |

## 5. Step 5: The traffic-control cue

Perceived control accuracy is **0.91** for the 8B and **0.90** for the 2B (Q3B and Q7B: see §7.5 and §19.5).

| True control | I8 perceived none / sign / signal | I2 perceived none / sign / signal |
|---|---|---|
| none (168) | 143 / 6 / 19 | 133 / 0 / 35 |
| sign (6) | 3 / 2 / 1 | 5 / 1 / 0 |
| signal (520) | 24 / 9 / **487** | 23 / 5 / **492** |

**What it shows:** both InternVL models find the signal at signal-controlled crossings about 94% of the time. Qwen-7B said "no control" at 86% of them.

## 6. Step 6: The pre-registered estimands

| Estimand | I8 | I2 | Q7B | Q3B |
|---|---|---|---|---|
| **P1 (primary)**: R2 − R4, speed on | **−0.007 [−0.06, +0.05]** | **+0.162 [+0.10, +0.24]** | +0.041 [−0.03, +0.10] | +0.103 [+0.03, +0.18] |
| **S1 (supporting)**: R1 − R3 | **+0.168 [+0.13, +0.20]** | **+0.163 [+0.12, +0.20]** | +0.091 [+0.03, +0.15] | +0.163 [+0.07, +0.25] |
| Gap R1 − R2 (speed off) | +0.158 [+0.08, +0.24] | +0.105 [+0.04, +0.17] | +0.071 [+0.00, +0.14] | +0.083 [+0.02, +0.15] |
| R4 − R0 (cue-mediated gain) | +0.292 [+0.22, +0.35] | +0.202 [+0.14, +0.27] | −0.035 [−0.09, +0.03] | −0.181 [−0.27, −0.06] |
| P1 in U30 | +0.001 [−0.10, +0.09] | +0.182 [+0.10, +0.26] | +0.062 [−0.08, +0.22] | +0.065 [−0.06, +0.21] |

**What it shows:**
- **S1 is large and clear for both InternVL models.** It is the same size as Qwen-3B's and larger than Qwen-7B's. A supervised reader loses about 0.17 AUC when it gets each model's perceived cues instead of the true ones.
- **Whether that perception cost reaches the VLM's own answer (P1) depends on the model.** It does for the 2B (+0.162, the largest of the four), and not for the 8B (−0.007).
  - The 8B's own two-step answer is no worse with its perceived cues than with true cues. Its scores carry enough of the right information for its own reading, even where a supervised reader on the binary cues loses accuracy.

## 7. Step 7: Which perceived cue costs most? (swap ablation, supervised diagnostic)

Each value is the R3 AUC with one perceived cue replaced by its true value.

| Swap | I8 | I2 | Q7B | Q3B |
|---|---|---|---|---|
| all perceived | 0.609 | 0.614 | 0.686 | 0.614 |
| + true walking | **0.777 (+0.168)** | **0.788 (+0.174)** | 0.793 (+0.107) | 0.727 (+0.112) |
| + true looking | 0.608 (−0.001) | 0.615 (+0.001) | 0.688 (+0.002) | 0.617 (+0.003) |
| + true intersection | 0.634 (+0.025) | 0.637 (+0.023) | 0.701 (+0.015) | 0.627 (+0.013) |
| + true control | 0.655 (+0.046) | 0.635 (+0.021) | 0.702 (+0.016) | 0.684 (+0.070) |

**What it shows:**
- **Walking is the costliest cue again, in both InternVL models**, and more costly than in Qwen (+0.17 against +0.11).
- Giving the supervised reader the true walking label alone brings it back to the R1 level (0.777–0.788).
- So the diagnosis "walking perception is where the cost sits" holds across both model families.

**By apparent size** (P1 by tercile):

| Tercile | I8 | I2 | Q7B | Q3B |
|---|---|---|---|---|
| smallest | +0.052 [−0.04, +0.15] | **+0.272 [+0.14, +0.43]** | +0.177 [+0.03, +0.30] | +0.173 [+0.01, +0.31] |
| largest | −0.034 [−0.09, +0.03] | +0.091 [+0.02, +0.16] | −0.032 [−0.11, +0.05] | +0.047 [−0.04, +0.14] |

- **The 2B's P1 concentrates in the smallest pedestrians, as in both Qwen models.** The 8B has no clear P1 in any tercile.

## 8. Step 8: How does the model use each cue? (cue-flip)

Δs is the change in the crossing score when one cue in the R2 prompt is flipped. The data direction is the GBT partial dependence on PIE train.

| Cue | I8, speed on | I2, speed on | Q7B | Q3B | Data direction |
|---|---|---|---|---|---|
| walking | +0.530 | +0.330 | +0.847 | +0.429 | +0.296 |
| **looking** | **+1.771** | **+0.739** | +1.151 | +0.117 | **−0.015** |
| intersection | +0.245 | +0.224 | −0.095 | −0.010 | +0.131 |
| control 1 − 0 | +1.075 | +0.683 | +0.360 | +0.279 | +0.540 |
| control 2 − 1 | +0.029 | +0.036 | −0.271 | +0.007 | −0.333 |

**What it shows:**
- **"Looking means crossing" appears again in both InternVL models.** In the 8B it is the strongest of all four models: flipping "looking" to yes raises the crossing score by 1.77 log-odds, while in PIE looking carries no crossing information.
- **Both InternVL models treat a signal as slightly more "crossing" than a sign.** In PIE the opposite holds (−0.333); Qwen-7B has the data's sign (−0.271).
- **Unlike both Qwen models, InternVL reads intersection in the data's direction** (+0.25 and +0.22 against +0.131).

## 9. Step 9: Two-step route vs asking directly (R0), and what cues add to geometry

| | I8 | I2 | Q7B | Q3B |
|---|---|---|---|---|
| R0 C1 (video + speed) | **0.483** [0.43, 0.55] | **0.369** [0.30, 0.44] | 0.777 | 0.757 |
| R0 C2 (video only) | 0.519 [0.45, 0.59] | 0.409 [0.34, 0.47] | 0.708 | 0.602 |
| R4 − R0 | +0.292 [+0.22, +0.35] | +0.202 [+0.14, +0.27] | −0.035 [−0.09, +0.03] | −0.181 [−0.27, −0.06] |
| VLM R4 over G | +0.004 [+0.00, +0.01] | +0.001 [−0.00, +0.00] | +0.005 [+0.00, +0.01] | +0.005 [+0.00, +0.01] |

**What it shows:**
- **Asked directly, neither InternVL model ranks crossers above non-crossers.** The 8B is at chance and the 2B is below chance, as already seen on val (C1 0.452 and 0.298) and noted in the addenda before test.
- **Going through cues helps a lot for InternVL** (+0.20 to +0.29), the reverse of Qwen, where asking directly was as good (Q7B) or better (Q3B).
- **As for Qwen, no VLM score adds more than about 0.01 AUC on top of geometry** on the full set.

## 10. Step 10: Add-on A1, the walking sentence

C0 is the R0-C2 prompt. T1 adds the sentence "The pedestrian is walking." or "The pedestrian is standing still." from the track's own annotated walking label. TS takes the label from another track in the same clip (seed 0 primary). TF uses the flipped label.

| | I8 | I2 | Q3B (WP-24) |
|---|---|---|---|
| C0 AUC | 0.519 | 0.409 | 0.602 |
| T1 AUC | 0.628 | 0.568 | 0.679 |
| **T1 − C0** | **+0.110 [+0.07, +0.15]**, Holm p 0.001 | **+0.159 [+0.10, +0.23]**, Holm p 0.001 | +0.078 [+0.04, +0.12], Holm p 0.001 |
| **T1 − TS** | **+0.117 [+0.06, +0.19]**, Holm p 0.001 | **+0.127 [+0.06, +0.21]**, Holm p 0.001 | +0.114 [+0.05, +0.19] |
| TF − C0 (diagnostic) | −0.157 [−0.24, −0.07] | −0.136 [−0.20, −0.07] | −0.259 |
| TS − C0 (diagnostic) | −0.008 [−0.05, +0.03] | +0.032 [−0.01, +0.06] | −0.036 |

**What it shows:**
- **The direct answer responds to a correct walking statement in both InternVL models**, and the gain is specific to the track's own label: a same-clip donor label gives nothing, and the flipped label hurts.
- **The walking-statement result holds across model families.**
- The Q3B column is recomputed from the walk-pilot Stage 4c passes with the same script. It is identical to WP-24, which is the check on the script.
- The test label shuffles were made for this add-on by the walk pilot's within-clip rule (IV-12).

## 11. Step 11: Add-on A2, the soft-cue reader on native scores (descriptive)

The SCR-native reader is a logistic regression on the five native cue scores. As for SCR-native-7B it is fitted on PIE val, and SC-01 applies: one val clip has no crossers, so the C choice falls back to the smallest value.

| | I8 | I2 | Q7B (SCR study) |
|---|---|---|---|
| SCR-native AUC | 0.662 [0.58, 0.75] | 0.628 [0.53, 0.72] | 0.712 [0.64, 0.77] |
| SCR-native − R0 C2 | **+0.143 [+0.07, +0.23]** | **+0.219 [+0.13, +0.30]** | +0.004 [−0.06, +0.06] |
| SCR-native − R3(a) | +0.053 [−0.00, +0.11] | +0.013 [−0.03, +0.06] | +0.026 [−0.01, +0.06] |
| Test cross-fitted reader | 0.619 | 0.682 | 0.577 |
| JAAD test: SCR-native AUC | 0.656 [0.54, 0.75] | 0.603 [0.49, 0.71] | 0.571 [0.45, 0.68] |
| JAAD test: SCR-native − R0 C2 | +0.045 [−0.09, +0.16] | +0.074 [−0.05, +0.19] | −0.042 [−0.18, +0.09] |
| JAAD test: SCR-native − R3(a) | −0.041 [−0.14, +0.05] | −0.058 [−0.20, +0.08] | −0.056 [−0.14, +0.03] |

**What it shows:**
- **For InternVL, reading the native cue scores softly is far better than asking directly**, because asking directly fails.
- **It is not clearly better than the frozen binary cues (R3)** for either model, as for Qwen-7B.
- The Q7B column is reproduced by the same script and matches `scr_results.json`.
- **On JAAD the PIE-val reader does not beat asking directly or the binary cues for any model**; all three JAAD differences include 0.

## 12. Step 12: Outcome under the frozen rules

| | I8 | I2 | Q7B | Q3B |
|---|---|---|---|---|
| Perception cost (P1 lower > 0) | no | **yes** | no | yes |
| Cue-use cost (R1 − R2 speed off, lower > 0) | **yes** | **yes** | yes | yes |
| **Outcome row** | **B** | **C** | B | C |

**What it means:**
- **The two families split by size in the same way.**
  - The small models (Q3B, I2) show both costs (row C).
  - The larger models (Q7B, I8) show only the cue-use cost (row B).
- **S1 and walking as the costliest perceived cue repeat in all four models**, so the perception diagnosis is not Qwen-specific.
- Whether that cost also reaches the VLM's own two-step answer depends on the model.
- **Robustness:**
  - Leave-one-clip-out P1 ranges are +0.127 to +0.174 (I2) and −0.025 to +0.009 (I8).
  - Determinism δ = 0 for both models.
  - The frozen D24 line prints "FRAGILE" for the 8B only because its P1 CI already includes 0; the worst-case change is 0.0000.

## 13. JAAD (strict transfer)

Same steps as Qwen-7B (S7-27, S7-31):
- calibration fitted on each model's PIE val (`calib.py fit`);
- JAAD-tuned parameters from JAAD val;
- R4 from the test and val perception.

| | I8 | I2 | Q7B | Q3B |
|---|---|---|---|---|
| P1(a) | +0.038 [−0.04, +0.12], Holm p 1.00 | +0.081 [−0.03, +0.19], Holm p 0.99 | +0.046 [−0.06, +0.15], Holm p 1.00 | +0.102 [−0.00, +0.20], Holm p 0.46 |
| S1(a) | +0.048 [−0.05, +0.14], Holm p 1.00 | +0.083 [−0.01, +0.18], Holm p 0.80 | +0.118 [+0.01, +0.22], Holm p 0.17 | +0.080 [−0.03, +0.18], Holm p 0.60 |
| Cue-use gap R1 − R2 (speed off) | +0.120 [+0.02, +0.23] | +0.092 [−0.01, +0.20] | +0.203 [+0.08, +0.34] | +0.036 [−0.06, +0.15] |
| Outcome row | B | none | B | none |

**2B on JAAD (206 test tracks, 132 crossers, 93 clips):**
- R2 0.696, R4(a) 0.615, R1 0.745, R3(a) 0.661.
- G is 0.486 here: geometry does not transfer.
- Walking perception (person crop) has AUC 0.904. Looking stays near "never yes" (1.5%).
- **No estimand clears Holm correction, so the outcome is "none", as for Qwen-3B.**

**8B on JAAD (same 206 tracks):**
- R2 0.697, R4(a) 0.659, R1 0.745, R3(a) 0.697; R0 C1 0.593, C2 0.611.
- Walking perception (person crop) has AUC 0.891. Looking is again near "never yes" (5.8%), and signal/full is weak (AUC 0.617).
- **Row B, as for Qwen-7B.** It comes only from the cue-use gap R1 − R2 (speed off) = +0.120 [+0.02, +0.23], the frozen rule's second input. P1(a) and S1(a) both include 0 (Holm p 1.00).
- The looking cue flip is again large and against the data direction (+1.32 against −0.057 in JAAD train).
- **So the JAAD outcome rows repeat the PIE split by size:** the larger models (Q7B, I8) give B and the smaller ones (Q3B, I2) give none. On JAAD no model shows a perception cost that survives Holm correction.

## 14. Technical health of every run

Every run below has exit code 0 and 0 missing jobs.

| Run | Passes | NaN | Retries | Determinism max \|Δs\| | GPU-h | Min answer mass | Time guard |
|---|---|---|---|---|---|---|---|
| I8_VD3 | 4780/4780 | 0 | 0 | 0.0 | 8.38 | 0.989 | no |
| I8_VCR0 | 6692/6692 | 0 | 0 | 0.0 | 2.08 | 0.964 | no |
| I8_VR4 | 956/956 | 0 | 0 | 0.0 | 0.12 | 0.977 | no |
| I8_TD3a / b / c | 4620 / 4620 / 4640 | 0 | 0 | 0.0 | 7.85 / 8.68 / 7.68 | 0.986 | no |
| I8_TC | 16656/16656 | 0 | 0 | 0.0 | 1.01 | 0.964 | no |
| I8_TR0A1 + top | 5434 + 118 = 5552 | 0 | 0 | 0.0 (top) | 10.51 + 0.30 | 1.000 | main run yes (IV-09) |
| I8_TR4 | 2776/2776 | 0 | 0 | 0.0 | 0.20 | 0.964 | no |
| I8_JP / JV / JR4 | 4120 / 7360 / 11184 | 0 | 0 | 0.0 | 7.13 / 3.55 / 0.61 | 0.964 | no |
| I8_JTR | 2230/2230 | 0 | 0 | 0.0 | 3.91 | 0.996 | no |
| I2_VD3 | 4780/4780 | 0 | 0 | 0.0 | 2.00 | 0.497 | no |
| I2_VCR0 | 6692/6692 | 0 | 0 | 0.0 | 0.48 | 0.976 | no |
| I2_VR4 | 956/956 | 0 | 0 | 0.0 | 0.05 | 0.981 | no |
| I2_TD3a / b / c | 4620 / 4620 / 4640 | 0 | 0 | 0.0 | 2.23 / 2.00 / 1.98 | 0.600 | no |
| I2_TC | 16656/16656 | 0 | 0 | 0.0 | 0.20 | 0.976 | no |
| I2_TR0A1 | 5552/5552 | 0 | 0 | 0.0 | 2.45 | 0.999 | no |
| I2_TR4 | 2776/2776 | 0 | 0 | 0.0 | 0.07 | 0.976 | no |
| I2_JP / JV / JTR / JR4 | 4120 / 7360 / 2230 / 11184 | 0 | 0 | 0.0 | 1.88 / 0.87 / 0.95 / 0.15 | 0.726 | no |

The lowest answer masses (2B, about 0.5–0.75) are in signal/full and crosswalk perception passes; the median 2B mass there is above 0.92. This was recorded at freeze and nothing was changed because of it.

## 15. Deviations

IV-01 to IV-14 are in `deviations_internvl.md`. The ones that touch Stage 3:
- **IV-09:** the 8B R0 top-up.
- **IV-11:** the post-freeze runs and the JAAD wrappers.
- **IV-12:**
  - the single R0-only file for `--r0`;
  - the JAAD `final` command;
  - the test label shuffles for A1;
  - the A1 and A2 scripts, each checked against an existing result.
- **IV-13, IV-14:** the queue re-pushes (I8_JTR twice).

None changes a prompt, an estimand or a rule.
