# Pre-registration (Stage F freeze): "Seeing or Reasoning?" on PIE test (set03)

**Status: frozen at the git commit that adds this file.** The commit hash is recorded in `../pilot_report.md`. Nothing below is changed after that commit. Any later analysis is labelled **exploratory**.

- PIE test (set03) has not been opened. The only exception is counting the S1 sample list: 694 tracks in 19 clips. No test frames, scores, labels or cue values were looked at.
- The first model is **Qwen2.5-VL-3B-Instruct** (rev `66285546d2b821cf421d4f5eb2576359d3770cd3`). A second VLM is a later replication: same frozen pipeline, its own best views chosen on val, and its own freeze addendum committed before its test run.

## 1. Data

- Splits are PIE's defaults:
  - train: set01/02/04, 843 tracks, 23 clips;
  - val: set05/06, 239 tracks, 11 clips;
  - test: set03, 694 tracks, 19 clips.
- Samples, windows and labels follow the pilot's S1 rule:
  - 16 observed frames, with TTE 30–60 frames before the crossing event;
  - label = crossing within the event window;
  - code: `../src/pidvlm.py build_s1`, run on the official PIE database (`pid-vlm-pilot-data`, `pid-vlm-pilot-data-test`).
- **Validity checks** are repeated on test (Stage T1). A failure stops the run; it is a data-validity check, not a result-based one.
  - Local parser equals the official database.
  - Benchmark cross-check: event, label and window mismatches = 0.
  - Sample boxes equal the XML boxes.
  - All frames written.
  - No clip shared with train or val.
  - No missing cue.
  - Crops contain the target in all 16 frames.

## 2. Cues (`cue_definitions.md`, `src/stageA_cues.py`)

| Cue | Rule (16 observed frames) |
|---|---|
| walking | `action == walking` in ≥ 8 of 16 frames |
| looking | `look == looking` in ≥ 1 frame |
| crosswalk | `signalized` ∈ {C, CS} (D15) |
| signal | `signalized` ∈ {S, CS} (D16) |
| intersection | `intersection` ≠ midblock |

**Crossing control (D18)** is used for prediction: 0 none / 1 marked crossing only / 2 signal or stop controlled.

**Perceived control (fixed rule):** 2 if σ(s_signal) > 0.5, else 1 if σ(s_crosswalk) > 0.5, else 0.

## 3. Prompts, views, model settings

- **Prompts:** `src/prompts.py`, exactly as committed:
  - R2/R4 cue text: template D21; walking, looking and intersection sentences, then the two control sentences;
  - optional pilot speed sentence;
  - the pilot's crossing question and options line;
  - perception questions `PERCEPTION_Q`;
  - pilot system prompt.
- **Answer orders:** both, YN and NY. Score s = log P(Yes) − log P(No) from the next-token logits, averaged over the two orders.
- **Views (D20):**
  - full: 672 px wide, red target box, 16 frames;
  - person crop: 2× box, long side 336;
  - scene crop: 6× box, long side 672.
- **Best view per cue, frozen on val (`frozen.json`):**
  - walking → person;
  - looking → person;
  - crosswalk → full;
  - signal → scene;
  - intersection → full.
- **Inference:**
  - transformers 4.51.3, fp16 backbone, SDPA attention;
  - final norm and lm_head in fp32 (D14);
  - D24 determinism settings: cuDNN deterministic with autotuning off, deterministic algorithms (warn-only), TF32 off, two discarded warm-up passes per worker;
  - Kaggle T4×2, tracks sharded by alternating sorted ped id.
- **Reproducibility policy (D24):**
  - Every GPU run reports max |Δs| over 10 rescored passes plus one pass repeated 10×.
  - If that exceeds 1e-3, the run is still used. P1 is then recomputed under 200 uniform perturbations of every score by ±(observed max |Δs|), and the worst-case change is reported.
  - The P1 conclusion is flagged as fragile if that change is larger than the distance of P1's CI lower bound from 0.

## 4. Predictors (all frozen; no refitting on test)

| ID | Definition |
|---|---|
| G | Pilot B-LR on 10 geometry/speed features (`stageB_models.pkl["G"]`, fitted on train). On val, the Stage B leave-one-clip-out G is used instead |
| R0 | End-to-end VLM: pilot condition C1 (full view, pilot prompt with speed sentence). C2 = same without the speed sentence. **Val:** the pilot's scores (fp16 head), which are also used to fit the frozen R0 combiner. **Test:** re-scored with the same renderer and prompt, with the D14 fp32 head and the D24 settings (`TR0_qwen`). Run `R0V_qwen` re-scores val the same way and is reported as an equivalence check; it changes nothing frozen (D26) |
| R1-cues | L2-LR on walking, looking, intersection, control (2 indicators); fitted on train (`stageB_models.pkl`) |
| R1-full | R1-cues + G features; R1-GBT the same, with a GBT model |
| R1-text | L2-LR on MiniLM (rev c9745ed) embeddings of the exact R2 text, speed on and off. Refit on train by the same deterministic procedure |
| R2 | VLM given the **oracle** cues as text (speed on / off) |
| R3 | R1-cues applied to the **perceived** cues: σ(s) for walking, looking and intersection; control from the fixed rule. R3-full is the same with R1-full |
| R4 | VLM given its **own perceived** cues as text: binary s > 0, control from the rule (speed on / off) |
| Incremental VLM score | LR combiner on [logit G, s], fitted on val and frozen (`frozen.json`), for s = R2 (speed on), R4 (speed on) and R0 |

## 5. Subsets

| Subset | Definition | Role |
|---|---|---|
| all | Every track | **Primary** |
| U30 | The 30% of tracks whose logit(G) is closest to logit(t), t = 0.183 (the train-OOF balanced-accuracy threshold). **Uses no labels** | Primary hard subset (D26) |
| U70 | The complement of U30 | |
| H, E, H30 | Stage B definitions; they use the label (G unsure or misclassified; lowest log-likelihood) | **Retrospective diagnostics only** |

Apparent-scale terciles use the frozen val edges of last-frame box height: < 89.9 px, 89.9–132.4 px, > 132.4 px.

## 6. Estimands (`src/analysis.py`, run unchanged)

Every quantity is an AUC, or a paired AUC difference on the same tracks. The CI is a clip-cluster bootstrap (2,000 resamples, seed 0) and is primary; track-bootstrap and DeLong CIs are reported alongside.

**Primary: P1 = AUC(R2, speed on) − AUC(R4, speed on), all tracks.** The perception loss is confirmed if the clip-cluster 95% CI lower bound is > 0.

**Supporting: S1 = AUC(R1-cues) − AUC(R3), all tracks.** This is the same question asked with a fixed supervised predictor.

**Confirmatory (protocol), on all tracks and on U30:**
- (i) per-cue perception AUC against the oracle cue, best view;
- (ii) R2 − R4, both speed settings;
- (iii) R1-cues − R2 (speed off), the oracle-to-VLM gap;
- (iv) R4 − R0, the cue-mediated gain;
- (v) incremental AUC over G:
  - oracle cues, R1-full − G;
  - perceived cues, R3-full − G;
  - VLM score, combiner(G, s) − G, for R2, R4 and R0.

**Also reported:**
- R2 − R0;
- R3 − R0;
- AUC of every predictor on all, U30, U70, H, E.

**Explanatory (prespecified, descriptive; they explain P1 and add no claims):**
- Brier score and ECE (10 bins) of each perceived cue probability against the oracle, with prevalence-only Brier as reference; yes-rate against prevalence; perceived-control confusion matrix and accuracy;
- per-clip leave-one-clip-out range of P1 and S1;
- P1 and per-cue perception AUC by apparent-scale tercile;
- interaction: (estimand on U30) − (estimand on U70), clip-cluster CI, for P1, S1 and the oracle-to-VLM gap;
- swap ablation: R1 with one perceived cue swapped for its oracle value, and the reverse;
- cue-flip sign agreement table (Stage C method) against train data directions.

## 7. Outcome classification (`outcome_proof_paper_plan.md` §3; frozen rules)

- **Perception loss:** P1 CI lower bound > 0.
- **Prediction loss:** (iii) CI lower bound > 0.

| Row | Rule |
|---|---|
| A | Perception loss only |
| B | Prediction loss only |
| C | Both losses |
| D | Neither loss, and R4 − R0 CI lower bound > 0 |
| F | AUC(R1-cues) < 0.60 |
| G | C1, R2 and R4 all have a CI lower bound ≤ 0.5 |
| E | Needs the second VLM |

Several rows can apply at once. Val gives **A**.

## 8. Test runs (Stage T)

**CPU:**
- `pid-vlm-pilot-data-test` (samples and frames);
- `pid-vlm-sor-crops-test` (crops);
- `stageA_cues.py --splits test`;
- jobs from `prompts.py`:
  - C grid: oracle plus cue-flip variants;
  - D3 grid: all cues × both views, split into halves a and b;
  - R0: C1 and C2.

**GPU (Kaggle):**
- `TC_qwen`, `TD3a_qwen`, `TD3b_qwen`, `TR0_qwen`;
- then `analysis.py perception --split test` builds R4 jobs, and `TD5_qwen` runs them;
- then `analysis.py final --split test`.

The audit-only conditions C3–C6 are not part of this study's estimands and are not run on test (D27).

## 9. What does not change after this commit

- the prompts;
- views and crop parameters;
- best views;
- the cue rules and control rule;
- the models in `stageB_models.pkl`;
- the combiners and edges in `frozen.json`;
- U30 and its threshold;
- the estimand list;
- the outcome rules;
- `src/analysis.py`.

Bugs found later are fixed only if they would crash the run. Any such fix is logged as a deviation with a diff.
