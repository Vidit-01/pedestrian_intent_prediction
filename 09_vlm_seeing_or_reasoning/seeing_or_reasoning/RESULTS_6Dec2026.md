# Seeing or Reasoning? Results on PIE val, Stages A–D (6 Dec 2026)

Model: Qwen2.5-VL-3B-Instruct (rev 6628554). Data:
- Train: set01/02/04, 843 tracks, 227 crossing.
- Val: set05/06, 239 tracks, 53 crossing, 11 clips.
- Test: set03 has **not been opened**. It stays closed until the Stage F freeze is committed.

AUCs come with clip-cluster bootstrap 95% CIs (2,000 resamples). Subsets:
- **H** (geometry-hard): 66 tracks where the geometry model G is unsure or wrong.
- **E** (geometry-easy): the other 173.

Everything here is val and descriptive. Claims come from test.

**Status:**
- Stages A–D are done, including R4: the D5 run on 6 Dec had 956 of 956 passes, fp32 head, determinism 0.
- Deviations D14–D25 are in `../deviations.md`.

---

## 1. Headline

| ID | Condition | all | H | E |
|---|---|---|---|---|
| R0 | End-to-end VLM, video + speed (pilot C1) | 0.599 [0.41, 0.72] | 0.482 [0.26, 0.65] | 0.660 [0.39, 0.83] |
| R1 | Supervised oracle-cue reference (LR, cues only) | 0.804 [0.68, 0.86] | 0.749 [0.57, 0.90] | 0.813 [0.67, 0.91] |
| R1-full | … + geometry | 0.937 [0.91, 0.96] | 0.685 [0.49, 0.79] | 0.996 [0.99, 1.00] |
| R1-text | LR on a sentence embedding of the R2 text (speed off) | 0.814 [0.75, 0.86] | 0.761 [0.61, 0.93] | 0.824 [0.68, 0.91] |
| R2 | VLM given the oracle cues as text, speed on | 0.761 [0.65, 0.82] | 0.789 [0.64, 0.92] | 0.694 [0.55, 0.85] |
| R2 | … speed off | 0.728 [0.59, 0.81] | 0.797 [0.62, 0.89] | 0.653 [0.48, 0.80] |
| R3 | R1 applied to the VLM's *perceived* cues | **0.498 [0.37, 0.59]** | 0.445 [0.27, 0.64] | 0.503 [0.36, 0.60] |
| R3-full | R1-full on perceived cues + geometry | 0.889 [0.85, 0.93] | 0.469 [0.29, 0.57] | 0.992 [0.98, 1.00] |
| R4 | VLM given its own perceived cues as text, speed on | **0.517 [0.42, 0.57]** | 0.529 [0.40, 0.68] | 0.466 [0.37, 0.55] |
| R4 | … speed off | 0.509 [0.42, 0.56] | 0.505 [0.37, 0.60] | 0.464 [0.33, 0.57] |
| G | Geometry alone | 0.908 [0.88, 0.94] | 0.506 (chance by construction) | 0.999 |

**In one paragraph:**
- **Given the right cues as text, the VLM reasons reasonably well.** R2 reaches 0.76. On geometry-hard tracks it matches the supervised oracle-cue reference: the oracle-to-VLM gap there is −0.05 [−0.23, +0.17].
- **It still gets one cue backwards.** It treats "looking" as a sign of crossing, but in PIE looking points slightly the other way.
- **It perceives each cue moderately well.** Per-cue AUC is 0.70–0.85 in the best view.
- **But the perceived cues together carry almost no crossing signal.** R3 = 0.50, against R1 = 0.80 on oracle cues, so the perception cost under a fixed supervised predictor is +0.31 [+0.19, +0.41].
- **The loss comes mainly from two cues.** Walking (poorly calibrated: it says "yes" on 70% of tracks against 32% prevalence) and crossing control (signal and crosswalk combined by the fixed rule) account for most of it (§5).
- **R4 confirms this inside the language pipeline.** Fed its own perceived cues as text, the VLM is at chance: 0.517. The perception cost within the language pipeline (R2 − R4) is **+0.244 [+0.17, +0.33]**, and +0.260 [+0.10, +0.39] on H.
- **Routing through cues does not beat end-to-end.** The cue-mediated gain (R4 − R0) is −0.082 [−0.22, +0.06]; on H it is +0.047 [−0.15, +0.32].
- **Answer on val, for this model:** the bottleneck is **seeing**, more exactly turning what it sees into cue decisions, not reasoning from cues.

---

## 2. Stage A: cue semantics (data validity)

- All data checks pass. Boxes match the XML; no clip appears in both train and val; set03 is untouched.
- `designated` is missing from every XML. Crosswalk is therefore taken from `signalized` ∈ {C, CS} (D15), and signal from {S, CS} (D16).
- Crosswalk and signal are almost collinear (φ = 0.91–0.94). Per **D18**, they stay separate perception targets but merge into one three-level **crossing control** cue for prediction:
  - 0 = none: val 83 tracks, 7% cross;
  - 1 = marked crossing only: 5 tracks, 40%;
  - 2 = signal or stop controlled: 151 tracks, 30%.
- Univariate cue AUC on val:

| Cue | Univariate AUC |
|---|---|
| walking | 0.70 |
| crosswalk | 0.66 |
| signal | 0.64 |
| intersection | 0.64 |
| **looking** | **0.45** (crossers look *less* often) |

## 3. Stage B: geometry-hard split and CPU references

- G (10 geometry features, LR) reaches 0.908 on val: it nearly solves PIE on the E subset.
- On H, oracle cues add what geometry lacks: R1-full − G = **+0.18 [+0.08, +0.29]**.
- R0, the end-to-end VLM, is at chance on H (0.48).
- R1-text matches R1 (+0.01), so writing the cues as sentences loses no information. Text is a fair channel for R2.

## 4. Stage C: R2, the VLM reasoning from oracle cue text

**Pipeline (D14 fix):**
- 5,736 of 5,736 passes; 0 NaN.
- fp32 output layer in every pass: 1,434 of 1,434 in each answer-order × speed cell.
- Determinism max |Δs| = **0** (PASS).
- 0% of scores lie on the fp16 grid; the pilot had 100%.
- Ties: 77 (speed on) and 223 (speed off; only 16 distinct prompts). **No ties across different prompts**, so every remaining tie is identical text. The pilot had 144.

**Gaps (paired):**

| Gap | all | H | E |
|---|---|---|---|
| Oracle-to-VLM gap, cues only: R1 − R2 (speed off) | +0.076 [−0.04, +0.19] | −0.048 [−0.23, +0.17] | **+0.160 [+0.07, +0.24]** |
| … with context: R1-full − R2 (speed on) | +0.176 [+0.12, +0.27] | −0.104 [−0.34, +0.07] | +0.303 [+0.15, +0.44] |
| R2 (speed on) − R0 | +0.162 [−0.04, +0.37] | **+0.307 [+0.11, +0.55]** | +0.034 [−0.22, +0.38] |

The VLM's reasoning deficit sits on E, where geometry already decides. On H, R2 is as good as the supervised reference.

**C4, cue-flip sensitivity:**
- Δs = score with the cue stated present − score with it stated absent.
- The comparison is the direction in train data, from GBT partial dependence.

| Cue | VLM Δs, speed on / off | Data direction | Agrees? |
|---|---|---|---|
| walking | +0.43 / +0.79 | +0.30 | yes |
| **looking** | **+0.11 / +0.32** | −0.02 | **no**: the VLM's prior "looking → crossing" does not hold in PIE |
| intersection | +0.00 / −0.13 | +0.13 | no (speed on ≈ 0; speed off wrong sign) |
| control 1 vs 0 | +0.28 / +0.36 | +0.54 | yes |
| control 2 vs 0 | +0.28 / +0.31 | +0.21 | yes |
| control 2 vs 1 | +0.01 / −0.05 | −0.33 | no: levels 1 and 2 barely separated |

## 5. Stage D: perception (D1 crops, D2 checks, D3)

**Pipeline:**
- 4,780 of 4,780 video passes; 0 NaN; 54 fp32-vision retries; 4.3 s/pass.
- fp32 head in every pass.
- **Determinism max |Δs| = 7.1e-3, which FAILS the 1e-3 criterion (D24).** One pass repeated 10× is bit-identical. The drift is between a pass's first scoring and its rescoring on the video path. It is under 1% of the score SD (0.99), so it is reported but does not stop the run.
- D2 (80-track subset): every cue/view has SD > 0.3.

**RQ1: per-cue perception AUC against the PIE annotation**
- The best view is chosen on val by all-track AUC, then frozen.
- Size groups are box-height terciles, a measure of **apparent scale**: small < 90 px, mid 90–132 px, large > 132 px.

| Cue | Best view | all | H | small | mid | large | yes-rate vs prevalence |
|---|---|---|---|---|---|---|---|
| walking | person crop | 0.803 [0.74, 0.87] | 0.798 | 0.782 | 0.860 | 0.799 | 70% vs 32% |
| looking | person crop | 0.703 [0.60, 0.79] | 0.760 | 0.700 | 0.783 | 0.646 | 4% vs 18% |
| crosswalk | full frame | 0.801 [0.70, 0.89] | 0.738 | 0.921 | 0.711 | 0.813 | 62% vs 64% |
| signal | scene crop | 0.847 [0.78, 0.90] | 0.795 | 0.858 | 0.834 | 0.820 | 41% vs 63% |
| intersection | full frame | 0.850 [0.77, 0.91] | 0.910 | 0.811 | 0.804 | 0.924 | 91% vs 68% |

- **Person crops help pedestrian cues:**
  - walking: +0.15 [+0.07, +0.30] over full frame;
  - looking: +0.14 [+0.00, +0.23], largest for small pedestrians (+0.27 [+0.12, +0.45]).
- **Scene crops do not help scene cues:**
  - crosswalk −0.02;
  - signal +0.06 [−0.01, +0.12];
  - intersection −0.04, and −0.20 [−0.37, −0.01] on H.
- From the full frame, looking is near chance (0.56).
- No consistent apparent-scale trend appears; the tercile CIs are wide.

**Perceived crossing control** (fixed rule from σ(s_signal), σ(s_crosswalk)):

| True \ perceived | 0 | 1 | 2 |
|---|---|---|---|
| 0 none (83) | 51 | 25 | 7 |
| 1 marked only (5) | 2 | 3 | 0 |
| 2 signal/stop (151) | 18 | 42 | 91 |

In 60 of 151 controlled crossings the signal is missed. Signal yes-rate is 41% against 63% prevalence, so the model under-calls signals.

**Why R3 is at chance (exploratory diagnostic, D25, not preregistered).** R1's LR is applied with one cue at a time swapped between perceived and oracle values:

| Input to R1 | all | H |
|---|---|---|
| all oracle (= R1) | 0.804 | 0.749 |
| oracle, but perceived **walking** | 0.717 | 0.686 |
| oracle, but perceived **control** | 0.669 | 0.620 |
| oracle, but perceived looking | 0.811 | 0.792 |
| oracle, but perceived intersection | 0.798 | 0.788 |
| all perceived (= R3) | 0.498 | 0.445 |
| perceived, but oracle **control** | 0.697 | 0.684 |
| perceived, but oracle **walking** | 0.648 | 0.627 |

- Walking and control errors each cost about 0.09–0.14 alone.
- Together, with the other two cues, they push R3 to chance.
- Looking and intersection errors cost nothing: their weight in R1 is small or their perception is good.
- Using binary perceived cues instead of probabilities does not help (0.476).

---

## 5b. R4: the VLM reasoning from its own perceived cues (D5)

- **Run:** 956 of 956 text passes; 0 NaN; fp32 head in every pass; determinism max |Δs| = 0.
- **Scores:** SD 0.61; yes-rate 12%.

| Gap | all | H | E |
|---|---|---|---|
| Perception cost within the language pipeline: R2 − R4, speed on | +0.244 [+0.17, +0.33] | +0.260 [+0.10, +0.39] | +0.228 [+0.08, +0.40] |
| … speed off | +0.219 [+0.13, +0.29] | +0.292 [+0.07, +0.46] | +0.189 [+0.09, +0.30] |
| Perception cost under a fixed supervised predictor: R1 − R3 | +0.306 [+0.19, +0.41] | +0.303 [+0.08, +0.52] | +0.310 [+0.21, +0.43] |
| Cue-mediated gain: R4 (speed on) − R0 | −0.082 [−0.22, +0.06] | +0.047 [−0.15, +0.32] | −0.194 [−0.40, +0.04] |
| R3 − R0 | −0.101 [−0.20, +0.05] | −0.037 [−0.28, +0.27] | −0.156 [−0.35, +0.05] |

Perception costs come out about the same size whichever predictor reads the cues: about 0.24 with the VLM (R4) and 0.31 with the supervised model (R3). Both CIs exclude 0, on all tracks and on H.

## 6. Still to do

1. **Stage F:** freeze. Write `prereg.md` (best views, thresholds, rule, analysis code hash), then git commit.
2. **Stage T:** open PIE test (set03) once and run the frozen pipeline.

## 7. Files

- Stage C:
  - `stageC_report_qwen.md`
  - `stageC_results_qwen.json`
  - `stageC_val_predictions_qwen.csv`
- Stage D:
  - `stageD_report.md`
  - `stageD_perception_results.json`
  - `stageD_results_qwen.json`
  - `perceived_cues_val.csv`
  - `stageD_val_predictions_qwen.csv`
- Stage B: `stageB_report.md`
- Stage A: `cue_definitions.md`
- Raw scores:
  - `outputs/c_qwen/v2/C_qwen/`
  - `outputs/d3_qwen/v1/D3_qwen/`
  - `outputs/d5_qwen/v1/`
- Audit pilot (closed, D23): `../results.md` §1–§7.
