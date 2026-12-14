# Seeing or Reasoning? An oracle-cue diagnosis of zero-shot VLM pedestrian crossing prediction

*v2: revised after the external review (5 Dec 2026). Replaces the input-attribution audit, and reuses its pipeline, scorer and PIE-val results.*

## 1. Question

The audit pilot found:
- Qwen2.5-VL-3B is near chance (AUC 0.60) and its score does not depend on the pedestrian region.
- Its little signal comes from the speed text.
- InternVL3-2B's ranking is inverted.
- A 10-feature logistic regression reaches 0.91.
- Pedestrians are about 12 px wide at 672 px.

> **When a zero-shot VLM fails at crossing prediction, is the bottleneck extracting the visual cues, or predicting from cues it has been given correctly?**

PIE's human annotations act as an **oracle perception layer**. This makes the claims **diagnostic and operational**: we measure performance under controlled information conditions. We do not claim to isolate "reasoning ability" or "modularity" causally.

## 2. Research questions and conditions

| RQ | Question | Conditions |
|---|---|---|
| **RQ1** | Can the VLM perceive the relevant cues? | Per-cue AUC against ground truth. **Person-centric** (walking, looking): full frame vs pedestrian crop. **Scene-centric** (crosswalk, signal, intersection): full frame vs context-preserving scene crop. Both by apparent pedestrian scale |
| **RQ2** | Can it predict crossing from correct cues? | R1 / R1-GBT / R1-text vs R2 |
| **RQ3** | Does explicit cue-mediated prediction beat end-to-end? | R0 vs R3, R4; and R4 vs R2 |

| ID | Information | Predictor | Name (use these in the paper) |
|---|---|---|---|
| R0 | Video + speed text (pilot C1) | VLM, zero-shot | End-to-end |
| R1 | Oracle cues + speed + geometry (numeric) | Logistic regression, supervised (PIE train) | **Supervised oracle-cue reference** (not "cue ceiling") |
| R1-GBT | same | Gradient-boosted trees (depth ≤ 3) | Nonlinear sensitivity check on R1 (interactions such as looking × walking) |
| R1-text | **The exact oracle-cue text** given to the VLM in R2 | LR on a frozen sentence embedding of that text | Checks whether the text representation itself loses information |
| R2 | Oracle cue text + speed text | VLM language side, zero-shot | **Oracle-cue VLM prediction** |
| R3 | VLM-perceived cue probabilities | The R1 logistic regression (fixed, trained on oracle cues) | Perceived-cue supervised prediction |
| R4 | VLM-perceived cues as text (same template as R2) | VLM language side, zero-shot | **Cue-mediated VLM prediction** |

**Reported gaps (operational names)**

| Gap | Name | Does not mean |
|---|---|---|
| R1 − R2 | Oracle-to-VLM gap | A pure reasoning loss: it mixes supervised vs zero-shot, LR vs LM, and representation |
| R1-text − R2 | Same information and text, supervised vs zero-shot | The cleanest available estimate of the VLM's prediction shortfall given correct cues |
| R2 − R4 | **Perception cost within the language pipeline** | Same template and predictor; only the cue source differs. This is the cleanest perception estimate |
| R1 − R3 | Perception cost under a fixed supervised predictor | — |
| R4 − R0 | Explicit cue-mediated prediction gain | That modularity itself causes the gain: input format changes too |

## 3. Cues

There are two categories: **pedestrian behaviour** (the person) and **infrastructure** (the scene). These are the cues PIE annotates and the literature names as primary crossing determinants (gaze, posture, crosswalk structure). They are chosen because ground truth exists for them, not because they exhaust what predicts crossing.

| Cue | Category | Ground truth (from the observed 16 frames only) | VLM question (to be matched to the annotation guideline) | View comparison |
|---|---|---|---|---|
| Walking | person | `action` = walking in ≥ 8 of 16 frames | "Is the person in the red box walking?" | full vs pedestrian crop (2× box, native resolution) |
| Looking | person | `look` = looking in ≥ 1 frame | wording fixed after checking the `look` definition | full vs pedestrian crop |
| Crosswalk | scene | `designated` | "Is there a marked pedestrian crossing where this person is?" | full vs scene crop (6× box, centred, clipped) |
| Signal | scene | `signalized` | "Is the crossing here controlled by a traffic light?" | full vs scene crop |
| Intersection | scene | `intersection` | "Is this an intersection?" | full vs scene crop |

`cross` is never used. Speed and box geometry go to every variant as text or features, with and without them as a sub-analysis.

**Scale analysis (RQ1).** Per-cue AUC by box-height tercile. The claim is *recognition varies with apparent pedestrian scale*. Box height also reflects posture, occlusion and truncation, so this is not a causal distance effect.

## 4. Hypotheses (confirmatory, frozen before PIE test)

- **H1:** R1 ≥ 0.80 on test. *The pilot's feasibility gate uses 0.75 on val; that gate is not this hypothesis.*
- **H2 (person-centric only):**
  - looking AUC at full frame < 0.65;
  - pedestrian crop − full ≥ 0.10 for looking;
  - walking AUC > looking AUC.
- **H3:** R2 − R4 > 0 (perception cost within the language pipeline). R1 − R2 is reported as a descriptive gap.
- **H4:** R4 − R0 ≥ 0.05 (cue-mediated gain).
- **H5 (association):** person-cue AUC increases across box-height terciles.

**Statistics.**
- Clip-cluster bootstrap is primary, with track bootstrap and DeLong as sensitivity checks.
- Holm correction over H1–H5.
- Identical tracks, labels and windows in every condition.
- The train/val/test clip split is checked for zero clip overlap.

## 5. Prior work and what is new

**Huang et al. 2024 (GPT-4V, JAAD).** Read through the arXiv version via a tool's summary.
- 194 sequences, 10 frames, refined behaviour definitions.
- Current-frame AUC: crossing 65.1, **action 62.0, looking 56.6**. Looking F1 is 38.9; future-looking precision is as low as 8%.
- Crossing and action accuracy rise with pedestrian size, passing 60% above about 1% of image area. Looking stays low and high-entropy at all sizes.
- No per-bin numbers, and no crop or oracle arm.
- **Implication:** H2's "looking is hard" is a *replication* on open models and PIE. Our new parts are ground-truth AUC per cue, the crop-vs-full test of whether resolution is the cause, and the scene-cue split.

**PedVLM / PedPrompt (Munir 2025).** Not read in full; the IEEE PDF could not be opened here.
- Per the abstract and the Consensus report, it serialises annotated cues (crosswalk, gaze, gesture, nodding, signal) into prompts for a trained CLIP + T5 model.
- To confirm from the full text: whether test-time prompts contain ground-truth cues. If they do, its results are themselves an oracle-text condition. That would be a related precedent we must cite and contrast with, as a trained model without a visual-vs-oracle swap.

**PedestrianQA (Mishra 2026).** Verbalises all ground-truth annotations to generate QA and rationales; no diagnostic swap.

**Prism (NeurIPS 2024).** Generic perception/reasoning decoupling with no ground truth for the intermediate step.

**Theodoridis et al. 2026 (TMLR).** Synthetic counterfactual images and linear probes, separating perceptual from cognitive failure; distance degrades encoding.
- **Our difference:** real dashcam behaviour cues with human labels; an oracle-cue prediction arm; and a link to a downstream safety prediction.

**Consensus check (5 Dec 2026):** no study found that swaps visual input for ground-truth behaviour text to separate perception from prediction errors.

**Claim wording.** Do *not* write "first" in the abstract. Use: *"a ground-truth-anchored diagnostic decomposition of zero-shot VLM crossing prediction into cue perception and cue-based prediction."*

## 6. Execution order (staged; stop at any failed step)

| Step | What | Cost | Gate |
|---|---|---|---|
| S0 | **Annotation semantics.** Read PIE's annotation guide and `pie_data.py`: `look` target, per-frame `action`, `designated` scope, `signalized` scope, value coding. Fix the VLM question wording to match | ½ day | Every cue has a written definition matched to its question |
| S1 | Oracle-cue table for train (843) and val (239). Check the clip split. Spot-check 20 tracks by eye | ½ day, CPU | — |
| S2 | **R1, R1-GBT** on val | minutes, CPU | Feasibility: R1 ≥ 0.75. Below that, **stop** |
| S3 | **R2 + R1-text** on val (text-only passes, both answer orders, ± speed) | < 1 GPU-h | — (descriptive) |
| S4 | **Small perception pilot:** walking + looking, full vs pedestrian crop, 80 val tracks | ~1 GPU-h + crop extraction (re-download 11 clips, CPU) | Crops show the right person. Scores vary (SD > 0.3) |
| S5 | Full RQ1 on val: 5 cues, person and scene views | 3–5 GPU-h | — |
| S6 | R3, R4 on val → pilot report → freeze the hypotheses | < 1 GPU-h | Pilot finding: ≥ 1 of \|R2 − R4\| ≥ 0.05, \|R4 − R0\| ≥ 0.05, looking crop − full ≥ 0.10. Otherwise fall back to the audit's negative paper |
| S7 | Main study on PIE test: Qwen2.5-VL-3B + InternVL3-2B; Qwen2.5-7B-Instruct as text-only control for R2/R4; JAAD-beh replication of RQ1 person cues + R2/R4 | 15–20 GPU-h | — |

## 7. Outputs

- **Fig 1:** R0–R4 (+ R1-GBT, R1-text) with CIs per model, grouped visually into *perception* (R2 → R4, R1 → R3) and *prediction* (R1 → R2) gaps.
- **Fig 2:** per-cue perception AUC. Person cues full vs pedestrian crop; scene cues full vs scene crop; × scale tercile.
- **Table 1:** cue → crossing direction: LR coefficient sign vs the sign of the VLM's score change when that cue's text is flipped (R2).
- **Table 2:** published zero-shot VLM PID numbers vs baselines (from the audit), as motivation.

## 8. Open items

- PedVLM full text: is the test-time prompt built from ground-truth cues?
- PIE annotation guide: the exact `look`, `designated` and `signalized` definitions.
- If the R1 feasibility gate fails, the cue set is too weak for the diagnosis. Check that first: it costs minutes.
