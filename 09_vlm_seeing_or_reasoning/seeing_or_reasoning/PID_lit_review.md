# Zero-shot and fine-tuned VLMs for pedestrian crossing intention: in-depth review (v2, Dec 2026)

## The question

Do VLM papers on pedestrian crossing intention (PID) show that the models use the pedestrian in the image? Or could the reported scores come from:
- ego-speed text,
- the label prior, and
- metric choices?

## Bottom line

- **None of the 9 VLM/LLM PID papers read here runs an image-free condition.** The ablations that exist (OmniPredict, BF-PIP, Azarmi, EgoCross) always keep at least one image.
- **Wherever speed or ego-motion text is ablated, it gives the largest or second-largest gain:** Azarmi +10 pts, BF-PIP +5–9, OmniPredict +8, EgoCross best single context.
- **Several headline numbers sit at or below trivial baselines:**
  - Two PedestrianQA rows are arithmetically an always-"cross" predictor on all four datasets.
  - VLMPed-CoT reports zero-shot Qwen2.5-VL-3B predicting almost everything positive.
  - OmniPredict (0.67) and BF-PIP (0.73) on JAAD-beh are at or below the share of crossers in JAAD-beh (≈0.72 overall), if the test split mirrors it.
- **In trained (non-VLM) models, the "speed helps" result is partly a sampling artefact** ([Shekh 2026](https://doi.org/10.3390/vehicles8120324), abstract only). Under phase-matched sampling, no speed comparison stays significant.
- **"PID benchmarks have shortcuts" is old news** (Achaji 2022, bbox-only ≈ SOTA). **"Driving VLMs answer without images" is also known** (DriveBench). **The open gap:** a controlled cue attribution of VLM PID, with blind, speed-only and pedestrian-masked arms, threshold-free metrics and sampling controls.

---

## 1. Zero-shot / prompted VLM PID papers

### 1.1 Huang et al. 2023, *GPT-4V Takes the Wheel*
[arXiv 2311.14786](https://doi.org/10.48550/arXiv.2311.14786); read via a tool's account of the full text.

**Setup**
- GPT-4V via the API, temperature 0, 5 runs per prompt.
- JAAD, 194 sequences after removing small pedestrians.
- 10 past frames, red box on the target. Asks about current behaviour and the next 5 frames.
- **No speed input.**

**Results**
- Future crossing: acc 57.0, AUC 61.3, F1 65.9, P 82.8, R 54.7.
- The high-precision / low-recall pattern repeats for "action": P 95–96, R 68.

**Stated failures**
- Small pedestrians.
- Relative motion: it mistook ego-motion-induced lateral shift for crossing.
- Prompt-wording sensitivity, even at temperature 0.

**No ablation of any input.** This is the "GPT4V-PBP" baseline that later papers beat.

### 1.2 Ham et al. 2024/2026, *OmniPredict*
NeurIPS 2024 AFM workshop; journal version [Ham et al. 2026, Comput. Electr. Eng.](https://doi.org/10.1016/j.compeleceng.2025.110741); read via a tool's account of the full text.

**Setup**
- GPT-4o (2024-05-13), zero-shot, on **JAAD-beh**, 16 frames.
- Inputs: scene image (SC), local-context crop (LC), bounding box text (B), ego-speed text (ES).

**Leave-one-out ablation (crossing; ACC / AUC / F1)**

| Configuration | ACC | AUC | F1 |
|---|---|---|---|
| Full | 0.67 | 0.65 | 0.65 |
| − scene | 0.58 | 0.55 | 0.55 |
| − local crop | 0.63 | 0.61 | 0.62 |
| − bbox | 0.61 | 0.59 | 0.58 |
| − speed | 0.59 | 0.63 | 0.57 |

- So speed is worth about as much as the scene image.
- **No configuration without any image.**

**Reporting problems**
- The text reports the full model as 0.71 / 0.70 / 0.76, which conflicts with the table.
- Test n is not reported. JAAD-beh overall is 495 crossing vs 191 not.
- "Probabilities" are implied but not exposed; answers come from a fixed sentence template.

**Implication.** On JAAD-beh, an always-cross predictor scores ≈0.72 accuracy if the test split matches the overall rate. That is above OmniPredict's 0.67.

### 1.3 Azarmi, Rezaei & Wang 2025
[IV 2025](https://doi.org/10.1109/iv64158.2025.11097349); arXiv 2507.04141, read in full from the LaTeX source.

**Setup**
- GPT-4V, a GPT-4 mini model, LLaVA-Next 3B/7B.
- 16 frames with timestamps and a red box.
- JAAD (126 test), PIE (719), FU-PIP (94).

**Prompt optimisation**
- APE (Automatic Prompt Engineer) over hierarchical prompt pools.
- Scored on the **validation sets of all three datasets** (M = 365, T = 40).
- Best-prompt validation accuracy by level:

| Prompt level | Accuracy |
|---|---|
| Role only | 0.54 |
| + posture cues | 0.62 |
| + numeric speed | 0.64 |
| + descriptive speed | 0.70 |
| + time-conscious speed | 0.72 |

- **Speed steps = +10 points; posture = +8.**

**Test results**
- GPT-4V on PIE: acc 0.81 / AUC 0.74 / F1 0.73.
- AUC ≈ F1 ≈ P ≈ R in most VLM rows, which suggests AUC from hard labels.

**Gaps**
- No blind or speed-only arm.
- No prevalence reported.
- "Ego speed" text is written from ground-truth OBD (PIE) or driver-behaviour tags (JAAD).

### 1.4 Zambare et al. 2025, *BF-PIP*
[AIBThings 2025](https://doi.org/10.1109/aibthings66987.2025.11296187); arXiv 2507.21161, read via a tool's account of the full text.

**Setup**
- Gemini 2.5 Pro on continuous video clips, JAAD-beh.
- Inputs: unannotated video (UV) / annotated video (AV), bbox text (BB), speed (S).

**Ablation (8 configurations)**
- UV 0.65 → UV+S 0.70.
- AV 0.64 → AV+S 0.73.
- Adding BB *lowers* accuracy.
- **Every configuration includes video.**

**Signs of a positive-heavy test set**
- Precision is 0.95–0.97 in every row; recall is 0.53–0.69.
- Best accuracy 0.73 ≈ the JAAD-beh crossing share.

**Unreported**
- Test n and class balance.
- How the 5 runs per instance are combined.
- Answer parsing.

### 1.5 Li et al. 2026, *EgoCross*
[arXiv 2606.09142](https://doi.org/10.48550/arXiv.2606.09142); read via a tool's account of the full text.

**Setup**
- Egocentric VR shared-space data: the pedestrian's own view, not dashcam.
- 2 s clips, cross/yield label, **randomised option order**.

**Results**
- Best zero-shot (Qwen2.5-VL-7B): 0.632 acc / 0.579 macro-F1, vs majority 0.567 / 0.362.
- Ego-motion text alone: 0.653 / 0.641.
- Multi-step CoT collapses to "yield" (macro-F1 0.371).
- LoRA-fine-tuned Qwen3-VL-2B: 0.777 / 0.773, vs CLIP+Transformer 0.727.

**No text-only or no-video arm.** Also a mismatch: the abstract says 14.5% / 9% gains, while the table differences are about 5 points.

## 2. Fine-tuned VLM PID papers

### 2.1 Mishra, Gangisetty & Jawahar 2026, *PedestrianQA*
ICRA 2026, [arXiv 2605.24562](https://doi.org/10.48550/arXiv.2605.24562); Table III read via a tool's transcription of the PDF.

**Setup**
- QA dataset (Claude-generated rationales) over PIE / JAAD / TITAN / IDD-PeD.
- 0.5 s observation, TTE 1–2 s. 10,251 train / 4,059 test.
- LoRA on Qwen2.5-VL-3B.

**Key finding.** The **Dolphins-9B and Qwen2.5-VL-3B zero-shot rows are identical on all 8 cells**, and every pair satisfies F1 = 2·acc/(1+acc):

| Dataset | Acc | F1 | 2·acc/(1+acc) |
|---|---|---|---|
| PIE | 0.667 | 0.800 | 0.800 |
| JAAD | 0.554 | 0.713 | 0.713 |
| TITAN | 0.072 | 0.134 | 0.134 |
| IDD-PeD | 0.084 | 0.155 | 0.155 |

So both models answer "cross" for every sample, and accuracy equals the positive rate of each test set.

**Fine-tuned rows**
- "Ours (JAAD)" reproduces the same numbers on JAAD, TITAN and IDD-PeD.
- "Ours (PIE)" is the same to the third decimal on PIE and TITAN.
- **Fine-tuning on PIE or JAAD alone did not move the model off the constant prediction.**
- The best overall row (All datasets: acc 0.783, F1 0.542) is driven by TITAN and IDD-PeD, where negatives dominate.

**Gaps**
- Positive rates are not reported; they are recoverable from the constant rows.
- Answer parsing not described.
- No blind, ego-speed or calibration analysis.

### 2.2 Ling et al. 2026, *VLMPed-CoT*
[Commun. Transp. Res.](https://doi.org/10.26599/commtr.2026.9640009); read via a tool's account of the full text.

**Setup**
- Qwen2.5-VL-3B with LoRA.
- Gemini-2.5 CoT distillation (6,200 rationales), then answer-only fine-tuning (13,383).

**Inputs**
- One scene image + 8 pedestrian crops + bbox and speed **as text**.
- JAAD speed is "estimated" and scaled ×10.
- Standard Kotseruba splits.

**Fine-tuned results (acc / F1)**

| Dataset | Acc | F1 |
|---|---|---|
| PIE | 0.90 | 0.82 |
| JAAD-beh | 0.82 | 0.84 |
| JAAD-all | 0.90 | 0.74 |

**Zero-shot Qwen2.5-VL-3B without CoT**
- **Predicts almost everything as positive.** PIE acc 28.4%, JAAD-all 17.7%, roughly the positive rates.
- CoT raises PIE to 41.5% but lowers JAAD-beh (62.6 → 53.5).

**Gaps**
- No blind, no-image, no-speed or no-scene ablation.
- Single split and single seed.

### 2.3 Not read in full (abstract only)
- [PedVLM, Munir et al. 2025](https://doi.org/10.1109/ojits.2025.3554387) (not read in full): CLIP + T5 with optical flow, fine-tuned, PedPrompt QA. No arXiv copy found.
- [PedX-LLM, Pu et al. 2026](https://doi.org/10.48550/arXiv.2601.00694) (not read in full): LLaVA-extracted scene text into LoRA-LLaMA-2. Different task (site-level crossing behaviour). The vision module adds only +2.9 balanced accuracy.
- [Ashayer et al. 2026](https://doi.org/10.48550/arXiv.2603.19533) (not read in full): on PSI 1.0, structured non-visual features beat VLM-embedding models (F1 0.90, AUC 0.94, MCC 0.78). Indirect support for "the visual channel is not where the signal is".

## 3. Evaluation-validity literature (non-VLM)

### 3.1 Kotseruba, Rasouli & Tsotsos 2021
[WACV](https://doi.org/10.1109/wacv48630.2021.00130); read via a tool's account of the full text.

**Protocol (the standard)**
- Observation 16 frames, TTE 30–60 frames.
- Overlap 0.6 (PIE) / 0.8 (JAAD).
- PIE: test set03 (719 tracks). JAAD: 117 test clips.
- PIE overall: 1,322 non-crossing vs 512 crossing.

**Findings**
- JAAD-all's extra non-crossers raise scores 10–20% without helping hard cases.
- PIE accuracy drops up to 20% from TTE 30 → 60.
- **No speed-only ablation.**
- PCPA visual ablations differ little: box 0.86 / local context 0.87 / scene 0.88 acc on PIE.

**Caveat.** The tool's transcription of the JAAD-beh/all track counts per split looked garbled. Check the PDF.

### 3.2 Achaji et al. 2022
[IV](https://doi.org/10.1109/iv51971.2022.9827084); read via a tool's account of the full text.
- A **bbox-only** Transformer reaches 0.88–0.91 acc / 0.85–0.91 AUC on PIE, ≥ PCPA with images.
- PCPA retrained on boxes only collapses (0.48 acc).
- A human study with masked boxes gets about 70%.
- The authors suspect a PIE bias.

### 3.3 Shekh et al. 2026, *Temporal Validity, Sampling Bias, and Controlled Evaluation*
[Vehicles](https://doi.org/10.3390/vehicles8120324) (not read in full; abstract and metadata only).

**Audit of observation windows**
- Share of positive samples containing ≥1 crossing-annotated frame: 67.9% (PIE), 93.0% (JAAD), 81.3% (IDD-PeD).
- Even after fixing this, the classes differ in temporal position within the track.

**Controlled experiments (PIE)**
- Four bbox models with and without speed.
- Speed adds up to +0.219 PR-AUC under event-anchored sampling.
- **No speed effect remains significant after phase matching.**
- A smaller ROC-AUC gain returns under bin matching.
- No VLMs.

**This is the most important paper for our design.** Speed's value may be an artefact of where windows sit relative to the event. A VLM speed-text gain may be the same artefact.

### 3.4 Others
- Younes et al. 2026 ([AIBThings](https://doi.org/10.1109/aibthings71029.2026.11771170), not read in full): JAAD label construction is inconsistent for pre-event windows; proposes a revised protocol.
- [Gesnouin et al. 2022](https://doi.org/10.1109/iv51971.2022.9827083) (not read in full): SOTA predictors generalise poorly across datasets.
- PSI benchmark ([arXiv 2112.02604](https://doi.org/10.48550/arXiv.2112.02604), read via a tool's account):
  - Intent is annotator-based, with soft labels; >30% of cases have max disagreement >50%.
  - LMMs (Gemini 2.5 Pro, GPT-4o) are only qualitatively evaluated. Their intent and driving decisions often disagree.
  - DeepSeek R1 "relied on general knowledge".
  - No intent accuracy and no blind control.

## 4. Closest threat outside PID

**[Xie et al. 2025, DriveBench](https://doi.org/10.48550/arXiv.2501.04003)** (ICCV 2025; read via a tool's account of the first part of the full text).
- 12 VLMs, clean / corrupted / text-only.
- Perception MCQ accuracy changes little without an image for several models: GPT-4o 59.0 → 59.5, Qwen2-VL-7B 59.0 → 56.5, Phi-3.5 56.5 → 58.5.
- In behaviour MCQs, ≈78.6% of answers are "Going Straight".
- The authors attribute apparent robustness to **imbalance and weak metrics**.
- **No pedestrian or intent task.**

Reviewers will cite this. Our response: PID-specific, using the PID papers' own speed text, with pedestrian-vs-context masking, logit AUC and sampling controls.

## 5. Consolidated gap

| Control | Huang 23 | OmniPredict | Azarmi 25 | BF-PIP | EgoCross | PedQA | VLMPed-CoT |
|---|---|---|---|---|---|---|---|
| No-image (text/speed only) | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ |
| Remove speed | n/a | ✓ | ✓ (prompt levels) | ✓ | ✓ (ego motion) | ✗ | ✗ |
| Mask target pedestrian | ✗ | ✗ (crop removed, scene kept) | ✗ | ✗ | ✗ | ✗ | ✗ |
| Threshold-free score | ✗ | ✗ | ✗ (AUC from labels) | ✗ | ✗ | ✗ | ✗ |
| Prevalence / majority baseline | ✗ | ✗ | ✗ | ✗ | ✓ | ✗ | ✗ |
| Sampling control (Shekh-style) | ✗ | ✗ | ✗ | ✗ | n/a | ✗ | ✗ |

## Coverage

Except Azarmi 2025, whose source I read directly, the papers marked as read came to me as an automatic summary of their full text, not the text itself. Check exact numbers (OmniPredict Table 7, PedestrianQA Table III, Kotseruba split counts) against the papers before quoting them.

**Asks.** If you can get them, these PDFs would close the gaps:
- [Shekh 2026](https://doi.org/10.3390/vehicles8120324): exact phase-matching procedure and per-model numbers. Our sampling control should copy it. The MDPI page gave only the abstract.
- [PedVLM 2025](https://doi.org/10.1109/ojits.2025.3554387): whether it ablates text or speed inputs.
- [Younes 2026](https://doi.org/10.1109/aibthings71029.2026.11771170): their revised JAAD protocol.
