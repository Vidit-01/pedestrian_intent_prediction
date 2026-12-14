# Agent prompt: cross-family replication with InternVL (small + 8B)

## Purpose

Answer the reviewer question "is this Qwen-specific?". Run the frozen main-study pipeline on a second VLM family, plus two cheap add-ons that test the paper's later findings.

**Model choice: confirm before anything else.**
- There is no "InternVL 3B". The families are InternVL3 (1B, 2B, 8B, 9B, 14B, …) and InternVL3.5 (1B, 2B, 4B, 8B, …).
- **Default pair: `OpenGVLab/InternVL3-2B` and `OpenGVLab/InternVL3-8B`.** Their language models are Qwen2.5-based, which makes them the closest match to the Qwen2.5-VL 3B/7B pair. InternVL3-8B also appears in PedestrianQA's zero-shot table.
- If I meant InternVL3.5 (4B + 8B), I'll say so. Don't switch on your own.
- Record the exact Hugging Face revision hashes. Run with `trust_remote_code`, pinned.
- **Wording for the paper:** "a different vision encoder (InternViT) and training recipe". Not "a fully independent family", since the language model is Qwen2.5.

**Priority: 8B first, then the small model.** If budget runs short, the 8B alone answers the question.

## Ground rules

- **The frozen pipeline, unchanged, except where this prompt says so:**
  - prompts, cue definitions, both answer orders, the speed sentence (C1) and no-speed (C2);
  - the 3-level control rule as primary;
  - fp16 with an **fp32 copy of the output layer (D14)** and the frozen NaN retry (D12);
  - analysis code `src/analysis.py` at commit `48b16c8`.
- Work in `internvl/`. Log deviations as IV-01, IV-02, …. One freeze addendum per model.
- **PIE only.** No JAAD and no calibration families beyond the frozen ones.
- Use whichever Kaggle accounts are free; don't touch running kernels (CBH, SCR-PM).
- **Report and stop at:**
  1. after Stage 0 (smoke and cost);
  2. after each model's freeze addendum (Stage 1);
  3. after the final analysis (Stage 3).

---

## Stage 0 — smoke test and cost (per model; 10 PIE val tracks)

1. **Loading:**
   - fp16 on 2×T4 (8B) or one T4 (small), `device_map="auto"`, sdpa attention;
   - weights cached in `/kaggle/tmp`;
   - report memory per GPU after load and at peak.
2. **Frame input (fix and log it):**
   - InternVL tiles images dynamically. Set **one tile per frame** (`max_num=1`, no thumbnail) at the model's native tile size (448×448).
   - Pass the 16 frames with InternVL's standard video prompt format (`Frame1: <image>` … `Frame16: <image>`).
   - Crops (person, scene) and the full frame go in the same way.
   - Log the exact preprocessing and the visual-token count per pass.
   - The aspect-ratio change from 672×378 to 448×448 is a model-specific input difference. Log it.
3. **Answer tokens:** find the token IDs for "Yes" and "No" (and their space-prefixed variants) in InternVL's tokenizer.
   - For 3 tracks, print the top-5 next tokens and their probabilities for one perception, one R2 and one R0 prompt. "Yes" and "No" must be among them.
   - s = log P(Yes) − log P(No), averaged over both answer orders.
4. **Precision:** InternVL defaults to bf16, which T4s don't support.
   - Count NaN/inf per job type, and whether the D12 fp32 retry clears them.
   - If more than 5 % of passes need the retry, report it before continuing.
5. **Determinism:** re-run 5 tracks in the same session and in a fresh session, and report the largest |Δs|.
6. **Text-only prompts (R2, R4):** confirm InternVL runs them with no image and that the chat template is correct.
7. **Cost:** seconds per pass by job type. Project the GPU-hours for Stages 1–2 per model, using the 3B job counts:
   - val: perception (all views), R2, R4, R0;
   - test: TD3 13,880, TC as needed for R2 + cue-flip, TD5 2,776, TR0 2,776;
   - plus the add-ons A1 and A2.

**Stage 0 report, then stop.**

## Stage 1 — validation and freeze addendum (per model)

- Run the frozen val pipeline: perception for every cue in all candidate views, R2, R4(a) and R0 (C1, C2).
- **Choose the view per cue on this model's val**, by the same rule as for Qwen.
- Write `internvl/frozen_<model>.json` (commit before any test pass) with:
  - the model revision and the views;
  - the preprocessing (tiles, size, frame format);
  - the answer-token IDs;
  - a statement that everything else stays as frozen for Qwen (prompts, cues, control rule, combiners, U30 cut-off, analysis code, outcome rules);
  - any val observation that could matter later, for example a cue almost never answered "yes". Record it, but don't act on it.

**Report the addendum, then stop.**

## Stage 2 — test runs (per model, PIE test, 694 tracks)

1. **Main pipeline:** perception (frozen views), R2 + cue-flip variants, R4(a), R0 (C1, C2). The frozen job builders, with only the model changed.
2. **Add-on A1, walking sentence (the walk-pilot text route):**
   - In one run: C0 (R0-C2 prompt), PT-walk and PT-stand, both orders, all 694 tracks.
   - Conditions: T1 (own annotated label), TS (another track's label from the same clip; seeds 0–4, seed 0 primary) and TF (flipped).
   - This tests whether the "direct answer responds correctly to a walking statement" result holds in another family.
3. **Add-on A2, soft readout on native scores (descriptive):**
   - SCR-native on this model's native perception scores. The reader is fitted on **val** (the only non-test split with scores), as for SCR-native-7B.
   - CPU only; no new passes.

**Health:** NaN after retry = 0, all jobs scored, the determinism check, the GPU id logged per pass.

## Stage 3 — analysis

1. **The frozen analysis** (`src/analysis.py`, `48b16c8`) per model, with its freeze addendum:
   - every estimand (P1, S1, the cue-use gap with speed off, R4 − R0, …);
   - perception per cue (AUC, yes-rate vs prevalence, Brier);
   - the control confusion matrix;
   - the cue-flip table, including whether "looking means crossing" appears again;
   - P1 by size tercile;
   - leave-one-clip-out;
   - the outcome row.
2. **Add-on results:**
   - A1: T1 − C0 and T1 − TS (Holm over the two, as in the walk pilot); TF − C0 and TS − C0 as diagnostics.
   - A2: SCR-native − R0-C2 and SCR-native − R3(a) (descriptive).
3. **Cross-model table:** Qwen-3B, Qwen-7B, InternVL-small and InternVL-8B side by side on PIE test. Rows:
   - G, R1, R0 C1 and C2, R2, R4, R3;
   - P1, S1, the cue-use gap, the outcome row;
   - walking and signal perception AUC and yes-rate;
   - the looking cue-flip;
   - P1 for small pedestrians;
   - T1 − C0.
4. **Write-up:** `internvl/results_internvl.md`, plus a new section in RESULTS_OVERALL.md in the same step-by-step style as §19.

**Report, then stop.**

## What the results mean (copy into each freeze addendum)

| Pattern across 4 models | Paper reading |
|---|---|
| S1 > 0, walking the costliest cue, the small-pedestrian concentration, and "looking means crossing" all repeat in InternVL | The diagnosis is not Qwen-specific |
| InternVL shows a different costly cue or no perception cost | Report it; the diagnosis depends on the model, and the swap method is what reveals it |
| T1 − C0 > 0 in InternVL | The walking-statement response generalises across families |
| InternVL's yes/no answers are miscalibrated but its ranking is good (like Qwen-7B) | Supports the readout-failure story and motivates CBH for this family (follow-up) |

## Budget

If Stage 0 projects more than about 15 GPU-hours per model, give me the split and wait. Drop the small model before cutting anything from the 8B run.
