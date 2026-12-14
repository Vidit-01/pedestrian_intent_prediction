# Agent prompt: "Seeing or Reasoning?" study on PIE (run end to end)

You are continuing an existing project. The repo already contains the PIE-val VLM audit pilot. It includes:
- `fast_setup.py` v2, `samples.jsonl`;
- `outputs/full-qwen-w672/`, with scores for conditions C1–C6 and a B-LR baseline;
- `ingest.py`, `deviations.md` (D1–D13), `pilot_report.md`.

Reuse that code and data. Do **not** redo the audit.

Read these files first, in this order:
1. `perception_vs_reasoning_idea.md` (the study: R0–R4, cues, RQ1–RQ3);
2. `geometry_hard_split.md` (the hard/easy lens);
3. `outcome_proof_paper_plan.md` (analysis rules and outcome table).

If anything below conflicts with them, **this prompt wins**.

## Ground rules

1. **PIE test (set03) is untouched until step F (freeze) is committed.** No test frames, scores or labels are looked at before then, except building the sample list.
2. **There are no result-based kill gates.** Only *data-validity* checks can stop you. If a result is surprising, record it and continue.
3. **Every departure from this prompt** goes into `deviations.md` as D14, D15, …, with its reason.
4. **Scoring:** `s = log P(Yes) − log P(No)` from logits, never parsed text.
   - Both answer orders; use their mean.
   - **Final norm + lm_head in fp32** on top of the fp16 backbone (log this as D14). Re-check determinism: |Δs| < 1e-3 on 10 repeat passes.
5. **Statistics:**
   - AUC with a clip-cluster bootstrap (primary, 2,000 resamples);
   - track bootstrap and DeLong as sensitivity checks;
   - always report n, positives, clips and positive rate.
6. **Compute:** Kaggle T4 for VLMs (shard by track id, 2 sessions in parallel); CPU for everything else. Commit configs, model revisions and seeds in `config.yaml`.
7. **Naming in all outputs:**
   - "supervised oracle-cue reference" (R1);
   - "oracle-to-VLM gap" (R1 − R2);
   - "perception cost within the language pipeline" (R2 − R4);
   - "cue-mediated gain" (R4 − R0);
   - "apparent scale" (box height).

   Never write "reasoning loss", "cue ceiling", "modularity" or "distance effect".

---

## Stage A: annotation semantics (CPU, ~½ day) — **data-validity gate**

A1. From the PIE annotation docs and `pie_data.py`, write `cue_definitions.md`. For each of `action`, `look`, `gesture`, `designated`, `signalized`, `intersection`, `num_lanes`, `traffic_direction`, record:
- exact meaning;
- value coding;
- per-frame or per-track;
- what `look` is directed at.

A2. Fix the five cues, computed only from the 16 observed frames:

| Cue | Rule |
|---|---|
| walking | `action` = walking in ≥ 8 of 16 frames |
| looking | `look` = looking in ≥ 1 frame |
| crosswalk | `designated` |
| signal | `signalized` |
| intersection | `intersection` |

Write each VLM question so that it matches the annotation meaning exactly. Never use `cross`.

A3. Build `cues_{train,val}.csv`: track id, clip, label, 5 cues, the B-LR features, and box height.
- Print each cue's prevalence and missing count.
- Spot-check 20 val tracks against the QA contact sheets.
- Confirm zero clip overlap between train, val and test.

**Stop and report only if** a cue's annotation is missing for more than 20% of tracks, or its meaning can't be matched to a visual question. In that case, drop that cue and log it.

## Stage B: geometry-hard split + CPU references (CPU, ~½ day)

B1. **Geometry model G** = the pilot's B-LR (10 features).
- Get cross-fitted probabilities for train and val tracks by leave-one-clip-out over train + val.

B2. **Hard set H:** |p_G − 0.5| < 0.25, **or** misclassified at the threshold maximising balanced accuracy on train out-of-fold scores. **Easy set E** is the complement.
- Sensitivity variant: the bottom 30% by per-track log-likelihood of the true label.
- Print n, positives and clips for H and E.

B3. On val, for H, E and all tracks, report AUC with CIs for:
- R1-cues (LR on the 5 cues only);
- R1-full (cues + G features);
- R1-GBT (gradient-boosted trees, depth ≤ 3, cues only and full);
- G alone (all and E only; on H it is chance by construction, so never use it as a comparison there);
- incremental AUC(G + cues) − AUC(G) on all tracks and on H.

All of these are trained on train only.

B4. Re-slice the existing pilot scores C1–C6 (Qwen-3B, 672 px) by H and E. Report AUC per slice. No new GPU work.

B5. Write `stageB_report.md`. This decides the framing but does **not** stop the study.

## Stage C: prediction from oracle cue text (GPU, val, < 1 GPU-h)

C1. **Template.** One fixed text template stating the five oracle cues in plain sentences, plus an optional speed sentence (same wording as the pilot), then the pilot's crossing question.
- No image; the image tokens are omitted. The text must be identical across models except for the chat format.

C2. **R2:** Qwen2.5-VL-3B (language side, text-only input) on val, both orders, speed on/off.

C3. **R1-text:** take a frozen sentence embedding of the exact R2 cue text (e.g. `all-MiniLM-L6-v2`), train an LR on train, evaluate on val.

C4. **Cue-flip sensitivity.** For each cue, flip only that cue's sentence and record the mean Δs (paired). Compare its sign with the R1 LR coefficient's sign.

## Stage D: perception (GPU, val)

D1. **Crops.** Extend `fast_setup.py` to also save, at **native resolution**:
- a person crop, 2× the box (resized so the long side is 336);
- a scene crop, 6× the box, centred, clipped to the frame (long side 672).

Re-download the 11 val clips one at a time (CPU notebook). Write QA sheets for 20 tracks.
- **Validity gate:** crops contain the target in all 16 frames.

D2. **Small pilot** (80 val tracks, stratified): walking and looking × {full 672, person crop} × 2 orders.
- Check SD(s) > 0.3 and no NaNs. If SD < 0.3, log it and continue.

D3. **Full val perception:**
- walking, looking × {full, person crop};
- crosswalk, signal, intersection × {full, scene crop};
- × 2 orders;
- Qwen2.5-VL-3B.
- Per-cue AUC against the oracle label, with CIs, by box-height tercile and by H/E.

D4. **R3:** apply the Stage-B R1-cues LR (trained on oracle cues) to the perceived-cue probabilities σ(s) from the best view per cue. The best view is chosen on val and frozen.

D5. **R4:** the R2 template filled with perceived cues (stated as "yes"/"no" at threshold 0 on the mean s), same model, both orders, speed on/off.

D6. Write `stageD_report.md`: the full R0–R4 table on val (all / H / E), plus the per-cue perception table.

## Stage F: freeze (commit before any test scoring)

`prereg.md` containing:
- the prompts;
- crop parameters;
- best view per cue;
- cue definitions;
- G, H and E definitions;
- R1–R4 definitions;
- the model revisions;
- the analysis script `analysis.py`, run end to end on val outputs;
- the outcome table from `outcome_proof_paper_plan.md` §3;
- the confirmatory estimands:
  - (i) per-cue perception AUC;
  - (ii) R2 − R4;
  - (iii) R1-cues − R2;
  - (iv) R4 − R0;
  - (v) incremental AUC of oracle cues, perceived cues and the VLM score over G, on all tracks and on H.

Commit, and record the commit hash in `pilot_report.md`.

## Stage T: PIE test (run once)

T1. Generate the set03 sample list with the same code. Build cues, crops and frames (CPU, 19 clips). Run the same validity checks.

T2. Run on test, sharded on Kaggle:
- **Qwen2.5-VL-3B and InternVL3-2B:**
  - end-to-end C1–C6 (R0 and the audit conditions);
  - perception (D3 grid);
  - R2, R4.
- **Qwen2.5-7B-Instruct** (4-bit if needed): R2, R4, text only.
- **CPU:** R1-cues, R1-full, R1-GBT, R1-text, R3, G, H/E slices, incremental AUCs.

T3. Run `analysis.py` unchanged. Any later analysis is labelled **exploratory** in the outputs.

## Deliverables

- `results_test.md`:
  - every frozen estimand with clip-cluster CIs, plus track-bootstrap/DeLong;
  - all / H / E;
  - both VLMs;
  - which row of the outcome table the results match, chosen by the frozen rules.
- **Figures** (PNG):
  - Fig 1: R0–R4 (+ R1 variants) per model, all vs H.
  - Fig 2: per-cue perception AUC by view × apparent-scale tercile.
  - Fig 3: incremental AUC over G on H.
- **Tables:** cue-flip sign agreement, and data/split statistics.
- `deviations.md` updated; `config.yaml`, `prereg.md` and every score file committed.
- A 10-line summary at the top of `results_test.md`: numbers only, no spin.

## Report back to me after each stage

Write 5–10 lines with the key numbers and any deviation. Do not wait for approval between stages unless a **data-validity** check fails.
