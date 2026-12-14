# Mechanistic pilot: experiment configuration (frozen before any GPU result)

**Written:** 13 Dec 2026, before the smoke kernel returned and before any extraction, patching or steering result existed.
Anything changed after this point is logged as a deviation (MP-xx) in `deviations_mech.md`.

## 1. Model, code, data

| Item | Value |
|---|---|
| Model | `Qwen/Qwen2.5-VL-3B-Instruct`, revision `66285546d2b821cf421d4f5eb2576359d3770cd3` (the study's `6628554`) |
| Libraries on GPU | transformers 4.51.3, accelerate 1.6.0 (pinned, as in every earlier Qwen-3B kernel); torch = Kaggle image |
| Precision | fp16 weights; fp32 final norm and LM head (D14); deterministic settings (D24): `CUBLAS_WORKSPACE_CONFIG=:4096:8`, cudnn deterministic, TF32 off |
| Weights | frozen throughout; no gradient is ever computed |
| Data | PIE S1 windows (16 frames, 672 px wide, red box on the target), the study's train (843 tracks, 23 clips), val (239, 11 clips) and test (694, 19 clips) splits. Frames and samples come from the existing Kaggle datasets `walk-pilot-s1` (train), `walk-pilot-s1v` (val) and `walk-pilot-test` (test); the samples files are checked by sha256 on GPU (data gate) |
| Cue labels | PIE annotations as in the study: `walking`, `looking`, `crosswalk_C`, `signal_S`, `intersection` (`seeing_or_reasoning/cues_*.csv`) |
| Compute | Kaggle account `siddheshnadkarni242`, 2× T4 per kernel. Budget 10–20 aggregate GPU-hours (= 2 × kernel wall hours) |
| Code | `mech_pilot/src/mech_core.py`, `mech_pilot/src/mech_main.py` (GPU), `mech_pilot/build.py` (meta, kernels), `mech_pilot/analysis/*.py` (CPU) |

## 2. Prompts (all frozen study wording unless marked)

- **Video view:** `full` (whole frame, red box on the target) for every prompt, so one video prefix serves all prompts. The study's frozen best views for walking/looking were person crops; full view was part of the frozen perception grid (D3).
- **Crossing (R0-C2, frozen):** system `You are the perception module of a car with a front-facing camera.`; user = video + `The pedestrian of interest is marked with a red box.` / `Will this pedestrian start crossing the road in front of the car within the next 2 seconds?` / `Options: Yes / No. Answer with one word.` (NY order swaps the options).
- **Cue perception (frozen `PERCEPTION_Q`):** e.g. `Is the person in the red box walking (rather than standing still)?` + options line; one per cue.
- **Score:** s = log P(Yes) − log P(No) at the answer position; both answer orders where stated, averaged.
- **B1 cue sentences (new, minimal pairs; inserted on their own line before `Will this pedestrian`):**

| Cue | Present | Absent |
|---|---|---|
| walking | The pedestrian is walking. | The pedestrian is standing. |
| looking | The pedestrian is watching the car. | The pedestrian is ignoring the car. |
| crosswalk | There is a marked crosswalk here. | There is no marked crosswalk here. |
| signal | There is a traffic light here. | There is no traffic light here. |
| intersection | There is an intersection here. | There is no intersection here. |

  Checked with the model's tokenizer: both versions have the same length and differ in exactly one token, in both answer orders. They replace the study's R2 sentences (which differ in length and cannot be patched position-by-position).

## 3. Token groups and layers

- **Temporal groups.** Qwen2.5-VL merges each 2 consecutive frames into one temporal patch: 16 frames → **8 temporal groups** (t = 0..7 ↔ frames 2t, 2t+1). Single-frame resolution does not exist in this model's token sequence. Smoke check V2 verifies that changing frames 6–7 changes only group-3 embeddings at the LM input.
- **Spatial grid.** 2×2 spatial merge of 14-px patches → one token per 28×28-px cell of the resized frame.
- **person (t):** cells overlapped by the target box in frames 2t or 2t+1, dilated by one cell (8-neighbourhood) = the walk pilot's Site A. **scene (t):** all other cells of group t. **person_pool / scene_pool:** cell-count-weighted mean over the 8 groups. **raw** box cells are logged.
- **Box marker.** The red box is drawn into the pixels; there is no separate marker token. Its edge pixels fall inside the person cells.
- **final_cross:** last prompt position of the R0-C2 prompt (YN). **final_own:** last prompt position of the cue's own perception prompt (YN) = the answer-position representation.
- **Layers.** l = 0 is the input to decoder block 1 (token embeddings with the visual-merger outputs scattered in; the "input-information baseline"); l = 1..36 are the outputs of decoder blocks 1..36, before the final norm. 37 layers in total.
- **Mixing caveats** (affect interpretation, not mapping): the vision encoder attends within each temporal group across the whole frame (so person and scene embeddings already share information at l = 0; smoke check V3 measures it); the LM is causal over the video tokens (group t at l > 0 can carry information from groups < t).

## 4. Split pass (validated in the smoke gate)

One prefill over `[system, <|vision_start|>, video tokens, <|vision_end|>]`, cached; each prompt's remaining tokens run as a continuation with `cache_position` (the multimodal rotary positions continue from the prefill). **Gate (all must hold, else the dependent experiment stops):**

| Check | Criterion |
|---|---|
| V1a split pass = frozen full pass (crossing YN/NY, walking YN, 8 val tracks) | max abs Δs ≤ 0.02 |
| V1b hooks neutral (capture hooks on vs off) | max abs Δs ≤ 1e-6 |
| V1c prefill from precomputed `inputs_embeds` = pixel prefill | max abs Δs ≤ 0.02 |
| V1d frozen full pass = the study's cached val R0-C2 scores | max abs Δs ≤ 0.02 |
| V2 temporal mapping | graying frames 6–7 (or 6 alone) changes LM-input embeddings only in group 3 (other groups ≤ 1e-6) |
| V5 B1 patch identity | complete patch → clean score (≤ 0.02); patch of the token before the cue word → corrupted score exactly (≤ 1e-6); final@36 → clean (≤ 0.02) |
| V6 B2 patch identity | complete patch (all video tokens + `<|vision_end|>`) at l = 18 → clean (≤ 0.02); sham patch (corrupted → corrupted) → corrupted exactly (≤ 1e-6) |

V3 (spatial leakage) and V4 (determinism) are reported, not gated.

## 5. Experiment A: temporal representational localization

- **Passes:** every train and val track (1,082), one prefill + 12 continuations (6 prompts × 2 orders). Stored: person/scene means for every (l, t) (fp16), final-position states of the 6 YN prompts for every l, all 12 scores.
- **Locations (per cue):** for l = 0..36: person_t and scene_t (t = 0..7), person_pool, scene_pool, final_cross, final_own → 37 × 20 = 740.
- **Probe (study methodology, `probe/frozen_probe.json`):** StandardScaler → PCA(256) → L2 logistic regression (lbfgs, max_iter 5000). C from `logspace(-4, 2, 7)` chosen by GroupKFold(5) by clip on train (mean fold AUC). Deviation from the probe study for compute: PCA is fitted once on all of train per location (not per fold), and the C grid has 7 instead of 13 values. No MLPs. Nothing is fitted on val.
- **Evaluation:** val AUC, 95% clip-bootstrap CI (B = 1000, percentile, clips resampled with replacement).
- **Label-shuffled control:** train labels permuted within clip (seed 0), same C, val AUC, at every location; plus 20 permutations at each cue's peak location.
- **Decodable:** val CI lower bound > 0.5 **and** val AUC ≥ shuffled AUC + 0.05.
- **Peak location** per cue: chosen by **train-CV AUC** (not val), so the val AUC reported there is unbiased by the selection. Val-argmax is reported as descriptive only.
- **Temporal feature set** (frozen probe "temporal" set): [mean; mean |g_t+1 − g_t|; g_7 − g_0] over person_t, at every even l. **Temporal gain** = AUC(temporal set) − AUC(person_pool).
- **Pre-specified dynamic-vs-static tests** (val, paired clip bootstrap over the fixed probes' predictions; Holm over the two):
  - **D1 region contrast.** For each cue, ρ_c = mean over l = 1..36 of [AUC(person_pool, l) − AUC(scene_pool, l)]. Statistic: mean ρ over {walking, looking} − mean ρ over {crosswalk, signal, intersection}. The hypothesis predicts > 0.
  - **D2 temporal gain.** For each cue, γ_c = mean over even l of the temporal gain. Statistic: mean γ over dynamic − mean γ over static. The hypothesis predicts > 0.
  - **D3 depth** (descriptive): layer of the train-CV peak of person_pool per cue.
- The hypothesis "dynamic and static cues have different pathways" is **supported** only if D1 or D2 holds after Holm; **contradicted** if both CIs include 0 with point estimates ≤ 0.

## 6. Experiment B1: textual cue corruption (video + one cue sentence)

- **Tracks:** 48 val tracks (round-robin over the 11 val clips, seed 3) for site discovery; 40 test tracks (seed 4) for confirmation. Chosen in `build.py` from clips only.
- **Pair:** same video, same prompt, cue sentence present (clean) vs absent (corrupted); both orders; each cue separately.
- **Groups (continuation positions):** word (the one differing token), sent (the inserted sentence), post (after the sentence, excluding the last position), final (last position); l ∈ {0, 2, ..., 36}.
- **Patch:** clean activations at (l, group) written into the corrupted run.
- **Controls:** pre (the token before the cue word, identical by construction → must give exactly 0), sham (corrupted → corrupted, must give exactly 0), random donor (clean activations of the *previous* track, same text, different video) at word and final, complete patch (must recover fully).
- **Metrics:** Δ = s_clean − s_corr (mean of orders); recovery R(site) = mean(s_patch − s_corr) / mean(Δ) over tracks, 95% clip-bootstrap CI. Only cues with a clear Δ (CI excludes 0) are analysed for recovery.
- **Frozen test sites (rule fixed now):** for each cue with a clear val Δ: word@l_w with l_w = the **largest** even l whose val recovery ≥ 0.5, and final@l_f with l_f = the **smallest** even l whose val recovery ≥ 0.5 (the hand-off window). Confirmed on test if recovery CI lower bound > 0 and recovery − random-donor recovery CI lower bound > −0.1 (the text pathway should not depend on the video).

## 7. Experiment B2: visual cue corruption (same-clip donor paste)

- **Pairs:** recipient r with median box height ≥ 90 px (1920-px frame); donor d from the **same clip** with the opposite walking label and box-height ratio in [1/1.5, 1.5] (closest ratio); control donor c from the same clip with the **same** walking label (closest ratio). Val: 40 pairs (20 walking and 20 standing recipients, round-robin over clips, seed 11; 118 eligible). Test: 30 pairs (seed 22; 445 eligible). Chosen in `build.py` from walking labels, clips and box sizes only.
- **Videos (all rendered with r's red box on r's frames):** orig; **clean** = r's own crop resampled through d's crop size and back (same paste pipeline, own content); **corrupted** = d's expanded-box crop (10% margin) resized into r's expanded box in every frame; **control** = c's crop pasted the same way. Scene, temporal phase and box geometry are r's in every variant. Remaining mismatch: d's crop carries its own background margin and lighting; paste edges are hard.
- **Readouts:** crossing (R0-C2) and walking perception, both orders, averaged.
- **Sites:** person@l and scene@l for even l; person_t@l for l ∈ {0, 8, 16, 24}, t = 0..7; final@l for every l (continuation only).
- **Controls:** random location (same number of cells per group, drawn from that group's scene cells, seed 1000 + pair index) and random donor (person cells from the control-donor run) at l ∈ {0, 6, 12, 18, 24, 30, 36}; sham (corrupted → corrupted) at l = 0, 18; complete patch at l = 18.
- **Metrics:** direction sign σ = +1 for walking recipients, −1 for standing ones. Effect E = mean σ (s_clean − s_corr). Recovery R(site) = mean σ (s_patch − s_corr) / E, 95% clip-bootstrap CI. Label-specificity of the corruption: E − mean σ (s_clean − s_ctrl).
- A readout is analysed only if its E has a CI excluding 0 (effective corruption).
- **Val causal-site criterion:** recovery CI lower bound > 0 **and** recovery − random-location recovery (same l, or the nearest control layer) CI lower bound > 0.
- **Frozen test sites:** per readout, at most three: the best person@l, best scene@l and best final@l (highest val recovery among sites meeting the criterion). Test: 30 pairs, the same controls at those sites, Holm over all frozen sites; confirmed if the one-sided 95% lower bound of recovery > 0 and of recovery − random-location > 0.
- **Coincidence with probes:** Spearman across even layers between B2 person recovery (walking readout) and A's walking person_pool val AUC; peak layers within 4 count as coinciding. The trained walking probes are also applied to the stored pooled clean / corrupted states (descriptive).

## 8. Experiment C: steering (conditional)

- **Runs only if** at least one B2 site (any readout) or B1 site is confirmed on test. Otherwise C is not run and the report says so.
- **Site:** the confirmed site with the largest test recovery (person/scene sites take the matching pooled group; final sites take final_own).
- **Directions (train only, from A):** mean difference (walking 1 − 0) and the logistic-probe weight mapped back to the residual space; both unit-normalised. Controls: 3 Gaussian random unit directions (seeds 0–2) and α = 0 (sham).
- **Magnitude:** α × r̄, r̄ = mean token norm of that group at that layer over 10 train tracks. α ∈ {0.25, 0.5, 1, 2}, both signs, chosen on 60 val tracks: α* = the smallest α at which either learned direction shifts the walking score by ≥ 0.5 logits on average in its intended direction (else 2). Test: 80 tracks, α* only.
- **Measures:** walking-score shift and walking AUC (vs labels), crossing-score shift and crossing AUC, |Δs| on crosswalk / signal / intersection perception (damage), each against the random directions; paired clip-bootstrap CIs.

## 9. Reporting rules

- Every site and layer computed is reported (heatmaps, full tables in `results/`); no selective reporting.
- Significance and effect size are reported separately; recovery fractions are reported with their denominators.
- Final classification per the user's five categories, with technical validity and power stated.
