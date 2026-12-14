# Agent prompt: walking-evidence pilot (v2)

## Purpose

Before building the Temporal Cue Encoder (TCE) and Concept Correction Layer (CCL) from ARCHITECTURE_CCL.md, answer one question cheaply:

> If Qwen2.5-VL-3B's direct crossing prompt (R0, speed off) receives **annotated** walking evidence, as a sentence or as an activation write, does its crossing AUC improve? Does it matter that each track gets its own walking label rather than another track's?

This is the go/no-go for the architecture. **Walking only.** No looking erasure, no control, no TCE.

**What the result can and can't show.** With a one-bit input, a positive result shows that *supplying the correct annotated walking label through this channel, at this site, improves crossing AUC*. It does not show that the model grounds the evidence visually in a particular person, or that the edited coordinate is the model's native walking representation. A negative result covers only these two channels at the tested sites.

## Ground rules

- **Model and prompt:** Qwen2.5-VL-3B-Instruct, revision 6628554, fp16 + fp32 output layer (D14), 672 px, 16 frames, the frozen **R0-C2** prompt (no speed sentence), both answer orders averaged. The prompt changes only where a condition says so.
- **Data: PIE train only (843 tracks, 23 clips), 5-fold clip-grouped cross-fitting.** PIE val only to check that the code runs. **No PIE test, no JAAD.**
- **Permitted uses of crossing labels (exhaustive):**
  - (i) computing the final crossing AUCs and their contrasts in Stage 3;
  - (ii) the descriptive analyses in Stage 3b, which run only after the Stage 2 freeze.
  
  Crossing labels are **not** used for fold balancing, layer choice, site choice, direction fitting, strength or the shuffle assignment.
- Work in `walk_pilot/`. Log deviations as WP-01, WP-02, …. Use whichever Kaggle account is free; don't touch the probe-study or 7B files.
- **This assignment is Stages 0–1 only.** Stop after the Stage 1 report. Stages 2–3 run only after I approve.

---

## Stage 0 — setup (CPU)

0. **Locate the frozen pipeline before anything else.** Work from the existing `seeing_or_reasoning/` project checkout and the Kaggle datasets used for the TR0 runs. You need: the R0-C2 job builder/runner, the PIE train/val track manifests, the frames and crops, and the cached val R0-C2 scores (`outputs/` per RESULTS_OVERALL §14). If any of these can't be found, stop and report exactly what's missing. Don't rebuild the pipeline from scratch.
1. **Replay check:** build R0-C2 jobs for all 843 train tracks. A 10-track replay on val must reproduce the cached val R0-C2 scores (|Δs| ≤ 1e-3).
2. **Folds:** 5 clip-grouped folds (seed 0), balanced by **track count per fold**, not crosser count. Save `folds.json`.
3. **Shuffle assignment (for the shuffled-label controls WS and TS):**
   - In every clip with ≥ 2 tracks, assign each track the walking label of another track in the same clip, by a seeded random permutation of track IDs **with no self-matches**.
   - Don't condition on walking or crossing labels.
   - Make 5 assignments (seeds 0–4); seed 0 is primary.
   - Save `shuffle_seed{k}.json`.
   - Report: eligible clips and tracks, and **the fraction of eligible tracks whose assigned walking value differs from their own** (per seed). Where true and shuffled labels coincide, WS = W1 for that track, which caps the power of this control. Report it plainly.
4. WF (flipped) stays as the deliberately opposite-label control, separate from WS.

## Stage 1 — extraction and hook validation (Kaggle)

Run the R0-C2 prompt on all 843 train tracks, answer orders A and B, with read-only hooks.

**Site A (primary): target-box visual tokens.**
- **Mask definition.** Each temporal token group covers several source frames, and the box can move between them.
  - For each temporal group, map every source frame's box (resized-frame coordinates) onto the processor's **merged** token grid.
  - Take the **union** of those per-frame cell sets.
  - Then dilate by **one merged-grid cell** in each direction, clipped to the grid. That is the "1-cell margin".
  - Write the exact mapping (patch size, spatial merge factor, frames per temporal group) into the report.
- Store the per-group mean over masked tokens, then the mean over groups: one d-vector per candidate layer.
- **What causal masking guarantees, and what it doesn't.** In this decoder, visual tokens come before the question, so they cannot attend to the question text. That is the architectural property; verify it from the chat template. It does **not** mean the tokens carry no information that predicts crossing. They can, through the scene.

**Site B (secondary): final prompt position.** One d-vector per candidate layer. It can mix walking evidence with the forming crossing answer. Never primary.

**Candidate layers:** 6 evenly spaced decoder layers. **For Site A, exclude the final decoder block's output.** An edit there has no later attention layer to carry it to the answer position, so it would fail by construction. Every Site A candidate must have at least one later attention block. Record the exact module and tensor each hook reads and writes.

**Validation checks (all must pass before the Stage 1 report):**

1. **Unhooked equality:** read-only hooks leave scores unchanged (|Δs| ≤ 1e-3).
2. **Zero write:** a write hook with Δ = 0 reproduces the baseline exactly.
3. **Write accuracy, plumbing test (no fitted direction yet):**
   - Use a **seeded synthetic unit direction** u (seed 0, Gaussian, normalised in raw residual units).
   - Use a known target displacement: z* = z̄ + 1.0 × (the std of ⟨u, h⟩ across the 20 replay tracks).
   - On 20 replay tracks, measure the pooled Site A coordinate **after the actual fp16 write**, read back from the hooked tensor.
   - Pass if |measured − z*| ≤ atol + rtol·|z*|, with atol = 1e-2 × that std and rtol = 1e-2.
   - The pre-write coordinate is recomputed from the current forward pass, separately for each answer order.
4. **Propagation:**
   - For each Site A candidate layer, apply the synthetic write (same displacement).
   - Measure the change in the **final-prompt-position hidden state** at the last layer: ‖Δh_final‖.
   - Compare it with **replay noise**, the same quantity between two unhooked runs of the same track (expected ≈ 0, given D24/D28).
   - Pass if ‖Δh_final‖ is above the replay-noise maximum on ≥ 18 of 20 tracks, reproducibly on a repeat.
   - **Report the Yes/No score change |Δs| descriptively only.** Don't drop a layer because |Δs| is small: a random direction can reach the answer position and still barely move that particular logit difference.
   - Drop a layer only if its write fails to reach the final-position state.
5. **Mask overlays:** save images for 12 tracks (4 small, 4 mid, 4 large pedestrians by the frozen pixel cut-offs). For each, show the selected merged-grid cells over the pedestrian box for **three temporal groups: the first, a middle one and the last**. Check them by eye:
   - the mask must cover the pedestrian in every shown group;
   - for small pedestrians it must not be empty or offset;
   - a mask that looks right at the endpoints but drifts in the middle group is an indexing bug.
6. **Token counts:** distribution of box-region tokens per track, by scale tercile.
7. **Health:** NaN count, and determinism on 5 repeats.

**Throughput:** measure seconds per pass. Project Stage 3's cost from the count of **distinct** passes below, and report it.

**Stage 1 report:** all checks, overlays, token counts, hook locations, surviving candidate layers, the throughput projection. **Stop.**

---

## Stage 2 — walking directions and nested layer choice (CPU; walking labels only) — after approval

For each outer fold f (train on the other 4 folds, apply to fold f), for each site:

1. **Inner selection, inside the 4 training folds only:** for each candidate layer and each C in a 9-value log grid (1e-4 … 1e2), fit StandardScaler → L2 logistic regression on walking. Score by inner clip-grouped CV walking AUC. Pick the (layer, C) with the best inner AUC.
2. **Refit** on all 4 training folds with that (layer, C). Direction w_f = coefficients mapped to raw residual units. Class means μ⁺_f, μ⁻_f of z = ⟨w_f, h⟩ on those 4 folds.
3. **Held-out walking AUC** of z on fold f.

Freeze the five fold-specific (layer, C, w_f, μ⁺_f, μ⁻_f) in `frozen_walk_pilot.json`. Report how often the folds chose the same layer. **Commit before Stage 3.**

---

## Stage 3 — interventions (Kaggle) — after approval

### 3.1 Distinct passes (run each once per track and answer order; everything else indexes these)

| Pass | What changes |
|---|---|
| P0 | untouched R0-C2 |
| PT-walk | sentence "The pedestrian is walking." before the question |
| PT-stand | sentence "The pedestrian is standing still." before the question |
| PA-walk | Site A write to μ⁺ (fold-specific) |
| PA-stand | Site A write to μ⁻ |
| PB-walk / PB-stand | the same at Site B (secondary) |
| PR | Site A write along a random unit vector (seeded), with the same per-token ‖Δh‖ as that track's PA write toward its true label |

**How the Site A write works:**
- Compute Δ = (z* − z̄) · w / ‖w‖², where z̄ is computed from the current pass's pooled box-token state.
- Add the **same Δ to every box-region token in every temporal group** at the frozen layer.
- Strength is fixed (exact coordinate replacement).

### 3.2 Conditions, built from cached scores

| ID | Score used for each track |
|---|---|
| C0 | P0 |
| T1 | true walking → PT-walk, else PT-stand |
| W1 | true walking → PA-walk, else PA-stand |
| WF | the opposite of W1 |
| WS | shuffled label (seed 0) → PA-walk or PA-stand |
| TS | shuffled label (seed 0) → PT-walk or PT-stand |
| W1b | the same as W1, from the PB passes |
| WR | PR |

Shuffle seeds 1–4 re-index the same scores, so they need no new inference.

### 3.3 Statistics

- AUC per condition.
- Paired contrasts by clip-cluster bootstrap (2,000 resamples over the 23 clips).
- **One-sided p-value = share of bootstrap Δ ≤ 0** (two-sided for W1 − T1: twice the smaller tail).
- WS and TS contrasts are computed on the **shuffle-eligible tracks only**. Report the same contrast for seeds 1–4 as sensitivity.

**Holm family (primary, 4 tests):**
1. T1 − C0 > 0
2. W1 − C0 > 0
3. W1 − WS > 0
4. W1 − T1 (two-sided)

**Diagnostics (not in the Holm family, not gates):**
- WF − C0 (expected < 0).
- WR − C0 (expected within ±0.01 AUC).

If either departs from expectation, investigate and report the cause (direction sign, mask, hook site, fold mismatch) before interpreting. Neither one by itself means the run is broken. A flipped label can sit near baseline even when truthful evidence helps.

### 3.4 Decision rule (fixed before Stage 3)

**Smallest gain worth building for: δ = 0.03 AUC.** *Siddhesh to confirm or change this value before Stage 3 runs.*

"Clear" below means Holm-adjusted p < 0.05.

| Result | Decision |
|---|---|
| W1 − C0 clear; W1 − T1 clear in favour of the write with point estimate ≥ δ; W1 − WS clear; diagnostics investigated with no fault found | **Proceed:** build the architecture, next with *predicted* walking (Stages 4–5) |
| T1 − C0 clear, and the write shows no clear advantage over text | **Use text** (engineering choice on cost). Skip CCL; spend GPU on better walking measurement (native-resolution crops, TCE) delivered as text or through the cue route |
| Upper 95 % CI bounds of **both** T1 − C0 and W1 − C0 are < δ | **Stop, low payoff:** annotated walking can't buy a meaningful gain for the direct answer through either channel. Deliver the walking repair through the cue route (R3), where the swap showed +0.11 |
| W1 − C0 clear but W1 − WS not clear | **Unresolved:** the data don't settle whether assigning the correct label matters. Report the share of tracks whose label changed under shuffling (low share means low power). Don't claim evidence-specific repair; treat it as inconclusive for the architecture |
| Anything else | **Inconclusive.** Report which gains (≥ δ or < δ) remain compatible with each CI, and stop |

### 3.5 Stage 3b — descriptive analyses (after the freeze, never used for decisions)

- **Response vs ranking:** per track, Δlogodds = PA-walk − PA-stand and PT-walk − PT-stand. Report the mean and distribution, split by true walking label and then by crossing label.
- Cosine of w_f with probe directions for box height, track phase and the crossing label, each fitted the same way, out of fold.
- C0, T1 and W1 AUC by scale tercile.
- Site B results (W1b).

**Stage 3 report:** Stage 2 summary (held-out walking AUC, layer agreement), the contrast table (Holm-adjusted p and CIs), sanity checks, shuffle sensitivity, the decision row, and Stage 3b. **Stop.**

---

## Stages 4–5 (only after a "Proceed" or "Use text" decision and my approval)

- **Stage 4, walking estimators:** the existing walking score; a native-resolution crop with the existing prompt; static vs temporal heads on the **same** native-resolution features; a frame-order-shuffled temporal input; the box-motion baseline; pose. Selected on held-out walking labels.
- **Stage 5:** the best estimate through text and through the frozen write, with matched information (both binary, then both probability-valued), plus the frozen supervised reader (R3). Then freeze everything and evaluate on 7B, PIE test (a frozen re-evaluation of a previously analysed split) and JAAD-beh pooled (strict transfer).

## Cost

- Stage 1: 843 tracks × 2 orders, about 1 GPU-h, plus hook-validation passes.
- Stage 3: 8 distinct passes × 843 tracks × 2 orders ≈ 13.5k passes, about 3–5 GPU-h on 3B.

Report the measured projection in Stage 1. If Stage 3 is projected to exceed 6 GPU-h, say so and wait.
