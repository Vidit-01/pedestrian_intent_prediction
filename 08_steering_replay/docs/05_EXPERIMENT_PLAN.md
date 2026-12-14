# 05 · Experiment plan

Ordered by **information per GPU-hour**. Every experiment states what it tests, how, its prediction, and what would falsify the idea.

Compute baseline: Kaggle T4. Most items are CPU work on cached activations.

---

## Stage 0: decide go / no-go on your own PIE data (1 day, ≤ 1 T4 session)

**Tool:** `rashomon_steering_audit.py` (updated copy in this folder). It computes ρ, observational margins, Rashomon geometry, the Proposition 3 test and, with `--confounds action,box_h,y_center,context`, the **Theorem 1 confound decomposition** (S0.4). Run it with `--eval-split val`, so the test set stays sealed. Confound columns must be numeric (binary or continuous) in `meta.csv`.

**Preconditions (do these first, or the numbers are meaningless):**
1. `--start-layer` matches what you call "block 8" (the first layer that receives the edited tokens).
2. `--pool` and `--edit-tokens` match the R3/R4 readout features and ROI tokens.
3. Check that `D(h8_cached)` reproduces your cached readout features to ~1e-4.

| ID | What | Prediction from the theory | Go / no-go |
|---|---|---|---|
| **S0.1** | ρ for every readout (linear, MLP, Rashomon set) using the class-mean field | Toy says shallow readouts sit at ρ ≈ 0.6–1. Measure, don't assume | Informational. The headline (Theorem 1) does not depend on ρ |
| **S0.2** | **Predict your +0.385 (linear) and +0.510 (MLP)** from the matched-pair observational margin, ‖μ_pairs‖ and the α/cap convention, **without running the edit** | Prediction within ~20% | Error > 50% → stop and diagnose (cap, normalisation, token heterogeneity) |
| **S0.3** | Rerun with a binarised **box-size** label (positive control: a property CLIP certainly encodes) | Same identity, ρ ≈ 1 | — |
| **S0.4** | **Theorem 1 on PIE (the key PIE result):** for each confound z (action, box size, vertical position, context), compute its imbalance δ_z between the intention groups, its pure field M_z, and e(M_z). Predict e(M_intent) = e(M_intent^adj) + Σ δ_z e(M_z); build the stratified field M_intent^adj and measure it | Your A4 cosines (−0.62 with vertical position) suggest large confound terms | Gives the PIE paragraph: "X% of the intention-steering effect is replayed geometry and action". Also checks additivity (interaction fields) on a real encoder |

---

## Stage 1: the core evidence (2–3 weeks)

### E1: controlled replication with a trained model (done in toy form; extend)
- **What:** a small transformer trained on an agreement task with a known used variable (z) and a known unused one (w), with confounded and balanced contrast sets, scored by the native output and by post-hoc probes.
- **Status:** done here for the confound sweep, 3 seeds (see `04_EVIDENCE_SO_FAR.md`): slope 1.000.
- **Extension:**
  - (a) Sweep the confound strength P(w = z) ∈ {0.5, 0.6, …, 0.95} and show the native steering effect of the w-vector is linear in the confound, with the slope Theorem 1 predicts.
  - (b) Sweep the steering site and token set: ρ_S should track where z is carried (subject position vs query position).
  - (c) Add a nonlinear case (z encoded through XOR with another token) to show ρ breaking down.
- **Compute:** CPU, minutes.

### E2: LLM generality (the step that makes it a general paper)
- **What:** a 1–3B open model (e.g. Qwen2.5-1.5B or Llama-3.2-1B) with standard CAA contrast sets (refusal, sentiment, sycophancy from Rimsky et al.). Compute, for each layer:
  - Δ_P of the native answer logit-difference;
  - ρ_L;
  - the actual steering effect at small α.
- **Prediction (main):** in multiple-choice CAA, imbalance the A/B answer letter between the contrast halves by a controlled δ (0, 0.25, …, 1). The vector's effect = e(adjusted) + δ·e(letter vector), the same straight line as the toy sweep. **This is the generality test.** Secondary: ρ by layer.
- **Confound test:** in a multiple-choice CAA setup, swap the A/B answer letters between contrast halves. Theorem 1 predicts the share of the effect that follows the letter = the letter's share of Δ_P (the Taylor et al. / Gao et al. phenomenon, now *predicted*, not just observed).
- **Compute:** 3–6 T4 hours. Kaggle has the weights. The real blocker is a short test that models load on Kaggle.

### E3: PIE analysis for the paper (CLIP ViT-B/16, block 8)
1. ρ by layer (blocks 4–11) and by token set (ROI tokens vs CLS vs all). That gives "where the intention-readout gap is mediated".
2. ρ for linear, MLP and **CLIP zero-shot** evaluators. The zero-shot score uses prompts like "a pedestrian about to cross" vs "a pedestrian waiting at the curb". Theorem 1 says even this native-ish evaluator moves by *its own* margin, so check that.
3. **Confound share** (S0.4) with stratified (adjusted) fields: does the adjusted intention field still move the readout? Prediction: by the within-stratum margin only.
4. **Per-example heterogeneity** (escape route): do boundary examples move more than gradient-matched controls with the same mean effect?
5. Rewrite R3/R4 results through Theorem 1 (already mapped in `04_EVIDENCE_SO_FAR.md` §2).

### E4: PSI 2.0 replication (external dataset, multi-annotator)
- Build a sealed video-level test split from the 204 trainval videos (the official 40-video test set is not released).
- Each annotator's labels give a different contrast set, so a field built from annotator A scored on annotator B's readout is a **cross-label** check.
- **Prediction:** effect = ρ × (B-readout's margin on A-labels), which is limited by inter-annotator agreement.
- Labels: majority vote excluding `not_sure` as primary; sensitivity analyses for not_sure → not_cross, soft labels, and unanimous-only.
- **Compute:** 8–20 T4 hours (video decoding and feature extraction dominate). You must sign the TASI data agreement.

### E5: literature audit (answers the "folklore" objection)
- Sample about 30 steering papers from 2024–2026 (CAA, ITI, RepE, persona vectors, VLM steering).
- Code each one:
  - (i) vector construction: mean difference / probe / optimised;
  - (ii) evaluator: native / post-hoc probe / judge;
  - (iii) validation: permutation / held-out probe / random-direction / counterfactual pairs / none;
  - (iv) whether the contrast set controls for obvious confounds.
- **Output:** the share of published validation evidence that Theorem 1 says is decodability-equivalent.
- **Cost:** reading only. This is how you show the result matters.

---

## Stage 2: optional

- **E6:** Proposition 3 (cross-evaluator Beta test) as a secondary tool, with the box-size positive control.
- **E7:** IDD-PeD as a behavioural-domain extension. Only if PSI works, and framed as behaviour, not intention.

---

## Kill and pivot criteria

| Signal | Action |
|---|---|
| E2 shows the steering effect is unrelated to α ρ Δ_P(F)/‖μ‖ in LLMs (R² < 0.5) | Retreat to a CLIP/PIE case-study workshop paper |
| A paper stating Theorem 1 as an evaluation result turns up | Pivot to the unification (N3) + the PIE/PSI measurement (N6). Still a workshop-level contribution |
| ρ on CLIP is wildly unstable | Make ρ's instability the finding ("steering effects in CLIP are not linearly mediated"); drop the "predictor" claim |

---

## Timeline (realistic, alongside coursework)

| Week | Work |
|---|---|
| 1 | S0.1–S0.4 on PIE; E1 extensions |
| 2–3 | E2 (LLM) |
| 3–4 | E3 (PIE paper analysis); start E5 reading |
| 5–7 | E4 (PSI) |
| 8 | Write; workshop submission or TMLR |
