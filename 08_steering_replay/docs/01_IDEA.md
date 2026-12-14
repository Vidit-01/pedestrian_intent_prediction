# 01 · The idea

## Working title

**Steering Vectors Replay Their Contrast Sets: A First-Order Theory of What Difference-of-Means Steering Measures**

Alternatives:
- *What a Steering Vector Measures* (short)
- *Steering Is Decoding in Disguise* (talk title; overstated for the paper)

---

## 1. The problem, in plain words

Activation steering is widely used to claim "the model represents X here, and we can control it". The recipe:

1. Collect inputs with X (group 1) and without X (group 0): the **contrast set**.
2. Average activations per group at a layer and subtract: the **steering vector**.
3. Add it and show an output moves.
4. Back it up: beat shuffled labels, beat random directions, move a held-out probe.

In 2026 several papers caught this recipe failing, each in its own way:
- a VLM "colour" vector was really an **answer-letter** vector (Taylor et al., NeurIPS 2026);
- a reasoning "repair" was a **label bias** (Yuan & Vlachos);
- CAA effects followed **answer indices** (Gao et al.);
- probe directions mainly moved **the probe** (Tiwari et al.).

Each found its failure with bespoke controls. **No one has given the general mechanism, or a way to predict how big such a failure will be.**

## 2. The idea, in plain words

> **A difference-of-means steering vector is the "pure X" vector plus every other imbalance in its contrast set, each weighted by how imbalanced it is. At first order, steering effects add. So the vector replays each imbalance, with a weight you can compute before running anything.**

If 85% of your "plural" examples also happen to use adjective family B, your "plural" vector contains 0.7 × the "family-B" vector (0.85 − 0.15 = 0.7). If the output cares about family B, the vector moves it by exactly 0.7 × whatever the pure family-B vector would do. The fix is the textbook causal one: **build the vector within strata of the confound** (adjustment).

A second, separate fact:

> **A probe trained to read concept X will be moved by the X-vector whether or not the model ever uses X,** because the probe was trained to respond to exactly that difference.

So probe-scored steering, permutation tests and held-out-probe tests certify **decodability**, not **use**. This matters most for **frozen encoders** like CLIP. Nothing downstream of CLIP consumes "pedestrian intention", so every intention-steering result there is necessarily probe-scored.

## 3. Evidence that this is right (details in `04_EVIDENCE_SO_FAR.md`)

We trained a small transformer where z decides the output and w is irrelevant.
- **Confound replay:** across 21 contrast sets (confound strength 0–100%) and 3 seeds, the w-vector's effect on the model's output, as a fraction of the z-vector's effect, followed the confound imbalance with **slope 1.000 and intercept −0.004** (max deviation 0.013) at first order. Full-strength edits bend this into an S-curve (max deviation 0.17).
- **Adjustment works:** the stratified w-vector moves the output by −0.02, against 10.9 for the confounded one.
- **Probe certifies decodability, not use:** the stratified w-vector moves a post-hoc w-probe by 3.6–4.8 logits (≈ the probe's own class contrast) while moving the model's output by ≈ 0.
- **Honest negative:** the stronger claim "the steering effect equals the output's observational class gap" (ρ = 1) holds for shallow probes (ρ ≈ 0.97) but **not** for the model's own output (ρ ≈ 0.21). We keep ρ only as a *measurement* of how linearly a contrast is mediated.

## 4. Why it matters

1. **A rule for reading steering papers.** For difference-of-means vectors:
   - "the contrast is mediated at layer L" is licensed;
   - "the model uses X" needs a native output *and* an adjusted (or counterfactual) contrast whose effect is not explained by the δ-weighted confound terms.
2. **A cheap pre-check.** Measure how imbalanced your contrast set is on obvious confounds (answer letter, length, label prior, scene geometry) and the steering effect of each pure confound vector. Theorem 1 then gives you how much of your result is confound before you claim anything.
3. **Your PIE work becomes a worked example of a general law.** The R3/R4 pattern follows from the corollaries: permutation passes, gradient-matched controls tie, nuisance removal "improves" the effect, cross-fitting fails at 22–29 pairs. The intention vector is entangled with vertical position (cos −0.62), box size and action. Theorem 1 says each of those is replayed in proportion to its imbalance; Stage 0 measured how much (2026-12-04): geometric entanglement did not translate into effect share. Vertical position and action contribute about 0; the replayed part (12–18%) is almost all **context** imbalance.
4. **A principled limit on encoder steering claims** (CLIP, DINO, AV perception backbones): without a native consumer of the concept, mean-difference steering can show decodability plus mediation, never use.

## 5. Contribution list

| # | Contribution | Type | Status |
|---|---|---|---|
| C1 | **Theorem 1:** first-order steering is linear in the field; a confounded contrast set's field = adjusted field + Σ δ_z × confound field; hence confound replay with computable weights; stratified construction removes it | Proof + experiment | Proved; toy-verified (slope 1.000) |
| C2 | **Probe corollary:** post-hoc readouts move by their own class contrast for any decodable concept, used or not; permutation, held-out-probe and same-evaluator gradient-matched checks reduce to decodability | Proof + experiment | Toy-verified |
| C3 | **Unification:** answer-letter capture, label-bias injection, index-following and probe-only effects (2026 reports) are δ_z·e(M_z) terms; one quantitative replication | Experiment (LLM) | **Planned (E2)** |
| C4 | **ρ_S as a site-wise mediation measure** (exact for affine readouts; measured otherwise) | Measurement | Toy: 0.97 (shallow probe) to 0.21 (native output) |
| C5 | **CLIP/PIE (and PSI) case study:** confound shares of the intention-steering effect (action, box size, vertical position, context, ego speed) and ρ | Your data | **PIE Stage 0 measured (2026-12-04):** 12–18% of the first-order intention-steering effect is replayed confound (L 18%, M 12% with 4 confounds; 17% / 9.5% with ego speed added). The dominant term is **context** (four-way intersections, δ = +0.51), **not vertical position**: the user's prior from the cos −0.62 geometry was wrong (δ_vertical = +0.26, but its field barely moves the readouts), and so was mine (action, δ ≈ 0). Ego speed adds < 1%. The adjusted field keeps 82–91%. ρ ≈ 0.23 but readout-dependent. E3 and PSI pending |
| C6 | Proposition 3, an exact Beta null for cross-evaluator gradient-matched tests (secondary tool) | Method | Synthetic-validated |

## 6. Not claimed

- That steering is useless. It is a valid mediation measurement of a contrast.
- That CLIP lacks intention information (PIE AUROC 0.78–0.88).
- That the algebra is deep. It is short; the value is in naming the mechanism, giving its weights, and showing it predicts real failures.
- Anything about optimised or SAE-feature vectors beyond Theory §6.

## 7. Abstract draft

> Difference-of-means activation steering is widely read as evidence that a model represents a concept. We show that, to first order, a steering vector built from a contrast set equals the concept's adjusted vector plus every other imbalance of that set, each weighted by its imbalance. Because first-order steering effects are additive, the vector replays each confound with a computable weight. This explains, in one line, several recently reported failures: answer-letter capture in VLMs, label-bias injection, and answer-index following. It shows that stratifying the contrast set removes them. We further show that post-hoc probes are moved by any decodable concept's vector whether or not the model uses it, so permutation, held-out-probe and gradient-matched checks certify decodability rather than use. In a trained transformer with known ground truth, the confound's share of the steering effect tracks its imbalance with slope 1.000, and an unused but decodable concept "steers" a probe by its full decoding margin while leaving the model's output unchanged. We give a protocol for steering claims that go beyond the contrast, and apply it to CLIP pedestrian-intention steering on PIE and PSI 2.0, where 12–18% of the intention-steering effect is replayed intersection-context imbalance, and the adjusted vector still moves the readouts.
