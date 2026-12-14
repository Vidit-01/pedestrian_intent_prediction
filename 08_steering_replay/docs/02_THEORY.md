# 02 · Theory

All first-order linear algebra. The point is that the most common steering experiment *is* a first-order object, so its meaning can be pinned down exactly, and checked.

> **Correction history (keep this honest).** An earlier draft (brief v2) led with "steering effect = the evaluator's observational margin (ρ ≈ 1)". The trained-transformer experiment (`04_EVIDENCE_SO_FAR.md` §3) showed that this **absolute** form fails for a model's own output (ρ ≈ 0.16–0.29). The **linear decomposition** form (Theorem 1 below) held to ~1–3% error. The theory is now organised around Theorem 1. The margin identity is kept as Theorem 2 with its real scope: exact for affine evaluators, measured (not assumed) otherwise.

---

## 0. The picture in one paragraph

A difference-of-means steering vector is built from a **contrast set**: inputs with property c versus without. If your contrast set is also imbalanced on some other variable z (answer letter, label prior, box size, road geometry), the vector is **exactly** the "pure c" vector plus δ × the "pure z" vector, where δ is how imbalanced z is between the two groups. At first order, steering effects add up. So the vector moves any output by *(effect of pure c) + δ × (effect of pure z)*. **The steering vector replays every imbalance in its contrast set, with a weight you can compute in advance.** Separately, a probe trained to decode c will be moved by a pure-c vector even if nothing downstream ever uses c, because the probe was built to respond to exactly that difference.

---

## 1. Setup and notation

| Symbol | Meaning |
|---|---|
| H(x) ∈ ℝ^{T×d} | activations at the steering site (T tokens × d) |
| F: ℝ^{T×d} → ℝ | **evaluator**: everything downstream to a scalar, either *native* (the model's own logit difference) or *post-hoc* (a probe or readout trained later) |
| c, z | binary variables of the input: c the intended concept, z another variable |
| P | the **construction distribution** (contrast set) used to build the vector |
| M_c^P = E_P[H ∣ c=1] − E_P[H ∣ c=0] | the difference-of-means field from P (one vector per token) |
| S | edited tokens; the edit is h_t ← h_t + αM_t for t ∈ S |
| e_F(M) = E_Q[F(H + αM_S) − F(H)] | mean steering effect, measured on evaluation distribution Q |
| ḡ_t = E_Q[∂F/∂h_t] | mean gradient |
| δ_z = P(z=1 ∣ c=1) − P(z=1 ∣ c=0) | **confound imbalance** of z in the contrast set |

---

## 2. Theorem 1: steering is linear in the field, and a confounded field decomposes (the robust result)

**(a) Linearity.** For any differentiable F,

  e_F(M) = α Σ_{t∈S} ⟨ḡ_t, M_t⟩ + O(α²),

which is **linear in M**. Effects of fields add, and scale.

**(b) Decomposition of a confounded field.** Suppose the activations are additive in c and z on average: E[H ∣ c, z] = A_c + B_z (checkable: estimate the interaction field and report its norm). Then for any contrast set P,

  M_c^P = M_c^{adj} + δ_z · M_z,

where M_c^{adj} = A_1 − A_0 (the z-stratified, "adjusted" field) and M_z = B_1 − B_0.

*Proof.* E_P[H|c] = A_c + E_P[B_z|c] = A_c + B_0 + P(z=1|c)(B_1 − B_0). Subtract the c = 0 line from the c = 1 line. ∎

**(c) Confound replay.** Combining (a) and (b), for every evaluator F,

  **e_F(M_c^P) = e_F(M_c^{adj}) + δ_z · e_F(M_z) + O(α²).**

- If F ignores c (e_F(M_c^{adj}) ≈ 0), the c-vector still steers F by **δ_z × (z's own steering effect)**.
- **Adjusting** (stratifying the means on z) removes the term. Difference-of-means construction is therefore a causal-effect estimator, and it carries exactly the confounding of its contrast set. Your PIE matched-pair estimator (matching on action, box size and position) was an adjustment of this kind.
- With several confounds, the terms add: e(M_c^P) = e(M_c^{adj}) + Σ_j δ_{z_j} e(M_{z_j}).

**What it explains:**
- answer-letter capture in VLM steering (Taylor et al. 2026): z = answer letter;
- label-bias injection (Yuan & Vlachos 2026): z = label prior;
- extraction-index following (Gao et al. 2026): z = answer identifier.

Each is the δ_z e(M_z) term. Theorem 1 also says **how big** each failure will be, before running anything except one steering run per pure field.

**Measured (toy transformer, 3 seeds):** first-order median relative error 1.4–3.4% across the three evaluators; at full strength (α = 1), up to ~16% from nonlinearity. Confound sweep in `04_EVIDENCE_SO_FAR.md`.

---

## 3. Theorem 2: the steering–contrast identity (exact for affine evaluators; otherwise measured as ρ)

**(a) Affine evaluators.** If F(H) = Σ_t a_tᵀh_t + b, then for every input,

  F(H + αM_S) − F(H) = α Σ_{t∈S} a_tᵀ M_t, and Δ_P(F) := E_P[F|c=1] − E_P[F|c=0] = Σ_t a_tᵀ M_t.

So **e_F = α ρ_S Δ_P(F)**, with **ρ_S = Σ_{t∈S} a_tᵀM_t / Σ_t a_tᵀM_t** (= 1 when all tokens are edited). ρ_S is the **share of the observational contrast linearly mediated through S**.

**(b) General F.** Define ρ_S := Σ_{t∈S}⟨ḡ_t, M_t⟩ / Δ_P(F). It departs from the affine value through curvature of F along the contrast, gradient-vs-contrast distribution mismatch, and partial editing.

**What the toy experiment says about ρ (all tokens edited):**

| Evaluator | ρ (first order), mean [range over 3 seeds] | Reading |
|---|---|---|
| Post-hoc probe for a token-level feature (w) | 0.965 [0.92, 1.00] | ≈ affine: steering = decoding margin |
| Post-hoc probe for the used concept (z) | 0.58 [0.47, 0.71] | partly nonlinear |
| Model's own output (verb logit-difference) | 0.21 [0.16, 0.29] | strongly nonlinear; at α = 1 the effect is ~54% of the margin |

**Consequence:** "predict steering effects from observational margins" works for shallow post-hoc readouts but **not** for native outputs of trained networks. ρ is a **measurement** (how linearly a contrast is mediated), not a constant. For CLIP with a linear or MLP readout on pooled features, expect it nearer the probe end, but measure it (Stage 0 of the plan).

---

## 4. Corollaries: what the standard checks test

**C1. Post-hoc probes are moved by decodable concepts that nothing uses.** By Theorem 2, e_r = α ρ Δ_P(r) for a probe r. Δ_P(r) is large because r was *trained* to make it large. In the toy model, the balanced w-vector moves the w-probe by 3.98 (its margin is 4.14), while moving the model's own output by −0.02. **Probe-scored steering certifies decodability, not use.**

**Encoder corollary.** A frozen encoder (CLIP) has no native output for "pedestrian intention", so every evaluation of intention steering in it is a post-hoc readout. Mean-difference intention steering in CLIP can therefore establish only decodability and linear mediation (ρ), never that the encoder "uses" an intention variable.

**C2. Label permutation tests decodability.** Shuffling c makes M = O(n^{−1/2}) and Δ ≈ 0, so permuted vectors do ~nothing. Beating the permutation null ⇔ Δ_P(F) ≠ 0. *(Toy: permuted-label vectors move the native output by at most 0.20, against ~13 for the real concept.)*

**C3. Held-out or cross-fitted probes move whenever they also decode c**, up to estimation noise of order ‖ḡ‖σ/√n. Transfer failure at small n diagnoses noise (PIE: 22 and 29 pairs). Transfer success shows only that the second probe decodes too.

**C4. Same-evaluator gradient-matched controls are degenerate.** With controls u = (vᵀĝ)ĝ + w, w ⊥ ĝ, and ĝ ∥ ḡ_F, ⟨ḡ_F, u⟩ = ⟨ḡ_F, v⟩ for every draw. They tie by construction.

---

## 5. Proposition 3 (secondary tool): cross-evaluator test with an exact null

Match the controls on anchor a (plus optional nuisance directions); Q = orth(span{ḡ_a, N}), n = d − rank Q. Score with evaluator k; r_k = (I−QQᵀ)ḡ_k, v_⊥ = (I−QQᵀ)v. To first order:

  percentile of v = F_Beta((1 + cos(r_k, v_⊥))/2; (n−1)/2, (n−1)/2), exactly.

It is valid for evaluators trained on data disjoint from v, with power ∝ ‖r_k‖ (moderate). *(Synthetic: null KS p = 0.20–0.54; the true concept reached the 68th–99th percentile across 5 seeds.)*

---

## 6. What a steering experiment *can* legitimately show

| Claim | What licenses it |
|---|---|
| "The c-contrast in output F is linearly mediated through site S, with fraction ρ_S" | Theorem 2; report ρ by site |
| "The vector's effect is not a replay of confound z" | Theorem 1: adjust on z, or report δ_z e(M_z) and subtract it |
| "The model *uses* c for its own output" | Native evaluator + adjusted (or counterfactual-pair, as in Park et al. 2024) contrast + effect ≫ the δ-weighted confound terms |
| "Not merely decodable" | Native, or a consumer not trained on c; never a probe trained on c |
| Nonlinear structure | Dose-response e(α)/α shape; ρ ≠ affine value |
| Who is affected | Per-example effects (Theorem 1 fixes the mean only) |

---

## 7. Where the theory can fail

1. **Non-additivity** of c and z in the activations (interaction field). Then (b) has an extra term. Estimate it: M_{c|z=1} − M_{c|z=0}.
2. **Large α.** Theorem 1 is first order; at α = 1 the toy native error rose to ~16%.
3. **Normalisation and caps:** a LayerNorm before the site, or a norm cap (PIE's bound 97% of tokens), changes the effective edit. Use actual displacements.
4. **Unit-norm conventions:** with α·μ/‖μ‖, effects scale as 1/‖μ‖; always report ‖μ‖.
5. **Generation:** for multi-token outputs, the first-order statement covers the first generated position.
