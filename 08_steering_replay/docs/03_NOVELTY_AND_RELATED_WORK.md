# 03 · Novelty and related work

**Honest bottom line first:**
- The broad message ("steering success ≠ semantic representation") is **not new**. At least six 2026 papers make versions of it, and one (Taylor et al., NeurIPS 2026) does it **in a VLM** with difference-of-means directions.
- What I could not find anywhere is **the mechanism stated as a theorem with computable weights**: a difference-of-means vector equals the adjusted concept vector plus each contrast-set imbalance δ_z times that confound's vector. First-order steering is additive, so the vector replays each confound with weight δ_z, and stratifying removes it.
- That predicts the empirical failures those papers report (answer-letter capture, label-bias injection, index-following, probe-only effects). A second result turns the usual validation checks (permutation, held-out probe, same-evaluator gradient-matched controls) into decodability checks.
- **That is the novelty claim**: a unifying first-order account with quantitative weights, verified where ground truth is known, not "steering is fragile".

Searched 2026-12-03/04 (arXiv, ACL Anthology, NeurIPS 2026 virtual site, plus the Consensus report you sent). This is not an exhaustive systematic review. Papers marked *(abstract only)* were not read in full.

---

## 1. Map of the field (what is already claimed)

### 1.1 "Steering directions are not unique / not semantic"

| Paper | What it shows | How it relates to our identity |
|---|---|---|
| **Venkatesh & Kurapath 2026**, *On the Non-Identifiability of Steering Vectors in LLMs* (arXiv:2602.06801, v4) | Steering vectors are non-identifiable: anything in the Jacobian null space can be added without changing outputs; orthogonal perturbations are nearly as effective | About *which direction*. Ours is about *what the evaluation measures*. Their null-space argument and our identity are both first-order, but they never connect steering effect to observational contrast |
| **Gao, Peng, Wakamiya, Aramaki 2026** (arXiv:2608.22985; methods section read) | CAA effect sits in a low-rank output-sensitive (gradient-SVD) subspace: 15.4% of norm keeps 96.3% of the effect; Jacobian predictions agree (r = .83–.96); the effect follows answer-extraction index, not semantics. LLMs only | **Closest empirical neighbour.** Our identity explains why: the effect = ḡᵀμ = the output contrast between the contrast classes. Whatever differs in the output between those classes (here, extraction indices) is what steering reproduces |
| **Taylor, Shah, Wu, Gurivireddy, Capetz 2026**, NeurIPS 2026 *(abstract only)* | **In a VLM**, a difference-of-means direction for a visual attribute captures an answer-letter component; steering "passes the standard bar" while not representing the attribute | **Kills any "first VLM steering audit" claim.** Our identity predicts their finding in one line: the contrast set's output difference includes the answer letter, so steering replays it |
| **Yuan & Vlachos 2026**, *Evaluating the Semantic Specificity of Representation Steering* (arXiv:2608.29431) *(abstract only)* | Steering that seems to repair contradiction blindness "merely injects a global label bias"; accuracy on already-solved rules drops from 99.6% to 40.4% | Same mechanism: the output contrast between the steering classes *is* a label bias. Their "direct logit-bias equivalence" control is a special case of comparing the steering effect to the observational margin |
| **Luo, Liang, Xuan 2026**, *SteerCheck* (arXiv:2608.24335) | Sign-randomised null controls leak alignment (ρ = .94 between cosine and effect); preregistered gate fails | About control design. Our Proposition 2 shows gradient-matched controls scored on the anchor evaluator are degenerate, and Proposition 3 gives an exact null |
| **Mashayekhi et al. 2026**, BlackboxNLP | One random control realisation hides large variation | Proposition 3 removes control sampling (exact Beta null) |
| **Tiwari et al. 2026**, *Decodability is Not Causality* (arXiv:2609.18080) | Probe-aligned and behaviour-driving SAE features overlap ~12%; probe-only features mainly move the probe | Our Corollary: a post-hoc probe is moved by its own margin by *any* decodable concept's mean shift, used or not |
| **Wang et al. 2026**, *Read-Best Is Not Steer-Best* (arXiv:2609.22135) | Omni-modal models (text, audio, image): the probe-best layer ≠ the steer-best layer | Consistent with ρ varying across layers (decodability vs linear mediation) |
| **Tan et al. 2024**, *Analysing the Generalisation and Reliability of Steering Vectors* (arXiv:2407.12404) | Steering is unreliable; spurious prompt-template factors contribute | An early report of the confound our identity formalises |

### 1.2 Foundations we must cite and position against

| Paper | Relation |
|---|---|
| **Park, Choe, Veitch, ICML 2024**, *The Linear Representation Hypothesis and the Geometry of LLMs* (arXiv:2311.03658) | Unifies probe (unembedding) and steering (embedding) representations through a *causal inner product* built from counterfactual pairs. **Most important theoretical neighbour.** Difference: they ask when a direction is *the* representation. We ask what a steering *experiment* measures, and show that for mean-difference vectors it measures the observational contrast. Their counterfactual-pair construction is exactly the "conditioning" lever our identity says controls the result |
| **Im & Li 2025**, *A Unified Understanding and Evaluation of Steering Methods* (arXiv:2502.02716) | Proves mean-of-differences is the optimal steering vector for moving negatives towards positives. The same linear algebra viewed from method design; we use it to critique evaluation |
| **Joshi, Mueller, Klindt, Brendel, Reizinger, Sridhar 2026**, *Causality is Key for Interpretability Claims to Generalise* (arXiv:2602.16698) | Position paper: separate associational from interventional estimands (Pearl's ladder). **Our identity is a concrete instance:** for mean-difference steering, the interventional estimand collapses onto the associational one at first order. Cite as the framing we make precise |
| **Haufe et al. 2014**, patterns vs filters (NeuroImage) | A class-mean "pattern" ≠ a classifier "filter". Explains why cos(v, gradient) is small yet the effect equals the margin |
| **Hewitt & Liang 2019** (control tasks); **Elazar et al. 2021** (amnesic probing); **Canby et al. 2025** (completeness/selectivity with validation probes) | Probe-validity lineage. Corollary 2 says validation probes on mean-difference edits measure decodability |
| **Contrastive Covariance Subspaces for Activation Steering** (arXiv:2610.14025) *(abstract only)* | Shows dataset confounds corrupt steering vectors and proposes projections. A method-side fix; our identity says *how much* a confound leaks (its share of the margin) |

### 1.3 CLIP / vision and pedestrian intention (application side)

- **Joseph et al. 2025**, *Steering CLIP's vision transformer with SAEs* (arXiv:2504.08729): steerability metrics for CLIP, but no evaluation-validity analysis.
- **ClipCross** (Uziel & Bialer, WACV 2025), **PedVLM** (Munir et al., OJITS 2025), **PedestrianQA** (Mishra et al., ICRA 2026), and concept bottlenecks + integrated gradients for crossing intention (Novo, Sci. Rep. 2026): all predictive or interpretable-by-design. **None run intervention audits.** *(Taken from the Consensus report; not individually re-checked.)*

---

## 2. What is new here (the contribution claims, ranked by strength)

| # | Claim | Status vs literature | Strength |
|---|---|---|---|
| N1 | **Confound-replay theorem:** M_c^P = M_c^adj + Σ δ_z M_z, so e(M_c^P) = e(M_c^adj) + Σ δ_z e(M_z) at first order; stratified construction removes the terms. Toy-verified: slope 1.000, intercept −0.004 | Not found. Closest: Taylor et al. and Yuan & Vlachos (empirical cases); Contrastive Covariance Subspaces (a method fix); Park et al. (counterfactual pairs) | **High.** Simple, general, quantitative, and checkable on others' setups |
| N2 | **ρ_S = linear mediated fraction** of the observational contrast through site S (exact for affine readouts). Toy: ≈ 0.97 for shallow probes, ≈ 0.21 for the model's own output, so it is a measurement, not a constant | Not found | **Medium** |
| N3 | **Unification:** one identity predicts answer-letter capture (Taylor et al.), label-bias injection (Yuan & Vlachos), extraction-index following (Gao et al.), probe-only effects (Tiwari et al.) | New synthesis | **High** if the predictions match their reported numbers in a re-analysis or replication |
| N4 | **Check reduction:** label permutation, held-out or cross-fitted probes and same-evaluator gradient-matched controls reduce to decodability checks for mean-difference vectors | Partially anticipated (control tasks, SteerCheck), not proved | **Medium** |
| N5 | **Intervention-free prediction** of steering effects from observational contrasts | Not found | **Low (demoted).** Works for shallow probes; fails for native outputs (toy ρ ≈ 0.21). Keep only as a probe-side result |
| N6 | **Encoder corollary:** in a frozen encoder (CLIP) with no native output for the concept, every steering evaluation is a post-hoc readout, so mean-difference steering claims there reduce to decodability. Pedestrian-intention steering on PIE is a worked case | Not found | **Medium.** Narrower, but it is your data |
| N7 | **Exact Beta null** for cross-evaluator gradient-matched tests | Not found | **Low-medium.** Secondary method |

## 3. Reviewer objections and answers

| Objection | Answer |
|---|---|
| "It's just a first-order Taylor expansion; folklore." | The algebra is elementary. The contribution is that (a) the field's standard checks keep treating the observational contrast as causal evidence; (b) no paper states the identity or uses ρ; (c) one line predicts four 2026 empirical failure reports. Back this up with a literature audit of recent steering papers' validation evidence (plan E5) |
| "Steering is evaluated on model behaviour, not probes, so this doesn't apply." | The identity holds for any differentiable evaluator, including the model's own logits. For native outputs, ρ ≈ 1 means the output contrast is linearly mediated at the layer: a legitimate, *weak* causal claim (mediation of a contrast, not representation of a concept). The confound result (toy experiment) shows the native case is affected too: a confounded contrast set steers native behaviour by exactly the confound's share |
| "Real models are nonlinear, so ρ ≠ 1." | Agreed, and shown (toy native ρ ≈ 0.21). The main theorem (confound replay) does not need ρ = 1; it needs first-order additivity, which held to ~1–3% |
| "Taylor et al. / Yuan & Vlachos already showed confounds." | Empirically, case by case, with bespoke controls. We give the general mechanism and a quantitative prediction (how *much* steering a confound produces = its share of the observational margin) |
| "Your main data (PIE) is negative and small." | PIE is the worked case; the theory and the toy-transformer and LLM checks carry the generality. PSI adds a second dataset with multi-annotator labels |

## 4. Novelty risk rating

- **Probability the core identity appears explicitly in a paper I missed:** moderate (~25–35%). It is simple enough that someone may have written it in an appendix. Mitigation: before submission, a targeted search of the CAA/ITI/RepE/AxBench and "causal inner product" follow-up literature, and an email to one interpretability researcher.
- **Probability the *unification + measurement + check-reduction* package is already published:** low (≤ 10%) as of 2026-12-04.
- **Best venue fit:** an interpretability workshop (ICML/NeurIPS MechInterp, BlackboxNLP) as a short paper, or TMLR as a full paper with the LLM replication and literature audit.

## 5. Sources

- Venkatesh & Kurapath 2026: https://arxiv.org/abs/2602.06801
- Gao et al. 2026: https://arxiv.org/abs/2608.22985
- Taylor et al. 2026 (NeurIPS): https://neurips.cc/virtual/2026/165986
- Yuan & Vlachos 2026: https://arxiv.org/abs/2608.29431
- SteerCheck 2026: https://arxiv.org/abs/2608.24335
- Mashayekhi et al. 2026: https://aclanthology.org/2026.blackboxnlp-1.73/
- Tiwari et al. 2026: https://arxiv.org/abs/2609.18080
- Wang et al. 2026: https://arxiv.org/abs/2609.22135
- Tan et al. 2024: https://arxiv.org/abs/2407.12404
- Park, Choe, Veitch 2024: https://arxiv.org/abs/2311.03658
- Im & Li 2025: https://arxiv.org/abs/2502.02716
- Joshi et al. 2026: https://arxiv.org/abs/2602.16698
- Contrastive Covariance Subspaces 2026: https://arxiv.org/abs/2610.14025
- Joseph et al. 2025: https://arxiv.org/abs/2504.08729
- Canby et al. 2025: https://arxiv.org/abs/2408.15510
