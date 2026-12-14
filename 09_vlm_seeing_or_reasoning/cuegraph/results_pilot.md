# CueGraph v2 pilot (Experiments 1–3): results

Run 12 Dec 2026 on local CPU, about 35 minutes of training. Spec: `prereg_cuegraph_pilot.md`, committed (4594cd2) before any fit. Deviations: `deviations_cuegraph.md` (CG-01 to CG-05). Numbers: `results_pilot.json`. Figure: `fig1_gates.png`.

## Verdict under the frozen rules

| Rule | Result | Decision |
|---|---|---|
| E1: ENC-temporal − G6-temporal on PIE test | **−0.135 [−0.174, −0.102]** (fused G6+ENC: −0.120 [−0.157, −0.089]) | **STOP CueGraph** |
| E2: CG (λ_c 0.3) − G6+ENC-temporal | +0.044 [+0.028, +0.067] | Concepts not reduced to interpretability-only |
| G1: VoI regret against random at 30 % | 0.058 against 0.069 | Not dropped by G1 |
| G2: VoI keeps ≥ 90 % of the gain at ≤ 30 % | The full gain is **negative** (Stage AB 0.926 < Stage A 0.935) | **Not met** |

**The pre-registered outcome is STOP.** On the standard PIE test, a box-only GRU (0.935) beats every model that uses the vision tower.

## But the stop rests on the window-phase shortcut (secondary analysis; flagged for decision)

| Model | PIE test (S1) | PIE test, phase-matched | PIE → JAAD |
|---|---|---|---|
| G6-LR (paper 1) | 0.871 [0.834, 0.903] | 0.702 [0.616, 0.776] | 0.551 |
| **G6-temporal (Stage A)** | **0.935** [0.901, 0.966] | **0.571** [0.515, 0.619] | 0.538 |
| ENC-MLP | 0.813 | 0.715 | 0.552 |
| ENC-temporal | 0.800 | 0.711 | 0.573 |
| G6+ENC-temporal | 0.815 | 0.727 | 0.557 |
| CG, λ_c 0.3 (val-selected) | 0.859 [0.815, 0.900] | 0.748 | 0.566 |
| CG concept-only | 0.926 [0.883, 0.963] | 0.756 | 0.555 |
| CG residual-only | 0.870 | 0.744 | 0.554 |
| CG binarised | 0.862 | 0.736 | 0.569 |
| CG + full frame | 0.888 | **0.785** [0.714, 0.841] | 0.542 |
| SCR-probe-3B (paper 1, reference) | 0.762 | – | – |
| R0-C2-3B (paper 1, reference) | 0.602 | – | – |

Seed sd is ≤ 0.013 throughout. JAAD CIs are about ±0.11.

- **Phase-matched test:** Stage A falls from 0.935 to 0.571 when non-crossers get windows at the same track phase as crossers. The vision models lose much less. On that set, G6+ENC − G6-temporal = **+0.156 [+0.098, +0.217]**.
  - So Stage A's lead on the standard test is mostly the window-phase shortcut, the same one SC-02 found in paper 1.
  - CueGraph's own protocol (S3) names phase-matched evaluation as required, but the frozen stop rule was written on the standard test.
  - **This is not resolved here.** Also, the PM set comes from the SCR-PM run, which is itself held at SC-06; its vision features reproduce S1 to 3.6e-4 (CG-03).
- **Ego motion (CG-05, post hoc):** per-frame box motion tracks ego speed (Spearman 0.3–0.5).
  - Within ego-speed terciles, Stage A still scores 0.87 / 0.88 / 0.81.
  - So ego speed explains part of Stage A, but not most of it; phase explains more.
  - The ENC models fall to 0.52–0.54 in the fastest tercile.
- **PIE → JAAD transfer collapses for every model:** 0.54–0.57, with CIs including 0.5.

## Concept controls (Table 2, PIE test; mean over 5 seeds)

| λ_c | Test AUC | Permutation drop | Walking intervention Δlogit (+4 vs −4) | Concept AUC: walking / looking / signal / crosswalk / intersection |
|---|---|---|---|---|
| 0 | 0.851 | 0.029 | −0.23 | 0.55 / 0.50 / 0.71 / 0.45 / 0.54 |
| 0.1 | 0.853 | 0.020 | −0.17 | 0.78 / 0.67 / 0.89 / 0.82 / 0.83 |
| **0.3** | 0.859 | 0.013 | +0.08 | 0.81 / 0.70 / 0.91 / 0.88 / 0.87 |
| 1 | 0.860 | 0.010 | +0.24 | 0.82 / 0.71 / 0.92 / 0.88 / 0.87 |
| 3 | 0.860 | 0.008 | +0.42 | 0.82 / 0.72 / 0.92 / 0.88 / 0.87 |

- The concept heads learn the cues: signal 0.91, crosswalk 0.88 and walking 0.81 on PIE test. On JAAD: walking 0.81, intersection 0.77, the others 0.53–0.64.
- **The crossing head barely uses them, though:**
  - shuffling the concepts costs only about 0.01 AUC;
  - forcing "walking" from −4 to +4 moves the crossing logit by +0.08 at the selected λ_c;
  - the sign flips below λ_c 0.3.
- E2 passes on accuracy, but the controls don't show the concepts doing the work.
- Concept-only (0.926) beats concepts + residual (0.859). The 16-d residual mainly lets the model overfit the vision features.

## Gate study (Experiment 3)

Stage A = G6-temporal and Stage AB = CG concept-only (best on val, 0.902).

- **On PIE test, Stage AB is slightly worse than Stage A** (0.926 against 0.935), so no gate can keep "90 % of the gain".
- **All deployable gates sit within ±0.006 AUC of Stage A** at every budget. At 30 % the VoI gate scores 0.936, entropy 0.934 and random 0.931. The VoI minus entropy and VoI minus random CIs both include 0.
- **VoI barely predicts the realised benefit:** Spearman 0.09 with the realised Δ.
- **The oracle reaches 0.960 at 30 %.** Per-track complementarity exists, but nothing that Stage A can see predicts it.
- **Phase-matched set (secondary):**
  - Stage AB beats Stage A by a lot (0.756 against 0.571).
  - The VoI gate, trained on standard-window targets, is anti-correlated with the benefit (Spearman −0.46) and is the worst gate.
  - The size gate does best there (0.699 at 30 %; Spearman +0.45).

## What this means

1. **As frozen, the pilot says STOP.** The vision tower doesn't beat a box-only temporal model on the standard PIE test.
2. **That stop is driven by the shortcut CueGraph was meant to control.** On phase-matched windows the ranking reverses: vision with concepts is about 0.75–0.79 against 0.57 for box-only. Whether the stop rule should be read on the phase-matched set is the user's decision. It would be a post-hoc change of the primary rule.
3. **Even on the phase-matched set, two problems remain:**
   - the concept route adds little that is causally used;
   - the learned VoI gate fails, because its training targets come from standard windows, where the shortcut decides who benefits.
   - A gate study would need phase-matched training windows.
4. **Transfer to JAAD is near chance** for every model.
