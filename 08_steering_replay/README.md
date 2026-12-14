# Steering Vectors Replay Their Contrast Sets

**Research package, 2026-12-04.** It supersedes the v1 brief ("readout-gradient audit") and v2 ("steering is decoding in disguise").

## The idea in five sentences

1. A difference-of-means steering vector equals the "pure concept" vector **plus every other imbalance of the contrast set it was built from, each weighted by how imbalanced it is**.
2. First-order steering effects add up, so the vector replays each confound with that weight: e.g. 85/15 imbalance → 0.7 × the confound's own effect. Stratifying the contrast set (adjustment) removes it.
3. Separately, a probe trained to read a concept is moved by that concept's vector **whether or not the model uses the concept**. So probe-scored steering, permutation tests and held-out-probe tests certify decodability, not use, which is all a frozen encoder like CLIP can ever offer for "pedestrian intention".
4. This one mechanism explains several 2026 steering failure reports (answer-letter capture in VLMs, label-bias injection, answer-index following, probe-only effects) and predicts their size.
5. In a trained transformer with known ground truth, the confound's share tracked its imbalance with **slope 1.000** (3 seeds, 21 contrast sets), and an unused concept "steered" a probe by its full margin while leaving the model's output at ≈ 0.

## What's honest about it

- **Not new:** "steering ≠ semantics". At least six 2026 papers say it, including one in a VLM (`03`).
- **New (as far as found):** the decomposition theorem with computable weights, the probe corollary as a formal reduction of standard checks, and their verification where ground truth is known.
- **Retracted from v2:** "steering effect = the evaluator's observational gap (ρ ≈ 1)". It holds for shallow probes (ρ ≈ 0.97) but **fails for a model's own output (ρ ≈ 0.21)**. ρ survives only as a measurement.
- **Biggest gap:** no pretrained-model test yet. The LLM answer-letter experiment (plan E2) is the step that makes this a general paper.

## Files

| File | What it is |
|---|---|
| `01_IDEA.md` | The idea in plain words, why it matters, contributions, what is *not* claimed, abstract draft |
| `02_THEORY.md` | Setup, Theorem 1 (confound replay, robust), Theorem 2 (margin identity, scoped), corollaries for permutation, held-out-probe and gradient-matched checks, the Proposition 3 test, failure modes |
| `03_NOVELTY_AND_RELATED_WORK.md` | Map of the 2024–2026 literature, closest papers, what is new vs not, reviewer objections and answers, novelty-risk estimate |
| `04_EVIDENCE_SO_FAR.md` | Trained-transformer results, the PIE R3/R4 numbers read through the theory, synthetic checks, evidence gaps |
| `05_EXPERIMENT_PLAN.md` | Stage 0 on your PIE features (1 day), core experiments (LLM, PIE, PSI, literature audit), kill criteria, timeline |
| `rashomon_steering_audit.py` | Day-1 script: ρ, margins, the Theorem 1 confound decomposition (`--confounds`), Rashomon geometry, Proposition 3 test. Validated on synthetic data; **the CLIP path is untested** (no weights reachable here) |
| `toy_steering_replays_contrast.png` | Figure: (a) confound replay sweep, (b) an unused concept moves a probe but not the model |

## Do this next

1. **Stage 0 on PIE** (`05`, about 1 day): measure ρ and the confound shares of your intention vector (action, box size, vertical position, context) with `--confounds`.
2. **E2, the LLM answer-letter sweep:** the one experiment that turns this from a toy-verified theorem into a general result.
3. Only then, PSI 2.0.
