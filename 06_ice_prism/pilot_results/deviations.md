# deviations.md

Departures from, and operational interpretations of, `ICE/pilot.md`.

1. **Gates 2 and 3 on human data were not run.** They need a VR or simulator study, ethics approval and participants. The Gate 3 model comparison was run on synthetic data within Gate 1b, and is not a Gate 3 result.
2. **The JEPA test (§5) was deferred,** because the protocol places it after Gate 3.
3. **Event labels in Gate 1 are rule-derived proxies** from existing annotations, because neither dataset has event states. Inter-annotator agreement could not be computed, so the Gate 1 agreement criterion is unevaluated.
4. **"Direct classifier" comparison.** The pre-registered event-signal test was B2 vs B1 (the classifier with ego and context). The literal "direct classifier" B0 is also reported; B2 does not beat it on either dataset.
5. **Prediction target** is crossing onset within 1.5 s of a 16-frame observation, with windows containing crossing excluded. Negatives are not matched for time to track end.
6. **PIE class imbalance:** B0–B3 training used a positive-class weight, so reported probabilities are not calibrated. ECE reflects that.
7. **Metric gaps:** no constant-velocity baseline for ADE/FDE; TTC is a noisy looming-based proxy without metric distance.
8. **M5** is a gap-acceptance logistic hazard for crossing only, so it has no event NLL. The IRL and evidence-accumulation versions were not implemented. On this simulator M5 matches the generating mechanism closely by construction.
9. **Response loss (M4) granularity:** per-stratum observed contrasts (baseline state × TTC tertile, at least 8 trials per cell), with λ fixed at 1.0. Other forms of the objective were not explored.
10. **Candidate set for M2-all/M3:** the 4 training levels. Held-out levels are evaluated through the assigned-profile input.
11. **Ran on Kaggle CPU**, because the account's weekly GPU quota was exhausted. Results are unaffected; only runtime is.
12. **Fixed training budget, no hyperparameter tuning,** applied identically to all models.
13. **Simulator parameters** were set before the frozen configuration, from the simulator alone.
