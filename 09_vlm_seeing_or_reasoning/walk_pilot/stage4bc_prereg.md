# Walk pilot Stages 4b and 4c, pre-registration

Written and committed on 11 Dec 2026, **before any 4b or 4c number was computed and before any 4c pass was run**.
The brief is the user's message of 11 Dec ("Two cheaper steps answer the same question"), logged as WP-23.

**Already known when this was written (computed from frozen probe-study outputs, no Stage 3 scores involved).**
On PIE test, the frozen walking probe has continuous AUC 0.862. Its delivered binary estimate (p > 0.5) has walking AUC 0.752 and a yes-rate of 0.262, against a walking prevalence of 0.313.
The cross-fitted probe in Stage 4a has continuous AUC 0.839 and binary AUC 0.762.
So the 0.762 vs 0.862 gap is mostly binary vs continuous AUC, not train + val vs test.

## Stage 4b: controlled-noise simulation (CPU; PIE train + val, 1,082 tracks; Stage 3 scores)

**Flip grid.** Flip fraction f ∈ {0, 0.025, …, 0.40} (17 levels), with 200 draws per level.

**Common random numbers.** Draw d uses `numpy.random.default_rng(d)` to give each track one uniform u_i. Each track keeps that u_i at every f, so flips are nested as f grows.

**Two error models:**
- **Random.** Track i is flipped if u_i < f.
- **Structured.** Track i is flipped if u_i < r_i, with r_i = f · m_i / mean(m). Here m_i = 2 for the smallest frozen box-height tercile (tercile 0, `frozen.json` edges) and 1 otherwise. The overall flip rate stays f, and small pedestrians are flipped twice as often as the rest.

**Per estimate ŵ:**
- walking AUC of the binary ŵ against the annotation;
- T = PT-walk if ŵ = 1, else PT-stand (both are order means);
- gain = AUC(T) − AUC(C0) for crossing.

**Output.** For each f and each error model: the mean, 2.5th and 97.5th percentiles over draws of walking AUC and gain.
- **Gain at walking AUC 0.80, 0.85 and 0.90.** Linear interpolation of the mean gain against the mean walking AUC over the grid; the percentiles are interpolated the same way.
- **Uncertainty.** The draw spread covers flip randomness only, not track sampling.
- **Sampling-error scale.** For scale, the clip-bootstrap CI of T1 − C0 on the same tracks is ±0.037 wide.
- **Random flips are optimistic.** They are read as an upper bound; the structured model is the one used for the decision.

## Stage 4c: frozen test evaluation of the probe-delivered sentence (Kaggle)
This is a **frozen re-evaluation of a previously analysed split.** PIE test was used in the main study and in the probe study.

**Estimator.** The frozen primary walking probe from the probe study: Q L27 static, trained on PIE train, p from `probe/outputs/stage5/predictions_pie_probe.csv` (`walking_primary`). The rule is ŵ = 1 if p > 0.5. No refitting. The analysis records the sha256 of the csv.

**Passes.**
- All 694 PIE test tracks, both answer orders, in one Kaggle run.
- Three passes per track: P0 (the R0-C2 prompt, the frozen `jobs_R0_test.jsonl` C2 texts), PT-walk and PT-stand. That is 4,164 passes.
- Same scorer, hooks off, the D12 fp32-vision NaN retry, all passes of a track on one GPU, GPU UUID logged.

**Data-validity checks (the only stop rule).**
- 4,164 passes, 0 NaN after D12, one GPU per track.
- Diagnostic only: P0 against the cached test R0-C2 scores (`seeing_or_reasoning/outputs/t_tr0`), reported as max |Δs| and the count above 1e-3.

**Primary.** T-probe − C0 on test, with T-probe = PT-walk if ŵ = 1, else PT-stand.
- Clip bootstrap over the 19 test clips: B = 2000, seed 0, percentile 95% CI, one-sided p = (1 + #{Δ ≤ 0}) / (B + 1).
- Judged against δ = 0.03.

**Secondary (descriptive).**
- **T1 − C0 on test**, with T1 using the annotated walking label: the reference ceiling.
- **T-probe − probe label alone** (ŵ as the crossing score).
- **T-probe and C0 by frozen scale tercile.**
- **Yes-rate vs prevalence on test**, for the probe's binary ŵ.
- **Native-answer rows** (native s = `native_walking` in the same csv, the probe study's order-mean test D3 walking answer):
  - native s > 0;
  - native at the threshold that matches walking prevalence on PIE train + val, fixed from those splits.
  - For each of these two native estimates, reported in the same row: its yes-rate, its binary walking AUC and T − C0.

## Decision (the user's table)

| Stage 4c and 4b result | Next |
|---|---|
| T-probe − C0 on test: lower 95% bound > 0 | **Repair shown with predicted walking.** Stage 4 skipped or optional; write it up |
| Not clear on test, **and** under structured errors the mean gain at walking AUC 0.85 or 0.90 is ≥ δ | **Stage 4 justified.** Target walking AUC = the smallest grid AUC at which the structured mean gain is ≥ δ |
| Under structured errors the mean gain at walking AUC 0.90 is < δ | **Skip Stage 4.** Report the dose-response and stop |

- **The tables can conflict.** If the first row holds and the last row also holds, both are reported.
- **Stage 4 needs the user's approval in every case.**
