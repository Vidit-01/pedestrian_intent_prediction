# Phase 2b Step 2: Shapley decomposition of S1 = R1 − R3

**Tag: diagnostic on frozen test scores.** Existing scores only; the fixed R1-cues model (`stageB_models.pkl`, fitted on
train, never refit). Method in `prereg_2b.md` §3; code `src/shapley.py`; numbers in `shapley_test.json`,
`shapley_val.json`. Brackets: 95% clip-cluster CIs (2,000 resamples, the same clip resamples for all 16 subsets).

**Checks passed:**
- v(no cue perceived) equals the frozen R1-cues AUC, and v(all perceived) equals the frozen R3 AUC: test 0.777 and 0.614; val 0.804 and 0.498.
- The four Shapley values sum to S1 (to 1e-12).

| Cue | Test: share of S1 | Test: Shapley value | Val: share of S1 | Val: Shapley value |
|---|---|---|---|---|
| **walking** | **61%** | **+0.098 [+0.05, +0.15]** | 38% | +0.117 [+0.07, +0.16] |
| **control** | **39%** | +0.064 [−0.01, +0.12] | 54% | **+0.164 [+0.08, +0.25]** |
| intersection | 0% | +0.000 [−0.03, +0.03] | 8% | +0.023 [−0.04, +0.06] |
| looking | 0% | −0.000 [−0.01, +0.01] | 0% | +0.001 [−0.01, +0.01] |
| **S1 = R1 − R3** | | **+0.163 [+0.07, +0.25]** | | +0.306 [+0.19, +0.41] |
| n / crossers / clips | | 694 / 197 / 19 | | 239 / 53 / 11 |

## What it shows

- **Walking and traffic control account for all of S1 on both splits:** 100% on test, 92% on val. Looking and intersection contribute nothing; every CI includes 0 and the point values are below 0.025.
- **Walking is the only contribution whose CI excludes 0 on test** (+0.098, 61% of S1). Control's test CI just touches 0 (−0.01).
- **On val, control was the larger share** (54%, CI excluding 0). The order swaps between splits, exactly as in the one-at-a-time swap diagnostic (D25). The Shapley values average over all orders of swapping, so this swap is not an artefact of which cue is swapped first.
- **This sharpens §7.9 of `RESULTS_OVERALL.md`.** The one-at-a-time swaps there (true cues, one cue perceived) do not add up to S1: they sum to 0.153 against S1 = 0.163 on test, and to 0.221 against 0.306 on val. The Shapley split is exactly additive and gives each cue its order-averaged share.
