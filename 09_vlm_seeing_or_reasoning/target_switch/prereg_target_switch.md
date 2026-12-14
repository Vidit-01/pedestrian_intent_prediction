# Pre-registration: same-scene target switch and walking correction through Qwen's reader (PIE)

**Status.** Written on 8 Dec 2026 after Stage 0, before any new inference. Hashes are in `frozen_ts.json`. Deviations: `deviations_ts.md` (TS-xx).

**Model and frozen pieces.**
- Model: Qwen2.5-VL-3B, rev 6628554, fp16 backbone with an fp32 output-layer copy (D14), deterministic settings (D24/D28).
- Unchanged from the frozen PIE study: prompts, views, answer-order averaging, s = log P(Yes) − log P(No), calibration (a, b, c), readers, bootstrap.

## 1. Target-switch pair analysis: dropped by the gate

**Eligibility** (Stage 0b, `src/pairs_eligibility.py`):
- A is a PIE test S1 crosser, with its existing window.
- B is another pedestrian in the same video with:
  - a box on all 16 frames of A's window;
  - crossing == 0;
  - per-frame "not-crossing" on every frame from t0 to t15 + 60 (sensitivity cohort: to A's crossing point);
  - no size or occlusion filter (TS-05).
- B's cues use the frozen window-level definitions (TS-02).

**Weights.** Each encounter has total weight 1. A gets weight 1; each of its k Bs gets 1/k, and each pair 1/k.

**Pair lists.** `results/pairs_primary_test.csv` and `results/pairs_sensitivity_test.csv`. They contain identical pairs; the SHA-256 over the sorted key columns (clip, A, f0, f1, B) is `00bc8172c5fec932e4e30b47332333f46632cba8e6e52d06cd40216996a5e892`.

**Gate result.**
- PIE test: 12 encounters, 4 clips, so **STOP** (< 20 encounters and < 5 clips).
- JAAD test: 6 encounters, 2 clips, so STOP if used alone.
- So no pair inference is run. The Stage 4 contrast family, the pair subgroups, the box-following checks and the qualitative pair figure are not carried out.

**Stage 0a** (pooled vs within-clip AUC, existing scores) is descriptive and already reported.

## 2. Stage 3a: walking correction on all 694 PIE test tracks (text only)

**Inputs.**
- Frozen test perception scores (runs TD3a–c) at the frozen views.
- Perceived cues under (a) s > 0, (b) s > t_c and (c) Platt > 0.5, from `frozen_calib.json`.
- Control is 3-level from perceived signal and crosswalk, as in the frozen R4 (run TD5).
- Speed sentence on (primary) and off (secondary); both answer orders, averaged.

**Prompt variants** (frozen R4 template, `prompts.text_prompt`):

| Name | walking | other four cues |
|---|---|---|
| R4 | perceived | perceived |
| R4walk | oracle | perceived |
| R4walkFP | oracle only where perceived 1 and oracle 0 | perceived |
| R4walkFN | oracle only where perceived 0 and oracle 1 | perceived |
| R2walkwrong | perceived | oracle |

**Passes.**
- 41,640 prompt slots hold 1,520 distinct texts. 1,450 were already scored in the frozen test runs TD5 (R4(a)) and TC (R2).
- Text passes are deterministic (determinism 0 in TD5/TC), so a cached text keeps its frozen score, and each new text is scored once (TS-07).
- **70 new passes** (`jobs/jobs_TS3A.jsonl`) on Kaggle T4, in the same environment as the PIE test runs. No local GPU.

**Sanity checks** (must hold, or nothing is reported):
- The rebuilt R4(a) texts equal the frozen TD5 texts: checked, 2,776 of 2,776.
- R4(a) AUC reproduces the frozen 0.577 exactly.
- R2 (oracle) reproduces the frozen 0.680.
- 70 of 70 new passes scored, 0 NaN.

**Endpoints.**
- AUC of each variant over the 694 test tracks.
- Paired differences, 95% clip-cluster bootstrap CI (2,000 resamples, seed 0, `sor_stats.diff_ci`), and a two-sided bootstrap p (`calib.pboot`).

**Primary family** (calibration (a), speed on; Holm over the 4):
1. **R4walk − R4** (primary contrast)
2. R4walkFP − R4
3. R4walkFN − R4
4. R2 − R2walkwrong (the AUC that perceived walking costs when everything else is true)

**Secondary.** The same contrasts under (b) and (c), and with speed off. Also the share of P1 (R2 − R4) recovered by R4walk: (R4walk − R4) / (R2 − R4), descriptive.

**Interpretation table.**

| Observation | Reading |
|---|---|
| R4walk − R4 clearly > 0 (CI excludes 0) | Replacing one named perception error (walking) raises the VLM's prediction AUC; walking perception is a working part of P1 |
| R4walkFP carries most of the gain under (a), and FN under (c) | The cost follows the calibration's error type: over-calling walking (a), under-calling it (c) |
| R2 − R2walkwrong ≈ R4walk − R4 | The walking error costs about the same with true or perceived other cues (additive) |
| R4walk − R4 ≈ 0 | Walking errors don't matter to Qwen's reader here, unlike the fixed supervised reader (Shapley 61% of S1); the cost sits in the reader's use of walking |

**Qualitative examples.** Not applicable (pair analysis dropped).
