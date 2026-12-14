# Freeze addendum: Qwen2.5-VL-7B-Instruct (replication model)

**Status: FROZEN. Approved by the user on 2026-12-09 and committed before any 7B test-set GPU job. `frozen_7b.json` sha256 `ceb374cf01574e634ca3ccfed1b9476e6e71ef57d932b37d749ca9035b94555d`.** The prereg (`seeing_or_reasoning/prereg.md`, line 6) requires this addendum to be committed before any 7B test run.

## 1. What is frozen

The file is `scale_7b/frozen_7b.json` (sha256 prefix `ceb374cf01574e63`). It was produced by the unchanged `seeing_or_reasoning/src/analysis.py freeze`, run on 7B val outputs only.

| Field | 7B value | 3B value (`frozen.json`) |
|---|---|---|
| Model | `Qwen/Qwen2.5-VL-7B-Instruct` @ `cc594898137f460bfe9f0759e9844b3ce807cfb5` | Qwen2.5-VL-3B @ `66285546…` |
| Best view: walking / looking / crosswalk / **signal** / intersection | person / person / full / **full** / full | person / person / full / **scene** / full |
| Tercile edges (px) | 89.91, 132.35 | identical (model-independent) |
| G threshold `t_balacc` | 0.1827 | identical (model-independent) |
| U30 fraction | 0.30 | identical |
| Combiner R2_sp1 (coef on logit G, s; intercept) | 0.887, 1.093; 3.059 | 0.995, 4.292; 2.247 |
| Combiner R4_sp1 | 0.924, 0.442; 1.304 | 0.990, 1.139; 0.478 |
| Combiner C1 | 0.947, 0.161; 0.005 | 0.974, −0.761; −0.221 |
| Perceived-control rule | 2 if p_signal > 0.5, else 1 if p_crosswalk > 0.5, else 0 | identical |

Everything else is identical to the 3B pipeline:
- prompts, job texts, renderer and 672 px width;
- D14 (fp32 final norm and lm_head) and the D24/D28 determinism settings;
- G and R1 models, which are fitted on train;
- the estimands, the slices and the primary endpoint P1 = AUC(R2, speed on) − AUC(R4, speed on);
- the analysis code.

There are two 7B-specific inference details:
- one model copy is split over two GPUs (S7-04);
- the fp16 load of a bf16-native checkpoint (S7-06).

## 2. Val runs behind the freeze (8–9 Dec 2026)

| Run | Account | Passes | NaN | fp32 retries | Determinism max \|Δs\| |
|---|---|---|---|---|---|
| V7_D3a (perception, 120 tracks + C) | rushabh26 | 8,136 / 8,136 | 0 | 0 | 0 |
| V7_D3b (perception, 119 tracks) | rushabh26 | 2,380 / 2,380 | 0 | 0 | 0 |
| V7_R0V (R0 C1/C2) | yashdave12 | 956 / 956 | 0 | 0 | 0 |
| V7_D5 (R4(a), 7B best views) | yashdave12 | 956 / 956 | 0 | 0 | 0 |

- **Job coverage.** D3, C, R0 and D5 each cover their job file exactly.
- **Data.** Val data on both accounts was rebuilt with the unchanged scripts and matches the original build exactly (S7-13, S7-17).
- **Analysis chain.** `stageD.py perception`, then `stageC.py`, then `stageD.py final`, then `analysis.py freeze`. All four are unchanged and were run on a copy of the study inputs (`val_rushabh/study7b/`).
- **One input substitution.** In that copy, the C1/C2 columns of `stageB_val_predictions.csv` hold the 7B R0V scores (mean over both answer orders). The pilot-only columns C3–C6 and BLR are blank.

**Signal answer mass (S7-23).** The share of passes with Yes+No probability below 0.5 is:
- 41% for signal/full;
- 36% for signal/scene;
- 0% for every other cue/view, R2, R0 and R4.

This is reported, with no prompt change.

## 3. Val results (descriptive; clip-bootstrap 95% CI; n = 239, 53 crossers, 11 clips)

| Score | 7B val | 3B val |
|---|---|---|
| G (geometry) | 0.908 | 0.908 |
| R0 = C1 (video + speed) | 0.628 [0.452, 0.742] | 0.599 [0.413, 0.718] |
| R1-cues (oracle cues, LR) | 0.804 | 0.804 |
| R2, speed on | 0.767 [0.699, 0.826] | 0.761 [0.646, 0.824] |
| R2, speed off | 0.734 | 0.728 |
| R3 (perceived cues, R1 LR) | 0.617 | 0.498 |
| R4, speed on | 0.697 [0.594, 0.765] | 0.517 [0.419, 0.570] |
| R4, speed off | 0.579 | 0.509 |
| **P1 = R2_sp1 − R4_sp1** | **+0.070 [+0.004, +0.161]** | +0.244 [+0.171, +0.334] |

| Cue / view (perception AUC vs oracle) | 7B | 3B |
|---|---|---|
| walking / person | 0.822 | 0.803 |
| looking / person | 0.754 | 0.703 |
| crosswalk / full | 0.828 | 0.801 |
| signal / full | 0.855 | 0.792 |
| signal / scene | 0.842 | 0.847 |
| intersection / full | 0.832 | 0.850 |

None of these numbers was used to choose anything except what the frozen rules prescribe: the best view per cue (the highest all-track val AUC) and the val-fitted combiners.

## 4. Test plan after commit

The test data is rebuilt on yashdave12 and matches exactly (S7-17). The jobs are the frozen 3B test job files, unchanged except R4, which is built from 7B perception with `analysis.py perception --split test` using `frozen_7b.json`. Rough cost, from the val timings:

| Run | Jobs | Est. GPU-h |
|---|---|---|
| T7_D3 (all views, split into 3 parts) | 13,880 | ~20.5 |
| T7_R0 | 2,776 | ~6.0 |
| T7_C (R2 oracle) | frozen test C file | ~0.2–1.0 |
| T7_D5 (R4) | 2,776 | ~0.2 |
