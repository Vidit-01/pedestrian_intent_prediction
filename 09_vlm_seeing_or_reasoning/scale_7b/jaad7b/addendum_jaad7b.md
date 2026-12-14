# Addendum: JAAD transfer replication for Qwen2.5-VL-7B

**Tag:** external replication (JAAD, strict transfer), second model.

**Status:** frozen at the git commit that adds this file. That commit comes **before any Qwen2.5-VL-7B pass on JAAD** (train, val or test). Deviations are numbered S7-xx in `scale_7b/deviations_7b.md`.

**Base documents.** The 3B JAAD pre-registration (`jaad/prereg_jaad.md`) and its phase-matched R0 addendum (`jaad/prereg_jaad_addendum_pmR0.md`) apply unchanged, except for the items in the table below. The 7B PIE freeze is `scale_7b/frozen_7b.json`, approved and committed in `ca1bc97`.

## What changes from the 3B JAAD run

The prereg's "strict transfer" means "PIE-frozen for this model". So every PIE-frozen item is taken from the 7B PIE freeze, not the 3B one.

| Item | 3B JAAD | 7B JAAD (this addendum) |
|---|---|---|
| Model | Qwen2.5-VL-3B, rev `6628554…` | Qwen2.5-VL-7B-Instruct, rev `cc594898137f460bfe9f0759e9844b3ce807cfb5`, `device_map="auto"` over 2×T4 (S7-01..05) |
| Frozen views | walking person, looking person, crosswalk full, **signal scene**, intersection full | walking person, looking person, crosswalk full, **signal full**, intersection full (`frozen_7b.json`) |
| Calibration (t_c, α_c, β_c) | `seeing_or_reasoning/frozen_calib.json` (3B PIE val) | `scale_7b/val_rushabh/study7b/frozen_calib.json`, fitted on **7B PIE val** by the unchanged `calib.py fit` on `merged/scores_V7_D3.parquet` (sha256 `6e3a93e3…`) |
| Train perception (for R3-learned, DJ-05) | 3B frozen views | 7B frozen views; the only change is 446 signal jobs on the full frame instead of the scene crop |
| Scorer | `sor_score.py` worker | `scale_7b/val_rushabh/run7b_kernel.py` (the 7B PIE scorer, the same `sor_score.py` functions verbatim) |
| Code | `jaad/src/jobs.py`, `analysis_jaad.py`, `report_jaad.py` | The same files, **unchanged**, imported by thin wrappers in `scale_7b/jaad7b/` that only rebind the frozen views, the calibration location and the output folder |

**Everything else is identical to the 3B JAAD run:**
- data and windows;
- prompts, including the DJ-01 speed sentence and the 2-level control sentence;
- estimands, the outcome rows and the statistics;
- the JAAD-tuned secondary (views and parameters refit on JAAD val);
- the phase-matched R0.

The test and val job files are byte-for-byte the 3B files. The 7B builder reproduces them exactly (checked key by key).

## 7B calibration on PIE val (fixed here, never refit)

| Cue (view) | t | α | β | yes-rate (a) s > 0 | (b) | (c) | prevalence |
|---|---|---|---|---|---|---|---|
| walking (person) | 0.336 | 1.110 | −0.793 | 0.39 | 0.32 | 0.25 | 0.32 |
| looking (person) | −0.834 | 1.558 | 0.483 | 0.02 | 0.18 | 0.04 | 0.18 |
| crosswalk (full) | −3.224 | 1.078 | 3.801 | **0.00** | 0.64 | 0.69 | 0.64 |
| signal (full) | −1.939 | 1.358 | 2.935 | **0.01** | 0.63 | 0.68 | 0.63 |
| intersection (full) | −0.566 | 1.139 | 0.923 | 0.59 | 0.68 | 0.74 | 0.68 |

**Recorded before any JAAD 7B score exists.** Under rule (a), 7B almost never says yes to crosswalk or signal on PIE val. So the (a) perceived control is close to "none" for every track. This is a fixed property of the frozen rule and is reported as is.

## Runs (account sumeetnadkarni, S7-27)

| Run | Jobs |
|---|---|
| J7a | JAAD test perception half a + 7B train perception, first half (3,170) |
| J7b | Test perception half b + train perception, second half (3,180) |
| J7c | JAAD val (1,296) + test R0/R2/cue-flip (5,768) + phase-matched R0 (296) |
| J7R4 | R4 test + val, PIE-7B-frozen and JAAD-tuned parameters. Built after J7a–c by `jobs7b.py r4` |

**Data gate (the only rule allowed to stop the run).** Before any GPU pass, the sumeetnadkarni JAAD data build must match the reference build (`jaad/data/kag_check/rd`):
- samples identical;
- every frame mean within 0.5 grey levels;
- 0 crop failures.

**Separate results.** JAAD 7B results are reported separately from PIE and from the 3B JAAD results, and never pooled with the JAAD reimplementation models.
