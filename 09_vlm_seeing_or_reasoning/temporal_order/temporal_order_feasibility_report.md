# Temporal-readout feasibility: does chronological order of frozen Qwen2.5-VL-3B person features help PIE crossing forecasting?

## Recommendation: NO-GO (do not build a temporal adapter on this evidence)

On the primary, phase-matched PIE windows, ordering the 8 frozen group features does **not** help. Ordered − pooled is −0.012 AUC (95% clip-bootstrap CI −0.044 to +0.016). Ordered − shuffled is −0.014 (CI −0.041 to +0.010). Both miss their thresholds (+0.03 and +0.01). Both CI upper bounds are below the threshold (0.016 < 0.03 and 0.0096 < 0.01), so an effect of the size that would justify an adapter is excluded, not merely unproven. Because contrast 1 and 2 failed, the box-motion comparison was not run (by the rule).

Two caveats on validity. They are reported in full below.
1. **Strict reading of the cache check = BLOCKED.** The prespecified anchor-reproducibility criterion (V2) failed for the cache as a whole (deep layers VIS@32 and @36 drift). I amended eligibility to per-source (TO-02) *after* seeing the per-source numbers and before any readout. The selected source, VIS@9, passes V2 (max relative L2 0.0030). If you do not accept the amendment, the correct status is BLOCKED on that dependency, with the results below as partial.
2. **The standard-test "gain" is a shortcut signal, not evidence for order.** On the standard (non-phase-matched) test, ordered beats pooled by +0.035 (CI +0.007 to +0.057) and shuffled by +0.035. That gain disappears under phase matching. The window-position shortcut (relpos AUC 0.176 on standard, 0.485 phase-matched) is the likely source, but this was not isolated by a separate experiment.

## 1. Inputs and checks (`results/validation.json`, commit `9148955`)

| Check | Result |
|---|---|
| V1a provenance (windows/samples sha256, model revision 66285546…) | PASS |
| V1b IDs and labels (694 = 694 = 694; 217 walkers; 19 clips) | PASS |
| V1c frames (200 unchanged windows identical; 494 changed differ) | PASS |
| V1d coverage of the 494 changed windows plus 10 anchors | PASS |
| V2 anchor reproducibility (rel L2 ≤ 1e-2, cos ≥ 0.9999) | **FAIL as a whole**; ENC, VIS@4–27 pass; VIS@32 (0.0195) and VIS@36 (0.0241) fail |
| V3 PM features not a copy of standard | PASS (median rel L2 0.534 vs anchor max 0.0033) |
| V4 (descriptive) relpos AUC | 0.176 standard, 0.485 phase-matched |

7 of 10 anchors are bit-identical in every source; the other 3 drift with depth, consistent with the device-dependent drift in PR-12b. The SCR hold (SC-06) is untouched: no prompt scores and no SCR readers are used, and no `scr/` file was modified. Deviations: TO-01…TO-04 in `deviations_temporal.md`.

Splits: train 843 tracks / 23 clips, val 239 / 11, test 694 / 19 (217 annotated walkers).

## 2. Readouts (frozen in `prereg_temporal_order.md`, committed before any check)

- Features: person view, walking-cue pass, a single source for all arms. Per source: StandardScaler (train) → PCA-64 whitened → 8×64 per example. No scene features in any arm.
- Source selected on train/val only (mean over the three arms of the best-config val AUC): **VIS@9** (0.7609), over ENC (0.7603), VIS@4 (0.7592), VIS@18 (0.7583), VIS@14, VIS@23, VIS@27. The margin is tiny, and I report that. Selection was committed (`13eddea`) before test scoring.
- Head: Linear(512,64)–ReLU–Dropout–Linear(64,1), 32,897 parameters. Pooled = mean of the 8 groups repeated 8×; ordered = chronological; shuffled = fresh per-example permutation each presentation, evaluated as the mean probability over 32 fixed permutations (`default_rng(20261214)`).
- AdamW lr 1e-3, batch 64, ≤100 epochs, patience 15 on val AUC. Grid wd {1e-3,1e-2,1e-1} × dropout {0.2,0.5}; selected configs: pooled #2, ordered #5, shuffled #5. Seeds 0–4 in all arms.

## 3. Results (AUC, all seeds; `results/seed_aucs.csv`)

| Arm | Seed | Val | Standard test | Phase-matched |
|---|---|---|---|---|
| pooled | 0–4 | .759 .763 .759 .768 .756 | .705 .718 .739 .715 .712 | .597 .625 .643 .637 .608 |
| ordered | 0–4 | .760 .761 .761 .752 .765 | .749 .750 .758 .757 .746 | .604 .599 .614 .610 .622 |
| shuffled | 0–4 | .764 .762 .756 .767 .759 | .710 .710 .724 .727 .715 | .619 .613 .632 .650 .606 |

Means: pooled 0.718 / 0.622, ordered 0.752 / 0.610, shuffled 0.717 / 0.624 (standard / phase-matched).

Paired contrasts (mean of per-seed differences; 2000 clip-bootstrap replicates, same clips across arms and seeds; `results/analysis.json`):

| Set | Contrast | Mean | 95% CI | Passes? |
|---|---|---|---|---|
| **PM (primary)** | ordered − pooled | −0.012 | [−0.044, +0.016] | no |
| **PM (primary)** | ordered − shuffled | −0.014 | [−0.041, +0.010] | no |
| PM | shuffled − pooled | +0.002 | [−0.010, +0.012] | n/a |
| standard | ordered − pooled | +0.035 | [+0.007, +0.057] | (secondary) |
| standard | ordered − shuffled | +0.035 | [+0.012, +0.055] | (secondary) |

Per-seed PM differences for ordered − pooled are mixed in sign (+.007, −.026, −.029, −.027, +.015), so seed variation is as large as the effect.

Annotated walkers (descriptive; 217 tracks, 19 clips, 115 crossing / 102 not): PM ordered − pooled −0.018 [−0.053, +0.019]; ordered − shuffled −0.018 [−0.049, +0.011]. Standard: +0.026 [−0.020, +0.067] and +0.018 [−0.023, +0.055]. No ordering gain among walkers; CIs are wide.

Absolute PM AUCs (0.61–0.62) are low for every arm, consistent with prior phase-matched results for ENC readers (~0.71–0.73 for the CueGraph feature models). This head, on PCA-64 inputs, is weaker, so absolute levels should not be compared with those.

## 4. What the ordering effect measures

Sensitivity scoring of the trained ordered model (not primary):

| Input order | Standard | PM |
|---|---|---|
| chronological | 0.752 | 0.610 |
| reversed | 0.644 | 0.569 |
| random permutation (mean of 32 single draws) | 0.688 | 0.587 |
| random permutation (probabilities averaged) | 0.703 | 0.596 |

The ordered model degrades when the order is broken, so it does use slot position. That says it learned to rely on position, not that the order carried information the pooled readout lacked.

**Do the cached vectors carry position?** (`results/position_info.json`, train→val only; chance for group index = 12.5%)

| Source | Group-index accuracy | Kendall τ of recovered order |
|---|---|---|
| ENC | 19% (24% after removing the track mean) | 0.38 |
| VIS@4–VIS@27 | 63–70% (70–81% after mean removal) | 0.96–0.98 |

So the LM-hidden-state features (VIS) carry strong position and earlier-context information (causal LM context plus temporal rotary positions), and a **shuffled readout can largely recover the order** from them. The shuffled control is therefore a *weak* control for VIS sources: ordered − shuffled underestimates the value of true order, because the shuffled arm can re-sort. ENC (vision tower only, no cross-group mixing by construction) carries little position. The selected source is VIS@9, so contrast 2 is biased toward zero; this does not rescue contrast 1, where the pooled arm cannot use order at all and ordered − pooled is also negative on PM. The result is scoped to *ordering frozen features at the readout*.

## 5. Raw-video reorder-and-re-extract control: not run

It needs GPU extraction with the 3B model on Kaggle, and no Kaggle account was authorised for this experiment (I did not reuse another account). Design if wanted: reorder intact 2-frame groups of the raw 16-frame window, keep frame order inside each pair, re-extract, and record whether the extractor assigns temporal positions anew. Without it, the claim stays at the readout level.

## 6. Limits

- Single frozen model (Qwen2.5-VL-3B), single head family, one source; ENC and VIS@9 differ by 0.0006 val AUC.
- The inspected PIE test is feasibility evidence only; the hyperparameters and source were fixed on val.
- Bootstrap resamples 19 clips; wide CIs. Numbers here are not comparable with prompt-score results or the JAAD reimplementation models.

## Files
`prereg_temporal_order.md`, `deviations_temporal.md`, `src/` (code), `results/` (validation, selection, seed AUCs, per-track scores `scores.npz`, `analysis.json`, `position_info.json`), `logs/`.

Reproduce (from `pilot/`): `python temporal_order/src/validate_cache.py; build_features.py; select_source.py; run_final.py; analysis.py; position_info.py`. The cache `.npz` files are not committed.
