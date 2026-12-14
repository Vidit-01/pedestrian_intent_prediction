# Pilot: Crossing Before Passing (minimum experiment to confirm the phenomenon)

**Status as of 20 Nov 2026: pilot NOT yet run. Nothing below G0 is confirmed.**

| Step / gate | State | Evidence so far |
|---|---|---|
| P0a annotation audit | **Done** | PIE: 98.4% of non-crossers' tracks end at the image border (841 tracks), 94.5% with ego > 5 km/h; ego speed at track end median 22.9 km/h vs 2.0 for crossers (1.4 km/h at crossing onset). JAAD: 40.6% of extras end at clip end, 14.1% occluded. Scripts and CSVs in `audit/` |
| P0b visual verification (G0) | **Not run** | The end-reason labels above are heuristic (border exit + GPS speed). They have not been checked against video |
| P1 person-period build | Not run | |
| P2 models | Not run | |
| G1 exposure explains binary scores | Not run | |
| G2 formulation viable | Not run | |
| G3 ego speed sits in lambda_pass | Not run | |
| G4 censoring matters in JAAD | Not run | |

**What the audit supports:** on the PIE annotations, a negative label coincides with the track ending at the image border while the ego vehicle is moving. That is a descriptive, heuristic fact about the data.
**What it does not support:** that those tracks are "car passed" events (G0), that binary models exploit this (G1), or that a competing-risks model does better (G2). Novelty search so far (OpenAlex, Lacuna, Consensus, two manual Elicit queries) found no ego-camera PID paper formulated as survival or competing risks; Semantic Scholar, Google Scholar, Scite and recent arXiv were not searched.

Earlier pilot in this research line: LIA-JEPA (`pid_world_model/`) was run and **failed** (G3 hard fail, G2 gain +0.022 < 0.03). RF-JEPA (`rf_jepa/pilot.md`) has not been run.

---

## Scope and goal

**Goal.** Within about 5 working days and ≤ 2 GPU-hours, decide whether:
- (i) event typing is reliable;
- (ii) exposure explains a large part of binary performance;
- (iii) the competing-risks formulation is at least as good as binary and better where it should be;
- (iv) censoring matters in JAAD.

**Scope:**
- PIE plus JAAD.
- Annotation-derived features only (F0, F1, F2), **no video decoding** except for the visual check.
- Encoders E-LR and E-GRU.
- Heads B-std, B-lm, S-cens, CR.

### 1. Steps

| Step | Work | Output |
|---|---|---|
| **P0a: annotation audit** | **Done** (`idea.md` §3): outcome-type tables for PIE and JAAD | `audit/*.csv` |
| **P0b: visual verification** | Sample 120 tracks (PIE 60, JAAD 60), stratified by heuristic end reason. Download only the needed clips (PIE: about 10 videos; JAAD: short clips). Two passes by the author: label the true end reason as {ego passed, pedestrian left the road area, clip end, occluded, other} | `p0b_labels.csv`; confusion matrix vs. heuristic; Cohen's κ (rate 30 tracks twice, a day apart, for intra-rater κ) |
| **P1: person-period build** | Apply §2 rules; build landmark datasets (PIE, JAAD); reproduce WACV windows and the phase-matched windows | `pp_pie.parquet`, `pp_jaad.parquet`, `windows_std.parquet`, `windows_phase.parquet`; counts per outcome type |
| **P2: models** | Train B-std, B-lm, S-cens, CR × {E-LR, E-GRU} × {F0, F1, F2} on PIE (3 seeds); CR, Naive-cens and B-lm on JAAD (F1 only) | Checkpoints; validation logs |
| **P3: analysis** | Gates G1–G4 (§9.2) | `pilot_results.md` |

### 2. Gates (thresholds fixed in `pilot_config.json` before P2)

| Gate | Test | Pass condition |
|---|---|---|
| **G0 Event typing is reliable** | P0b: heuristic vs. manual end-reason labels | Agreement ≥ 90% on the pass-vs-censored distinction **and** κ ≥ 0.8. If it fails, repair the rules (e.g. variant 2c) and re-check once |
| **G1 Exposure explains much of binary performance** (H1) | (a) F0-only B-std AUC on PIE P-std; (b) B-std (F2, GRU) AUC drop P-std → P-phase and P-std → P-lm | (a) **≥ 0.80**, **or** (b) a drop **≥ 0.05** on P-lm with the CI excluding 0 |
| **G2 Formulation is viable** (H2) | CR vs. B-std on P-std; CR vs. B-lm on P-lm (cause-1 cumulative/dynamic AUC at 2 s, IPCW) | CR ≥ B-std − 0.02 on P-std, **and** CR > B-lm on P-lm by ≥ 0.02 (CI excluding 0) **or** integrated Brier score lower with the CI excluding 0 |
| **G3 Ego speed sits in λ_pass** (H3) | CR F2 vs. CR F1: Δ concordance per cause | Cause-2 loss ≥ 2× cause-1 loss, with both CIs reported |
| **G4 Censoring matters in JAAD** (H4) | Aalen–Johansen crossing CIF at 3 s vs. the naive proportion treating censored tracks as non-crossers | Difference ≥ 3 percentage points (bootstrap CI excluding 0) |

### 3. Decision rules

| Outcome | Decision |
|---|---|
| **G0 fails twice** | Stop the competing-risks framing. Fall back to a censoring-only study on JAAD (if G4 passes), or to idea #5 (model–human error consistency), as the external review recommended |
| G0 passes, **G1 and G2 pass** | **Full go.** The headline is "crossing before passing": exposure explains the shortcut, and the competing-risks formulation fixes evaluation and estimation |
| G0 and G1 pass, **G2 fails** | Measurement paper: audit + exposure decomposition + landmark protocol. The formulation is reported as a tool, not as a better model |
| G0 and G2 pass, **G1 fails** | Methods paper: the competing-risks / landmark formulation as a better estimand, without the "shortcut = exposure" claim |
| G3 fails | Drop H3 from the headline; report it as observed |
| G4 fails | JAAD becomes a secondary dataset; the censoring claim narrows to "typed outcomes", with PIE leading |
| **G1, G2 and G4 all fail** | Stop. Write up the audit (§3) as a short note on benchmark label semantics |

### 4. Budget and schedule

| Day | Work | Compute |
|---|---|---|
| 0 | P0a (done); freeze `pilot_config.json` | — |
| 1 | P0b: clip download for 120 tracks + labelling | Local CPU; ~2–3 h of labelling |
| 2 | P1: person-period and window builds | CPU, minutes |
| 3 | P2: LR and GRU models (PIE: 4 heads × 2 encoders × 3 feature sets × 3 seeds; JAAD: 3 × 3) | CPU or ≤ 1 GPU-h (GRUs are tiny) |
| 4 | P3: metrics, bootstrap, gates | CPU |
| 5 | `pilot_results.md`; decision | — |

### 5. Pilot outputs
```
pilot/
  pilot_config.json          (event rules, bins, landmarks, thresholds; hash recorded)
  audit/                     (P0a scripts and CSVs, already produced)
  p0b_labels.csv, p0b_agreement.md
  pp_pie.parquet, pp_jaad.parquet, windows_std.parquet, windows_phase.parquet
  models/                    (B-std, B-lm, S-cens, CR checkpoints)
  results/g1_exposure.csv, g2_formulation.csv, g3_ego_by_cause.csv, g4_jaad_censoring.csv
  cif_plots/                 (Aalen–Johansen curves by dataset and stratum)
  pilot_results.md, deviations.md
```

### 6. Known pilot limitations
- Annotation features only. Conclusions about visual models wait for F3/F4 in the full study.
- One annotator for P0b; intra-rater κ only.
- PIE GPS speed is used for typing as well as for features, so the F2 results can partly reflect the outcome definition. Variant 2b (no speed in the definition) is mandatory in the pilot's sensitivity table.
- The phase-matched control is reimplemented from the public repository. Check it reproduces that repo's numbers within 0.01 AUC before use.