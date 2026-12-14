# Pilot report: do VLMs use pedestrian visual cues? (PIE val, zero-shot)

Generated 2026-12-06 from `pilot_results.json`. Spec: `pilot.md`; every departure is in `deviations.md` (reproduced below). PIE test was not touched.

## Decision

**PENDING: G1 failed; 2 remediation(s) still allowed ((a) InternVL3-2B, (b) 896 px, chosen on the smoke subset)**

Thresholds are directional point-estimate rules (pilot.md §6); CIs are reported, not tested. With 53 positives in 11 clips the clip-cluster CIs are wide.

## Data

- PIE val = set05 + set06, 11 clips. Annotation parser matches PIE's official database exactly (0 mismatches in every field); PIE repo commit `7ffa27bcc9`.
- S1 (benchmark windows, TTE 30–60 frames, one random window per track, seed 0): n = 239, 53 positive (22.2%), 63 'irrelevant' pedestrians kept as label 0 (D2).
- S2 (phase-matched): n = 243, 55 positive. S3 (ego-speed range < 2.0 km/h): n = 137 (57%), 29 positive.
- Cross-check vs PIE's benchmark generator: val 239/243 tracks in common with 0 event, label, window or TTE mismatches; the 4 generator-only tracks are shorter than the 46 frames needed. Train: 843/875, 0 mismatches.
- B-LR (10 hand features, logistic regression, C chosen by CV on train S1, n = 843): train CV AUC 0.911.

## G0: pipeline

| Check | Result | Status |
|---|---|---|
| Data validity | 0 event/label/window/TTE mismatches vs PIE generator (val 239/243 common; 4 generator-only tracks are < 46 frames); 30 QA sheets checked | PASS |
| Visual QA | 20 tracks × C1/C3/C5/C6 contact sheets + zoom mosaics; programmatic: C5 fail frames = 0, C6 fail frames = 0 over 239 tracks × 16 frames | PASS |
| Tokens | "Yes" = 9454, "No" = 2753, single tokens | PASS |
| Determinism | max |Δs| over 10 rescored C1 passes = 0.0000 (smoke), 0.0313 (full); s is quantised in fp16 steps of 1/64 ≈ 0.0156 at these logit magnitudes | FAIL: 2 fp16 step(s) on T4 (limit 1e-2) |
| Throughput | 5.60 s/pass at 672 px (smoke), 5.62 (full) | FAIL → kept 672 px (D10) |
| Score spread | SD(s) in C1 = 0.187 (smoke), 0.163 (full val) | FAIL → proceeded (D11) |
| NaN | smoke: 2 NaN passes; full: 0 after 42 fp32-vision retries | fixed (D12) |

## Results on PIE val

### Main run: Qwen2.5-VL-3B, 672 px

Samples: S1 n = 239 (53 positive, 11 clips); S2 n = 243 (55 positive); S3 n = 137 (29 positive). Missing scores per condition: {'C1': 0, 'C2': 0, 'C3': 0, 'C4': 0, 'C5': 0, 'C6': 0, 'C7': 0, 'C8': 0}.

**AUCs** (95% CI: clip-cluster bootstrap / track bootstrap)

| Condition | AUC | CI cluster | CI track | SD(s) | yes-rate | mean \|order effect\| | PR-AUC | Brier |
|---|---|---|---|---|---|---|---|---|
| C1 Full+S (S1) | 0.599 | [0.413, 0.718] | [0.497, 0.694] | 0.163 | 0.01 | 0.094 | 0.367 | 0.210 |
| C2 Full (S1) | 0.526 | [0.354, 0.627] | [0.429, 0.623] | 0.188 | 0.01 | 0.257 | 0.261 | 0.209 |
| C3 Gray+S | 0.585 | [0.493, 0.688] | [0.497, 0.671] | 0.191 | 0.00 | 0.513 | 0.298 | 0.202 |
| C4 Gray | 0.500 | [0.500, 0.500] | [0.500, 0.500] | 0.000 | 0.00 | 0.453 | 0.222 | 0.179 |
| C5 PedMask+S | 0.621 | [0.410, 0.729] | [0.519, 0.714] | 0.175 | 0.01 | 0.093 | 0.367 | 0.206 |
| C6 AreaMask+S | 0.602 | [0.418, 0.725] | [0.499, 0.696] | 0.162 | 0.01 | 0.095 | 0.371 | 0.210 |
| C7 Full+S (S2) | 0.786 | [0.664, 0.866] | [0.703, 0.862] | 0.206 | 0.02 | 0.105 | 0.642 | 0.191 |
| C8 Full (S2) | 0.729 | [0.566, 0.825] | [0.640, 0.812] | 0.211 | 0.02 | 0.262 | 0.564 | 0.191 |
| B-LR (10 features) | 0.908 | [0.884, 0.935] | [0.863, 0.949] | — | — | — | 0.719 | — |

AUC on S3 subset: C1 0.651, C2 0.575. DeLong 95% CI for AUC(C1): [0.502, 0.697].

**Contrasts**

| Contrast | Definition | Point | CI cluster | CI track | DeLong p | Leave-one-clip-out range |
|---|---|---|---|---|---|---|
| A | AUC(C3) − AUC(C1) | -0.015 | [-0.150, 0.208] | [-0.134, 0.106] | 0.814 | [-0.077, 0.061] |
| B | AUC(C6) − AUC(C5) | -0.019 | [-0.083, 0.087] | [-0.072, 0.041] | 0.509 | [-0.050, 0.011] |
| V | AUC(C2) − AUC(C4) | +0.026 | [-0.146, 0.127] | [-0.071, 0.123] | 0.592 | [-0.035, 0.074] |
| G_S1 | AUC(C1) − AUC(C2) | +0.073 | [0.024, 0.133] | [0.024, 0.124] | 0.00253 | [0.056, 0.089] |
| G_S2 | AUC(C7) − AUC(C8) | +0.057 | [0.017, 0.115] | [0.027, 0.091] | 0.000552 | [0.044, 0.077] |
| G_S3 | AUC(C1) − AUC(C2) on S3 | +0.076 | [0.020, 0.136] | [0.010, 0.147] | 0.0256 | [0.056, 0.083] |
| D | AUC(B-LR) − AUC(C1) | +0.309 | [0.194, 0.500] | [0.214, 0.409] | 6.21e-10 | [0.263, 0.350] |

Sensitivity, relevant pedestrians only (n = 176, 53 positive): C1 0.610, C2 0.558, C3 0.572, C4 0.500, C5 0.614, C6 0.612, BLR 0.928.

**Gates**

| Gate / signal | Rule | Value | Result |
|---|---|---|---|
| G1 | AUC(C1) ≥ 0.60 and cluster-CI lower bound > 0.50 | 0.599, lower 0.413 | FAIL |
| A speed sufficiency | A ≥ −0.03 | -0.015 | yes |
| B+ pedestrian use | B ≥ 0.03 | -0.019 | no |
| B− vision ≠ pedestrian | V ≥ 0.05 and B ≤ 0.01 | V +0.026, B -0.019 | no |
| C speed artefact | G_S1 ≥ 0.03 and (G_S2 ≤ G_S1/2 or G_S3 ≤ G_S1/2) | G_S1 +0.073, G_S2 +0.057, G_S3 +0.076 | no |
| D trivial baseline (supporting only) | AUC(B-LR) ≥ AUC(C1) | 0.908 vs 0.599 | yes |

Borderline (within 0.01 of a threshold): G1_auc. pilot.md §8: add 300 PIE train tracks and re-decide once.
Story signals among A, B±, C: 1.

## Smoke-subset comparisons (40 tracks, 12 positive; used only to choose a remediation)

| Run | AUC C1 | AUC C3 | AUC C7 | SD(s) C1 | yes-rate C1 |
|---|---|---|---|---|---|
| InternVL3-2B, 672 px (smoke subset) | 0.293 | 0.403 | 0.449 | 0.683 | 0.12 |
| Qwen2.5-VL-3B, 896 px (smoke subset) | 0.586 | 0.702 | 0.795 | 0.174 | 0.00 |

## Limitations

- Small sample: 53 positives (plan expected ~70, D8) in 11 clips; per-AUC SE ≈ 0.035–0.04 and the clip-cluster bootstrap has only 11 clusters.
- Pedestrians are small: target boxes are about 12 px wide on the 672 px canvas (and about 8 px for InternVL's 448×448 frames), so the visual cue the study asks about may be below what a 3B VLM resolves.
- AreaMask (C6) control: about 40% of patches fall in the top 40% of the frame (sky, buildings) while targets sit near y/H ≈ 0.72, so C6 removes less informative content than C5; this biases B = AUC(C6) − AUC(C5) upward.
- Some targets are partly occluded by vehicles in parts of the window; the box is drawn on the annotated (possibly occluded) extent.
- G0 score spread failed on the smoke subset (D11); on full val SD(s) in C1 = 0.163 and the yes-rate is 0.8%. AUC uses only the ranking of s; Brier and reliability mostly reflect the model's bias towards "No".
- fp16 on T4 (no bf16): one smoke track overflowed; passes with NaN were rescored with the vision tower in fp32 (D12).

## Deviations from the plan

| # | Plan said | Done instead | Why |
|---|---|---|---|
| D1 | Download set05/06 clips from the York server (aria2), in a CPU notebook | Clips read from the Kaggle dataset `trnhuminhtr/pedestrian-intention-estimation-pie` (same PIE_clips files), attached to a Kaggle CPU kernel | No multi-GB download; same videos, same 0-based sequential decode |
| D2 | fast_setup v2 skips irrelevant pedestrians (`crossing == -1`), comment "benchmark excludes" | Kept, label 0, flagged `irrelevant=1` | PIE's `_get_crossing` (called by Kotseruba's benchmark) keeps them with `activities = crossing > 0`. Benchmark split counts 880/243/719 = all 1842 PIE pedestrians. A relevant-only sensitivity row is reported |
| D3 | fast_setup v2 candidate windows: every TTE in 30..60 (stride 1), contiguity required | TTE in {30,36,...,60}: `range(L-16-60, L-16-30+1, 6)` on the track truncated at `crossing_point` | Exactly `action_predict.get_data_sequence` with PIE `overlap: 0.6` (configs_default.yaml). Windows with negative start index (which the benchmark slices with wrap-around) are dropped and counted |
| D4 | Non-crosser event = "last frame − 3" (README), with fallback | Event = `crossing_point` for every pedestrian (what the generator uses); the offset to the last frame is logged | In val, `crossing_point` = last − 2 for 185/188 non-crossers (last − 1: 2, last − 3: 1). No fallback was needed |
| D5 | "47 OBD samples" for S3 | 46 (30 pre-frames + 16 window frames) | 30 + 16 = 46; the "47" in the docs is an arithmetic slip |
| D6 | S2 details unspecified: window range, empty bin | Candidates end at or before `crossing_point` and contain no frame with `cross == 1`; positives take the latest. Non-crossers: bin drawn from positives' r-histogram; if the track has no window in that bin, redraw among its non-empty bins weighted by the histogram | Literal rule drops tracks arbitrarily; logged count `s2_neg_bin_redrawn` |
| D7 | Frames stored at 672 only | Stored at 672 and 896 width (each INTER_AREA from 1920) | Lets remediation (b) run without re-extraction |
| D8 | Expected ~70 positives in val S1 | 53 positives / 239 (22.2%) | Real count; CIs are correspondingly wider |
| D9 | Mask details | Expanded box = 1.1× width and height about the centre; ring = 10 px at 672 (scaled with canvas); AreaMask keep-out = expanded target + 3 px margin and every other annotated pedestrian box, in all 16 frames | Unspecified in the plan |
| D10 | Throughput > 3 s/pass on a T4 at 672 px → drop to 448 px once | Kept 672 px (smoke: 5.6 s/pass mean, 5.7 s p95; ~2780 tokens/pass) | User decision, 5 Dec 2026. The 3 s rule protects the 1 GPU-day budget; the full val run is ~7.5 GPU-h on Kaggle T4 x2 (~3.7 h wall), within budget. 448 px would shrink pedestrian boxes from ~12 px to ~8 px wide |
| D11 | G0 score spread: SD(s) in C1 > 0.3, fix before going on | Proceeded to the full run with SD = 0.19 (smoke, 40 tracks), C1 yes-rate 0 %, recorded as a G0 caveat | User decision, 5 Dec 2026. pilot.md gives no fix; AUC is rank-based, and G1 on the full val set decides whether the model/resolution remediations are triggered |
| D12 | fp16 throughout | fp16; a pass whose logits contain NaN is rescored once with the vision tower in fp32 (`retry_fp32_vision`) | Smoke run: 2/800 passes NaN (fp16 overflow; track 6_9_1946, C6 patch 1, both orders) |
| D13 | Remediation (a) InternVL3-2B, input protocol unspecified | InternVL3-2B at pinned revision 8991550; frames rendered on the same 672×378 canvas, then each frame resized to 448×448 (bicubic, ImageNet normalisation), one tile per frame, prompt `Frame{i}: <image>` ×16 + the same text, system message replaced by ours; fp16; LM attention switched to SDPA (eager gives NaN from LM layer 0 in fp16: Q·K overflow), ViT eager (no flash-attn on T4); Yes/No logits taken from the language model on the merged embeddings, as `generate()` does | Follows InternVL3's own video example (max_num=1). The 16:9 → 1:1 squash shrinks boxes horizontally to ~8 px. Remediation runs only if Qwen fails G1 |

## "Seeing or Reasoning?" study (seeing_or_reasoning/AGENT_PROMPT.md)

| # | Plan said | Done instead | Why |
|---|---|---|---|
| D14 | (reserved by the prompt) Final norm + lm_head in fp32 on the fp16 backbone | — to be applied at Stage C | — |
| D15 | crosswalk cue = PIE `designated` | **Proposed, pending the user's decision:** crosswalk = `signalized ∈ {C, CS}` ("crosswalk lines or pedestrian crossing sign" at the crossing point, per track). The literal alternative under the prompt's gate is to drop the cue | `designated` is absent from every attribute XML in this PIE release (0/843 train, 0/239 val); it exists only in `pie_data.py`'s mapping. 92% agreement on val with "a crosswalk box is visible in the window" |
| D16 | signal cue = `signalized`; question "controlled by a traffic light?" | signal = `signalized ∈ {S, CS}`; question "controlled by a traffic light **or a stop sign**?" | PIE's `S` code means "signal or stop sign"; the question must match the annotation (spot-check track 5_1_1744 is a stop-sign junction) |
| D17 | — | In the cue CSVs, `signalized = n/a` is written as `none` | pandas reads the string `n/a` as missing |
| D18 | Five cues used alike for perception and prediction; `designated` for crosswalk | User decision, 5 Dec 2026. (1) crosswalk = `signalized` ∈ {C, CS}, D16 kept. (2) **Perception (RQ1):** crosswalk and signal stay separate targets, each with its own question and ground truth. (3) **Prediction** (R1, R1-GBT, R1-text, R2, R3, R4, cue-flip): one 3-level cue, **crossing control**: 0 = none (`n/a`), 1 = marked crossing only (`C`), 2 = signal- or stop-controlled (`S`, `CS`). Its R2/R4 text states both facts, consistent with the level. Cue-flip moves the level, editing both sentences together. For R3/R4 the level comes from the perceived probabilities by a fixed rule, logged in cue_definitions.md. (4) Intersection stays separate; R1 is an L2-regularised LR with C chosen by clip-grouped CV on train; cue directions are read from cue-flip and GBT, not from LR coefficients. (5) Looking is unchanged. (6) 6_3_1810 kept, listed in `flagged_tracks.csv`, with an exclude-flagged sensitivity line in the B and D reports | φ(crosswalk, signal) ≈ 0.92: two collinear predictors would make R1 coefficients and cue-flip signs meaningless, while perceptually they are different things. Level counts: train 288 / 30 / 525, val 83 / 5 / 151 |
| D19 | D2 small perception pilot (80 tracks), then D3 full val perception | One GPU run of the full D3 grid; the D2 checks (SD(s) > 0.3, no NaN) are computed on the 80-track stratified subset (`jobs/d2_subset.json`, label × walking × looking, seed 0) of those same passes | Identical passes and prompts; D2 has no stop rule (an SD < 0.3 is logged, and the study continues). Running D2 separately would add a Kaggle T4 queue cycle (hours on 5 Dec) and change nothing |
| D20 | Crops "at native resolution" (size and centring per frame unspecified) | Per track and view, one fixed crop size from the largest box in the window (person 2×, scene 6× box w and h, scene capped at 1920×1080), centred on each frame's box and shifted, not padded, to stay inside the frame; the red target box is drawn as in the full view; long side 336 / 672 (INTER_AREA when shrinking, bicubic when enlarging) | A video needs one frame size per track; drawing the box keeps the question wording ("the person in the red box") identical across views. Result (crops kernel, 5 Dec): 239/239 tracks valid, target inside the crop in all 16 frames for both views; median size person 111×336, scene 228×672 (scene is portrait because it scales with the box); upscaled tracks: person 195/239, scene 129/239 |
| D21 | R2 template "the pilot's crossing question" | Template = an intro line + 5 cue sentences in fixed order (walking, looking, intersection, crosswalk, control) + the pilot's speed sentence (when on) + the pilot's question and options line; system prompt as in the pilot. Cue-flip uses all five cue variants (3 binary flips + control moved to each other level), speed on and off, both orders: 5,736 text passes | The prompt fixes only the ingredients; wording is in `src/prompts.py` |
| D22 | R1-text: "a frozen sentence embedding of the exact R2 cue text (e.g. all-MiniLM-L6-v2)" | `sentence-transformers/all-MiniLM-L6-v2`, revision c9745ed, normalised embeddings; LR with C by clip-grouped 5-fold CV on train; text = intro + cue sentences (+ speed sentence for the speed-on variant), without the question line | The question and options line are identical for every track and carry no information |

## Files

- `outputs/data/pie_val/samples_val_S1.csv`, `samples_val_S2.csv`, `setup_report.json`, `contact_sheets/`, `qa/`
- `outputs/<run>/scores_*.parquet`, `g0_summary_*.json`, `determinism.json`, `prompt_example.json`, `config.yaml`, `run_log.txt`
- `outputs/<run>/analysis/pilot_results.json`, `track_scores_S1.csv`, `track_scores_S2.csv`, `reliability_C1_C3.png`
- `outputs/qa_review/render_checks.json`, `render_zoom_*.jpg`

---

## Stage F freeze ("Seeing or Reasoning?", Qwen2.5-VL-3B)

- Freeze commit: `48b16c8effbf7b248384d0a083fc5ee5f5c97190` (branch `sor-study`, 6 Dec 2026).
- Contents: `seeing_or_reasoning/prereg.md`, `frozen.json`, `src/analysis.py`, `analysis_val.md`.
- PIE test (set03) is opened only after this commit.
