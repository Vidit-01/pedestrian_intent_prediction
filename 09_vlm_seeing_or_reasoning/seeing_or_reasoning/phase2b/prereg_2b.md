# Phase 2b pre-registration: local diagnostics (geometry audit, Shapley, control-2) and the InternVL3-2B replication

Written 7 Dec 2026, before any Phase 2b computation on test and before any Phase 2b GPU pass. The commit hash is recorded
in `../../deviations.md` (D-2b-01).

## 1. Scope and rules

- Phase 2b runs in parallel with Phase 2a (`prereg_calib.md`). Every output is written under `phase2b/`. No Phase 2a file,
  no frozen file (`frozen.json`, `stageB_models.pkl`, `prompts.py`, `analysis.py`) and nothing of the frozen test analysis
  (commit `c80ba7b`, outcome row C) is changed.
- Frozen views, U30 and the intersection view are not changed. Frozen Qwen test estimands are not re-run with new
  settings; Step 3 adds *separate* 2-level estimands next to them.
- **Result tags.** Steps 1–3: **"diagnostic on frozen test scores"**. They reuse existing scores (plus, in Step 3, new
  2-level text passes) and are not new confirmatory tests. Step 4: **"second-model replication"**.
- Anything not listed here is labelled **"exploratory"**.
- Only data-validity checks may stop a run. Deviations are numbered D-2b-xx and renumbered when merged with Phase 2a.
- Statistics: AUC; 95% clip-cluster bootstrap, 2,000 resamples, seed 0 (`sor_stats.py`); paired differences use the
  same resampled clips for both arms. Every table reports n, crossers and clips.

## 2. Step 1: geometry audit (`src/audit_geometry.py` → `audit_geometry.md`)

**Claim it bounds:** only "the VLM adds nothing over geometry". It does not touch P1.

- **G** = the pilot's B-LR (10 features, `stageB.fit_G`).
  - Train: 5-fold cross-fitting with Phase 2a's `folds_train.csv` (grouped by clip).
  - Val and test: fitted on all of train S1, applied once. For the full feature set this equals the frozen G (checked).
- **Data-validity gate:** S1 is rebuilt from the PIE annotations (repo commit `7ffa27b`, the commit every data kernel
  used) with the pilot's `build_s1`. It must match the existing samples (ped, f0, f1, label, TTE) with 0 mismatches, and
  the recomputed features must equal `cues_<split>.csv`. Otherwise the script stops.
- **Feature groups:** position (cx, cy), scale (w, h), motion (dcx, dh), speed (v0, v1, dv, v_mean). Each alone and
  leave-one-group-out, each refitted by the same procedure.
- **G AUC by time-to-event bin:** 30–40 / 40–50 / 50–60 frames.
- **G AUC by relative track position** r = (window end − track start) / (track end − track start + 1), quintiles within
  split.
- **Phase-matched sample:** crossers keep their S1 windows (30–60 frames before the event). Each non-crossing S1 track
  gets a new 16-frame window from the track truncated at its crossing point (as S1). A bin is drawn from the crossers'
  r histogram (10 equal bins, seed 0); if the track has no window in that bin, the bin is redrawn among its bins
  weighted by the same histogram (the pilot S2 rule); tracks with no bin mass are dropped and counted. Report G AUC on
  this sample and the paired drop AUC(S1) − AUC(phase-matched) on the same tracks.

## 3. Step 2: Shapley decomposition of S1 (`src/shapley.py` → `shapley.md`)

- **Value function:** v(S) = AUC of the **fixed** R1-cues model (`stageB_models.pkl`, fitted on train, never refit) when
  the cues in S take their perceived values and the rest their oracle values. Perceived inputs are exactly R3's:
  sigmoid perception probabilities for walking, looking and intersection, and the frozen-rule control level.
- **Players:** walking, looking, control (both indicator columns together), intersection. All 16 subsets.
- **Exact Shapley values** of the loss L(S) = v(∅) − v(S). They sum to v(∅) − v(all) = S1 (checked to 1e-12).
- **CI:** clip-cluster bootstrap (19 clips on test, 11 on val), 2,000 resamples, the same resampled clip sets for every
  subset. Reported with each player's share of S1.
- **Checks:** v(∅) and v(all) must equal the frozen analysis's R1-cues and R3 AUCs.
- Run on test (primary for this diagnostic) and val.

## 4. Step 3: control-2 sensitivity (`src/control2.py` → `control2.md`)

Control collapsed to **none (0) vs any (levels 1 and 2)**. Perceived control_any = frozen-rule perceived level > 0.

- **CPU part (val and test):**
  - R1-2L = the R1-cues procedure (`fit_lr_grouped`, train only) on [walking, looking, intersection, control_any].
  - R3-2L = R1-2L on the perceived inputs; **S1-2L = R1-2L − R3-2L**.
  - The data direction of control_any from the R1-GBT procedure (partial dependence on train).
- **GPU part (Qwen2.5-VL-3B, test, 2-level template only).** The template is the frozen R2/R4 template with the two
  control sentences replaced by one:
  - any = 0: "There is no marked crosswalk, pedestrian-crossing sign, traffic light or stop sign here."
  - any = 1: "There is a marked crosswalk, pedestrian-crossing sign, traffic light or stop sign here."

  Every other sentence, the speed sentence, the question, the options and the scorer settings stay frozen.
  - Jobs per test track (×2 speed × 2 orders):
    - oracle2 → R2-2L;
    - perceived2 (frozen perceived cues, method (a) as in TD5) → R4-2L;
    - flip2 of each cue on the oracle row.
  - In total 694 × 24 = **16,656 text passes** (`jobs/jobs_C2L_test.jsonl`, run `TC2L_qwen`).
- **Estimands:**
  - **P1-2L** = R2-2L − R4-2L (speed on; speed off reported too);
  - **S1-2L** (above);
  - **oracle-to-VLM gap-2L** = R1-2L − R2-2L (speed off);
  - **cue-flip** Δs per cue (present minus absent, same track), with clip CI and sign agreement with the train data
    direction.

  All are reported next to the frozen 3-level values, not instead of them.
- **Run checks:** the same as Stage T (NaN retry, determinism over 10 repeats, fp32 head, tie count).
- **Claims audit:** every claim in `RESULTS_OVERALL.md` that rests on separating marked-only from signal-controlled
  crossings (level 1 has n = 6 on test, n = 5 on val) is listed and marked **"not supported"**.
- **Where it runs.** Qwen2.5-VL-3B needs about 7.5 GB in fp16; the local RTX 3050 has 6 GB. So the 2-level passes run
  on Kaggle T4 (second account under D29), with the same scorer and settings as Stage T (D-2b-02).

## 5. Step 4: InternVL3-2B replication: deferred

On the user's instruction (7 Dec 2026, 16:47 IST: "For now dont run the InternVL, focus only on completeing the Qwen
results asap"), Step 4 is **not started**.

Its plan stays as in the Phase 2b brief: fit check on the local GPU; val C / D3 / D5 / R0; best views by the Qwen rule
(highest all-track val AUC per cue); its own calibration (a)/(b)/(c) on val; a freeze addendum
(`prereg_2b_internvl.md`, 2-level control primary, 3-level secondary) committed before any test pass; one test run.
When it resumes, the freeze addendum is written and committed first. No InternVL pass has been run.

## 6. Disclosed looks before this commit

The analysis code was run end to end on **val outputs** before this commit, as the brief asks (files `*_dryrun*`).

| Step | Val dry-run value seen |
|---|---|
| Geometry | full G 0.908; phase-matched G 0.712 (drop +0.196) |
| Shapley (val) | S1 +0.306: walking +0.117, control +0.164, intersection +0.023, looking +0.001 |
| Control-2 (val, CPU) | R1-2L 0.812, R3-2L 0.533, S1-2L +0.279 |

The control-2 GPU-part code was checked on a **pipeline test** that feeds val's existing 3-level scores under 2-level
names (`control2_val_plumbing_3Lscores.json`). It reproduces the frozen val P1 (+0.244) exactly. It is a code check,
not a result. Nothing on test was computed before this commit.

## 7. Commands (run after this commit)

```
python -W ignore phase2b/src/audit_geometry.py --pie <PIE>/annotations --samples outputs/samples_all --splits train val test
python -W ignore phase2b/src/shapley.py --split test --d3 outputs/t_td3{a,b,c}/scores_TD3{a,b,c}_qwen.parquet
python -W ignore phase2b/src/shapley.py --split val  --d3 outputs/d3_qwen/v1/D3_qwen/scores_D3_qwen.parquet
python -W ignore phase2b/src/control2.py jobs --d3 <test D3 parquets>
python -W ignore phase2b/src/control2.py final --split test --d3 <test D3 parquets> --c2l <scores_TC2L_qwen.parquet>
python -W ignore phase2b/src/control2.py final --split val  --d3 <val D3 parquet>
```
