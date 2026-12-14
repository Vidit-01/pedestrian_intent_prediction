# Results: G0 (visual verification of event typing), done by a model rater

Run 2026-11-20. Code: `code/p0b_render.py`, `code/p0b_render2.py`, `code/p6_g0_score.py`. Labels: `p0b_labels_model_rater.csv` (120 tracks), `p0b_labels2_model_rater.csv` (30 fresh PIE tracks). Images: `p0b_img/`, `p0b_img2/`. Scores: `results/g0_scores.csv`, `results/g0_validation_scores.csv`, `results/g0_disagreements.csv`.

## Read this first: who did the labelling
**I (Claude) labelled the tracks, not you.** `pilot.md` specifies the author as the rater, with an intra-rater kappa from 30 repeats a day apart. What I did instead:
- Rendered a 2x2 montage per track (frames end-90, -60, -30, 0, pedestrian boxed). PIE frames were fetched by HTTP range requests from the York server, so no videos were downloaded.
- Labelled all 120 tracks of `p0b_sample.csv` looking only at the images (not the stratum, end-reason or speed columns), with categories ego_passed / occluded / clip_end / other. A pedestrian at an image border while the scene moves = ego_passed; hidden behind a vehicle/crowd = occluded; visible in the interior = other (cannot tell from frames).
- **No intra-rater kappa:** I cannot re-rate "a day later" with no memory. The kappa below is heuristic-vs-my-labels only.
- I cannot see GPS speed, and "ego was moving" is judged from how the scene shifts. For slow or stopped ego that judgement is uncertain.
Treat this as a **model-rater G0**. It does not replace your own check, but it is a real look at the footage and it found real problems.

## Result 1: the pre-registered typing rule fails G0
Pass = ego_passed; censored = occluded / clip_end / other. Tracks whose type is decided by the end rule (non-crossers and "irrelevant"; n = 78):

| Rule | Agreement | Kappa |
|---|---|---|
| Frozen main rule (border exit + PIE ego > 5 km/h; "irrelevant" always pass) | 65.4% | 0.31 |
| Same, PIE only (n = 39) | 56.4% | 0.07 |
| Same, JAAD only (n = 39) | 74.4% | 0.44 |

Gate: >= 90% and kappa >= 0.8, so **G0 fails on the frozen rule.** Two causes:
1. **"Irrelevant pedestrians are pass" is wrong.** 18 false passes (8 PIE, 10 JAAD): irrelevant tracks often end occluded or visible in the interior, not at a border.
2. **The PIE ego > 5 km/h condition misses real border exits.** Of 36 PIE non-crossing border exits in both samples, 13 are labelled ego_passed with ego <= 5 km/h. GPS speed and my labels overlap with no clean threshold (the 5 km/h cut gives 64% agreement; no cut at all gives 92%).

## Result 2: one repair, re-checked on fresh data
Repair (the single allowed by `pilot.md`): **pass = the track ends at an image border, for every non-crossing track (variant 2b, no speed condition); "irrelevant" tracks are typed by the same end rule instead of being forced to pass.**

| Check | n | Agreement | Kappa |
|---|---|---|---|
| In-sample (the 78 non-crossing tracks the repair was derived from) | 78 | 92.3% | 0.84 |
| of which JAAD | 39 | 100% | 1.00 |
| of which PIE | 39 | 84.6% | 0.70 |
| **Fresh PIE sample, never seen before the repair** (stratified: 10 slow-ego border exits, 7 fast-ego, 13 non-border) | 30 | **90.0%** | **0.80** |

By stratum on the fresh sample: fast-ego border exits 7/7 correct; non-border tracks 13/13 correct (11 occluded, 2 other, none were border exits); slow-ego border exits 7/10 correct. The 3 misses are slow-ego exits where the ego was stopped (queued at a light or behind a tram) and I labelled "other"; these are the cases the speed condition was meant for. A speed threshold would not separate them (their GPS speeds, 0.8-2.8 km/h, overlap with 1.0-4.4 km/h for real passes).

## Decision
- **G0 passes after one repair, narrowly.** The fresh-sample result sits exactly on both thresholds with n = 30 (agreement 27/30, 95% CI roughly 74-97%), and it was a deliberately hard sample (slow-ego exits over-represented).
- Pilot rule: "G0 fails twice -> stop". It failed once (frozen rule) and passed on the re-check, so the competing-risks framing is **not stopped by G0**.
- The repaired typing is not frozen into the pilot results yet. **Every number in `results_P0.md` to `results_P5_phase_control.md` used the old rule** (ego > 5 km/h; irrelevant = pass). In particular PIE "pass" counts and the 60 PIE censored tracks change. The pilot's own limitation note ("GPS speed used for typing and for features") is removed by the repair.

## Limits of this G0
- One rater, a model, with the labelling procedure above; no intra-rater kappa.
- The repair was designed after seeing sample 1, and the JAAD half of the repair (irrelevant by end rule) is validated only in-sample (39/39).
- The fresh sample is PIE only and small.
- "other" mixes "cannot tell" with "visible interior"; collapsing it into censored is a judgement call.
- Your own pass over `p0b_labels_model_rater.csv` (it shows my label next to each track, so it is not blind) or a fresh blind pass would still be the proper G0.

## Suggested next step
Re-run P1-P3 under the repaired typing (about 25 minutes on the local GPU, no new design decisions), and compare against the old results. That is the sensitivity the pilot already required (variant 2b), now justified by evidence.
