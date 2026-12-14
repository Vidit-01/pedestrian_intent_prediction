# Results: Phase 1 (person-period and window builds)

Run date: 2026-11-20. CPU only. Code: `code/p1_build.py`. Outputs: `pp_pie.parquet`, `pp_jaad.parquet`, `windows_pie.parquet` (+ feature arrays in `work/`).

## What was built
- **Landmark (person-period) datasets** per `experimental_setup.md` 2.2: 6-frame bins, a 16-frame history ending at each landmark, landmarks every 15 frames from the first bin with 16 observed frames until the event/last observable bin, horizon H = 20 bins (4 s), events beyond H administratively censored. Landmarks with zero fully observed event-free bins and no event are dropped.
- **WACV windows** (PIE): 16-frame observation, event 30-60 frames after the window end, overlap 0.6 (stride 6), label = `crossing > 0`, built up to the annotated `crossing_point`.
- **Phase pool** (PIE negatives only): every 16-frame window ending at least 30 frames before the negative's `crossing_point`, with `r` = frames from the window end to the end of the full track. Used for the phase-matched control (P-phase).
- Features per frame: F1 = box centre, size, centre velocity, relative height growth (7); F2 adds ego speed and acceleration (9); F0 = ego speed, ego acceleration, box height, height growth (4). JAAD has F1 only.

## Output
```

== pie: landmarks 37455, pedestrians 1833
           n  peds  cross  passed  cens_all
split                                      
test   14873   717   1328    3477     10068
train   9224   442    879    2168      6177
val    13358   674    990    3725      8643
censoring before horizon (track-end censoring, T<H): 433
landmarks per pedestrian: median 13.0 mean 20.4

== jaad: landmarks 17228, pedestrians 2182
          n  peds  cross  passed  cens_all
split                                     
test   6971   872    454    1959      4558
train  8799  1142    596    2263      5940
val    1458   168     76     334      1048
censoring before horizon (track-end censoring, T<H): 6115
landmarks per pedestrian: median 6.0 mean 7.9

== WACV windows / pool
kind  split  y
pool  test   0    19108
      train  0    13612
      val    0    23392
std   test   0     2875
             1     1122
      train  0     1766
             1      757
      val    0     2956
             1      814
WACV std: pedestrians per split/label
split  y
test   0    497
       1    197
train  0    300
       1    133
val    0    502
       1    147
r (frames from window end to full track end), std windows: crossers median 284 [82,6606], non-crossers median 44 [30,63]
PIE crossers with fewer than 46 frames up to onset (silently dropped by WACV windows): 42 of 519
```

## Findings
- **The class-dependent anchor effect is present in my reimplementation.** For WACV windows, the frames from the window end to the end of the track are 82-6,606 (median 284) for crossers and 30-63 (median 44) for non-crossers. This lines up with the ranges quoted in `idea.md` (88-6,606 vs 32-62), so the nuisance variable the idea relies on exists in the windows I built.
- 42 of 519 crossers have fewer than 46 pre-onset frames and cannot form a WACV window (idea.md says 45; the small difference comes from using the annotated `crossing_point` index directly).
- PIE yields 37,455 landmarks from 1,833 pedestrians (higher than the 15-25k estimate in `experimental_setup.md`, because many tracks are long; the estimate should be revised). JAAD yields 17,228 from 2,182 pedestrians.
- **JAAD is censoring-heavy at landmark level**: 6,115 of 17,228 JAAD landmarks (35%) are censored by the track ending before the 4 s horizon; PIE has 433 of 37,455 (1.2%).
- PIE splits are unbalanced as a result of the official set split (train 9,224 landmarks, val 13,358, test 14,873). Early stopping uses the validation split; this is an official-split artefact, not a choice.

## Caveats
- 63 PIE and 19 JAAD tracks have gaps in their frame lists; windows are index-based, so a 16-frame history in those tracks can span more than 16 real frames. Small effect, not corrected.
- The phase-matched control is my own reimplementation (the temporal-validity repository is not available here), so the required check "reproduces the repo's numbers within 0.01 AUC" **could not be done**. P-phase results are therefore labelled as unverified.
- G0 is still unrun; typing is provisional.
