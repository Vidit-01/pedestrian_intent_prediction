# Pilot v2 — Step 0: ego-signal temporal resolution and lag

**Status: STOPPED at Step 0.3.** The pre-committed decision rule can't be applied faithfully, because the
Step 0.2 lag measurement is too noisy to tell whether |lag| ≤ 3 frames for any source. Following the ground
rules ("If something unforeseen forces a change, stop and report"), no onset source has been chosen and
nothing after Step 0 has been run. Steps 1–3 wait for your decision (section 4).

Sources:
- `obd_resolution_summary.json`, `obd_resolution_per_video.csv`, `plots/obd_run_lengths.png` (Step 0.1)
- `step0_lag/lag_summary.json`, `step0_lag/lag_per_clip.csv`, `step0_lag/clips/*.csv`, `plots/step0_lag_clips.png` (Step 0.2)
- Code: `scripts/s01_obd_resolution.py` (local, official `annotations_vehicle.zip`), `scripts/s02_visual_lag.py`
  (Kaggle kernel `rushabh26/pilot-v2-step0-lag`, dataset `trnhuminhtr/pedestrian-intention-estimation-pie`)

## 1. Step 0.1 — update rates (all 53 videos, frames where OBD speed ≥ 0.5 m/s)

Run length = number of consecutive frames holding an identical value; effective rate = 30 fps × runs / frames.

| Signal | Median run (frames) | IQR | Effective rate, pooled | Per-video rate (min – median – max) | Videos < 10 Hz |
|---|---|---|---|---|---|
| **OBD_speed** | 10 | 1 – 21 | **1.64 Hz** | 1.17 – 1.65 – 2.29 Hz | 53 / 53 |
| GPS_speed | 3 | 1 – 3 | 12.59 Hz | 7.18 – 12.66 – 16.19 Hz | 2 / 53 (set03/video_0004, set03/video_0005) |
| accX | 3 | 1 – 3 | 12.49 Hz | — | — |
| accY | 3 | 1 – 3 | 12.28 Hz | — | — |
| accZ | 3 | 1 – 3 | 12.40 Hz | — | — |

(`obd_resolution_summary.json` keys `<field>|moving`; per-video rates in `obd_resolution_per_video.csv`.
Including stationary frames, OBD drops to 1.06 Hz.)

**Finding.** PIE's OBD speed is a ~1.6 Hz signal held across frames, so its resolution is about 0.6 s. Its
derivative is a staircase: see the periodic blue trace in `plots/step0_lag_clips.png`. That explains v1's
median 52-frame causal-detector delay. **OBD fails the ≥ 10 Hz criterion.** GPS speed and the IMU update at
about 12.5 Hz. GPS passes ≥ 10 Hz on the pooled rate (my reading of "effective"); 2 of 53 videos are below 10 Hz.

## 2. Step 0.2 — lag against visual ego-motion (10 clear braking clips)

- **Clips.** The first event per video where smoothed OBD speed falls ≥ 3 m/s within 3 s while moving ≥ 5 m/s.
  52 videos qualified; 10 were drawn with seed 42, one per video.
- **Window.** [onset − 3 s, onset + 4 s] = 210 frames.
- **Decoding.** Sequential, so frame indices are exact. Video frame counts equal annotation frame counts in 10/10 clips.
- **Visual speed proxy.** Median Farneback flow magnitude at 480×270, in a road region (rows 55–80 %, columns
  15–85 %), with every annotated pedestrian and vehicle box masked.
- **Acceleration.** Savitzky–Golay derivative (15 frames, order 2) for every signal.
- **Lag convention.** Positive lag = the sensor lags the video.

| Signal | Pooled peak lag | Pooled peak r | Lags within 90 % of peak | Per-clip lag median [IQR] | Per-clip peak r (median) |
|---|---|---|---|---|---|
| OBD_speed | −6 | 0.27 | −12 … +31 | +10.5 [−22.5, +24.5] | 0.55 |
| GPS_speed | −36 | 0.27 | −40 … +5 | +16.5 [−34.8, +23.5] | 0.42 |
| accX | +3 | 0.25 | 0 … +5 | +2.0 [+0.3, +7.8] | 0.39 |
| accY | +1 | 0.23 | −3 … +7 | +8.5 [−15.0, +31.3] | 0.46 |
| accZ | +16 | 0.32 | +2 … +20 | +11.5 [−22.0, +22.5] | 0.55 |

(`step0_lag/lag_summary.json`; per clip `step0_lag/lag_per_clip.csv`.) For GPS, the pooled correlation is flat
at 0.23–0.25 from −15 to +15 frames.

**Finding: the measurement cannot resolve the lag.**
- The acceleration-level cross-correlation peaks are low (r ≈ 0.25) and broad: 17–43 frames wide at 90 % of peak.
- Per-clip lags scatter across the whole ±45-frame search range.
- The visual proxy tracks speed well in some clips: r with OBD speed is 0.77–0.96 in 7/10 clips. It fails in
  others: r = 0.04 (set03/video_0015), 0.01 (set06/video_0004), 0.59 (set04/video_0005). The failing clips show
  jumps consistent with unmasked moving objects or turns entering the road region.
- Differentiating that proxy amplifies its noise, so the acceleration-level comparison is dominated by noise.

A ±3-frame criterion can't be confirmed or refuted for any source with this instrument.

Observation only (the IMU isn't an option in the 0.3 rule): accX gives the sharpest and most consistent
peak (+3 pooled, IQR +0.3…+7.8). However, the IMU axis and sign were set per signal from the data, so this is weak evidence.

## 3. Why I stopped instead of applying the rule

Read literally, rule 0.3 goes: OBD fails (1.6 Hz) → GPS meets ≥ 10 Hz, but |lag| ≤ 3 is *not demonstrated* →
**visual ego-motion becomes the onset source for all tracks.** Three problems with that:

1. The rule assumed 0.2 would produce a measurable lag. GPS failed it not because GPS lag was shown to be large,
   but because no lag could be measured at all.
2. The fallback source is the same visual signal that just failed at speed level in 2 of 10 clips and is too
   noisy at acceleration level to localise its own timing. Calibrating detector thresholds "once on the 10 clips"
   with this signal would build the whole v2 pipeline on an unvalidated instrument.
3. Fixing either problem means changing a method after seeing data. That is exactly the case the ground rules
   reserve for you.

**Pre-committable consequence (Step 0.4, independent of the choice above):** if OBD were kept, its resolution
(~0.6 s) is coarser than 0.5 s, so Δ bins would widen to 1.0 s and δ would become 0.6 s. GPS / IMU resolution is
≈ 0.08 s (3 frames), which leaves the 0.5 s bins and δ = 0.2 s unchanged.

## 4. Options (your decision; whichever you pick gets written into config.json/deviations.md before anything runs)

- **A. Re-run 0.2 with a stronger, pre-specified instrument, then apply rule 0.3 unchanged.** *(Recommended.)*
  - **Instrument.** Road-plane homography (ORB + RANSAC on the masked road region) or RAFT flow; mask all boxes
    plus the hood.
  - **Sample.** 30 braking clips, seed fixed.
  - **Lag estimation.** At *speed* level (fewer derivative-noise problems), over a ±10 s window around each event.
  - **Validity gate on the instrument itself, fixed in advance:** visual-vs-GPS speed r ≥ 0.8 in ≥ 80 % of clips,
    and a pooled peak whose 90 % width is ≤ 7 frames.
  - **Outcomes.**
    - If the instrument passes, rule 0.3 is applied as written.
    - If it fails again, the lag is declared unmeasurable on PIE. That is itself a reportable finding for the
      fallback paper.
  - **Cost.** About 1 Kaggle CPU hour.
- **B. Apply 0.3 literally.** Visual source for all tracks, calibrated on these 10 clips. I advise against it,
  for the reasons in section 3.
- **C. Amend the rule to: "GPS if ≥ 10 Hz and the lag is not measurably > 3 frames".** The lag criterion would
  be reported as unmeasurable. This is a substantive weakening of the pre-commitment, so it would have to be
  logged as a deviation that was made knowing the 0.2 result.
- **D. Stop the driver-reaction question here.** Take the FALLBACK route, with the OBD resolution finding added
  to the paper outline.

---

## 5. Amendment A1 result (run after config.json/deviations.md were written; sha256 1be5b465…)

Instrument and pass bar as pre-registered (`config.json` → `step0.A1`). Kaggle kernel
`rushabh26/pilot-v2-a1-homography-lag`; outputs in `step0_A1/` (`A1_summary.json`, `A1_per_clip.csv`, `clips/*.csv`).

| Criterion | Pre-registered bar | Result | Pass |
|---|---|---|---|
| Clips with r(visual, GPS) at lag 0 ≥ 0.8 | ≥ 80 % | **20 %** (6 / 30) | ✗ |
| Width of the 95 % clip-bootstrap interval of the pooled peak lag | ≤ 7 frames | **10 frames** ([20, 30]) | ✗ |

Reported only: the pooled GPS peak is r = 0.39 at +30 frames, which is the edge of the search range, so it is not
a localised peak. 8 of 30 clips correlate *negatively*. The visual proxy is no more reliable at speed level than
the Step-0.2 proxy was at acceleration level. OBD gives similar values (20 % → 26.7 %, width 14).

**Outcome (pre-committed):** A1 failed → **A3**. GPS is the provisional onset source, with no shift (0 frames).
The Step-3 human timing validation decides between: accepting GPS with a global shift, switching to the
accelerometer, or declaring timing resolution limited. The visual signal is not used.
