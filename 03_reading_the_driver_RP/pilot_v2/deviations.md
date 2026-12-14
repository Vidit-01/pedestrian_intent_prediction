# Pilot v2 — pre-registered deviations from pilot.md

Written on 2026-11-01, **before any v2 gate was computed** and before the A1 instrument was run.
Machine-readable values are in `config.json`; its sha256 is in `config.sha256`. Nothing below may change
after a v2 gate result is seen. Any later change goes in the "Post-hoc log" at the end, with a timestamp and
the reason.

What was already known when this was written:
- the v1 gate outcomes;
- Step 0.1 (`obd_resolution_report.md` §1);
- the underpowered Step 0.2 result (`obd_resolution_report.md` §2).

No A1 result was known.

---

## D1 — Phase-matched negatives

Draw extra negative windows from earlier in non-crossers' tracks, so that their time-to-track-end distribution
overlaps the crossers'.
- **Protocol.** The same 16-frame observation; candidates every 6 frames; each candidate is accepted with
  probability proportional to target/candidate density in 1 s bins of time-to-track-end; at most 6 accepted
  windows per track.
- **Pseudo-event.** Each negative gets a pseudo-event at its window end plus a TTE drawn from the positives' TTE
  distribution.
- **Time-to-track-end** is removed from the matching cells and from the G2 base model, and kept only as a
  descriptive variable.

**Justification.** In PIE the annotation protocol ends non-crossers' tracks at (`crossing_point` + 2 frames),
while crossers stay annotated as they cross. Time-to-track-end therefore encodes the label by construction:
non-crossers' standard windows have a median of 44 frames, crossers' 326 (`../pilot_v1_outputs/windows.parquet`,
test split). That is a property of how the annotation was made, not something either the pedestrian or the driver
does. Adjusting or matching on a variable that is nearly the label is over-control: it removes the outcome
variation the analysis needs. Re-sampling negatives along their own tracks is the control the confound actually
calls for, the phase-resampling control proposed by Shekh. It compares crossers with non-crossers seen at
comparable distances from their annotation end.

## D2 — Validation of the heuristic exclusions

The signal and lead-vehicle exclusion rules are validated by annotation.
- **Sample.** 100 rule-excluded raw onsets drawn at random (seed 7).
- **Rule.** If ≥ 25 % are labelled *pedestrian-responsive by both annotators*, the rules are declared invalid
  and **all** raw onsets go to human attribution (ped_hi / ped_any / nonped / ambiguous). Otherwise the rules
  are kept.
- Raw and rule-flagged onsets are stored in separate columns, so either outcome can be applied without
  recomputation.

**Justification.** PIE annotates neither the ego lane's signal nor a "near zone", so both rules are proxies:
- any visible red or amber regular light;
- any car, truck or bus centred and large in the image.

At urban intersections both conditions hold most of the time, whether or not the driver is reacting to the
pedestrian. A driver can also brake for a pedestrian while a light is red. A proxy whose error rate is unknown
should be measured against the human attribution the pilot already budgets for, not trusted by default. The 25 %
threshold sits well above the share at which the rules would be a reasonable approximation, and it is fixed here.

## D3 — G1 denominator

G1 coverage is computed over crossing tracks whose ego vehicle is **moving at pedestrian appearance** (primary
source speed ≥ 0.5 m/s). The threshold stays at 30 %. The stationary share is reported as a finding.

**Justification.** The question is whether models read the driver's *deceleration* response. A vehicle that is
already stopped when the pedestrian appears cannot decelerate in response to them, so those tracks are outside
the population the question is about. Leaving them in the denominator measures how many tracks the dataset
contains, not how well onsets are detected among tracks where an onset is possible.

## D4 — Onset source and timing resolution

- **Facts.** Step 0.1: OBD_speed updates at 1.64 Hz effective (0.6 s resolution) and fails the ≥ 10 Hz
  criterion. GPS_speed updates at 12.59 Hz pooled; the accelerometer axes at ~12.3–12.5 Hz.
- **Step 0.2.** The first visual-lag measurement (Farneback flow, acceleration-level, 10 clips) could not
  resolve lag: peaks r ≈ 0.25, per-clip lags spread over ±45 frames (`obd_resolution_report.md` §2).
- **A1.** Re-run Step 0.2 with a pre-specified, stronger instrument:
  - road-plane homography (LK + RANSAC, all boxes masked) at 640×360;
  - 30 clips (seed 4242), ±10 s around a clear braking event;
  - lag estimated by **speed-level** cross-correlation.

  **Pass bar:** visual-vs-GPS speed r ≥ 0.8 (at lag 0) in ≥ 80 % of clips **and** a peak width ≤ 7 frames.
  **Peak width is defined as the width of the 95 % clip-bootstrap interval of the pooled peak lag.** For smooth
  speed series a 90 %-of-peak width does not measure timing precision. This operational definition is fixed now,
  before A1 is run. If A1 passes, rule 0.3 is applied unchanged with the measured lag. If GPS |lag| > 3 frames,
  the rule selects the visual source.
- **A2.** The longitudinal accelerometer is added as a candidate source, used as a cross-check.
  - **Filter.** Butterworth, order 2, 2 Hz cutoff: zero-phase offline, causal online.
  - **Axis and scale.** Chosen by pooled OLS against GPS-derived acceleration with per-video intercepts, using
    vehicle annotations only.
  - **Detector.** The same threshold/duration detector.
  - **Primary source = GPS.** Agreement is reported as the median |difference| and the share within ±3 frames.
- **A3 (added after the Step-0.2 instrument was found underpowered, before any A1 result was seen).** If A1
  fails, there is no switch to the visual signal and no stop. GPS is the provisional source, and the Step-3
  human timing validation decides:
  1. If the GPS IQR of (onset − annotator consensus) is ≤ 6 frames, accept GPS and apply a global shift equal
     to its median signed error.
  2. Otherwise, if the accelerometer IQR is ≤ 6 frames, switch to the accelerometer, with its shift.
  3. Otherwise, set the timing resolution to the smaller IQR, widen the Δ bins and δ per rule 0.4, and record
     "onset timing resolution limited to X s on PIE" as a finding.
- **Rule 0.4.** GPS / accelerometer resolution is ≈ 3 frames (0.1 s), so δ = 0.2 s and 0.5 s Δ bins stand
  unless A3 widens them.

**Justification.** Onset timing is the measurement the whole question rests on. A 0.6 s source can't place an
onset inside a 0.53 s window. Validating the source against an independent instrument, and then against human
judgement, is the minimum needed before any Δ-based analysis.

**Timing-validation operational definitions (fixed before any human label exists):**
- The timing ICC(2,1) is computed on onset frames measured **from the clip start** (t_appear − 1 s), the scale
  the annotators work on. Absolute video frame numbers differ by thousands between tracks and would make ICC
  trivially ≈ 1.
- Detector error = detector onset − consensus (the mean of the two annotators, tracks both marked); onset
  existence counts as positive when both annotators marked an onset and negative when neither did.
- The timing subset excludes the A4-flagged videos.

## D5 — Separability probe (validity check on D1)

After phase matching, a logistic probe using only box height at window end, the box's minimum distance to the
image edge (normalised) and TTE must have test AUC ≤ 0.75, with a track-clustered CI reported. If AUC > 0.75 the
matched set is invalid, and the analysis stops before G2–G4.

**Justification.** D1 removes one known proxy for the label. Others may remain: a pedestrian about to leave the
annotation is often small or near the image edge. If simple geometry still separates the classes, then any
G2–G4 effect could come from residual phase information rather than from the driver's response.

## D6 — Cross-validation

**Primary.** 5-fold track-level cross-validation over all PIE tracks (seed 42, stratified by label × set), for
the gates and measurements, using pooled out-of-fold predictions and track bootstrap. **Secondary.** The official
test split.

**Scope rule for ped_hi (fixed now).** Attribution labels exist only for the annotated samples.
- If the optional package (d) (all remaining raw onsets) is fully labelled, CV covers ped_hi on all tracks.
- Otherwise ped_hi-dependent gates use the official test split, which is fully labelled, as primary, and CV on
  labelled tracks as secondary. ped_any quantities use CV as primary in either case.

**Justification.** The official test split is a single set (set03): fewer than 300 eligible crossing tracks, from
one recording period. Cross-validation over all tracks uses about three times as many independent pedestrians and
removes the dependence on one set's idiosyncrasies. Track-level folds keep every window of a pedestrian in one fold.

## A4 — Videos with GPS below 10 Hz

`set03/video_0004` (7.18 Hz) and `set03/video_0005` are flagged (`obd_resolution_per_video.csv`). Every analysis
is run with and without them. **The primary analysis excludes them.**

**Justification.** The ≥ 10 Hz criterion is a property of the source on a given recording. Recordings that fail
it shouldn't contribute onset times at a resolution they can't support.

---

## Post-hoc log

(empty)
