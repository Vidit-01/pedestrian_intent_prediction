# Pilot v2 — annotation package

Two annotators work **independently**: no discussion and no looking at each other's sheets. Each fills only
their own CSVs. The `*_DO_NOT_SHOW_ANNOTATORS.csv` files are for the analyst, so keep them away from the annotators.

| Task | Clips | Your sheet | Rows |
|---|---|---|---|
| 1. Onset attribution (**required**) | `clips_attribution.zip` → `attr/<onset_id>.mp4` | `attribution_annotator_<A or B>.csv` | samples (a)+(b)+(c) |
| 2. Onset timing (**required**) | `clips_timing.zip` → `timing/<ped_id>.mp4` | `timing_annotator_<A or B>.csv` | 100 tracks |
| 3. Attribution, optional extension | same zip | `attribution_optional_d_annotator_<A or B>.csv` | all remaining onsets |

Every clip shows the frame number in the top-left corner and a **green box around the target pedestrian**.
Clips are 960×540 at 30 fps (`mp4v`; VLC or mpv will play them).

## Task 1 — attribution (3-second clips: 2 s before to 1 s after a moment the car starts to decelerate)

For each row, watch the clip and write in `label`:
- `pedestrian`: the deceleration is plausibly a response to the **green-boxed pedestrian**. No other plausible
  cause is visible, and the pedestrian is near or approaching the road.
- `non_pedestrian`: there is another plausible cause. Write the cause in `nonped_reason`, using one of
  `cut_in`, `speed_bump`, `turn_or_intersection_approach`, `other_obstacle`, `general_slowing`.
  This includes slowing for a red light or for a vehicle ahead.
- `ambiguous`: you can't decide between the two.

`notes` is free text. Don't skip rows: if a clip is broken, write `ambiguous` and note `broken clip`.

## Task 2 — timing (one clip per pedestrian, from 1 s before they appear until 1 s after the event)

Write in `onset_frame` the frame number (from the overlay) where **the car visibly starts to slow down**:
pitch forward, or the scene flow decelerating. Use the first such moment after the clip starts. If the car
doesn't slow down at all in the clip, leave the field **blank**. Mark the slowing even if you think it isn't
caused by the pedestrian.

## Return

Send back the four filled CSVs: `attribution_annotator_A.csv`, `attribution_annotator_B.csv`,
`timing_annotator_A.csv`, `timing_annotator_B.csv`. Add the two `optional_d` sheets if you did task 3.

Analyst ingest (computes κ, the D2 statistic, ped_hi/ped_any, timing ICC and errors, and the A3 rule):

```
python annotation_ingest.py --attr-A attribution_annotator_A.csv --attr-B attribution_annotator_B.csv \
    --timing-A timing_annotator_A.csv --timing-B timing_annotator_B.csv
```
