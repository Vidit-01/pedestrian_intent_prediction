# Cue definitions (Stage A)

*Sources:*
- PIE annotation README (`Final/pilot/data_pie/repo/annotations/README.md`);
- `utilities/pie_data.py` (`_map_text_to_scalar`, `_get_annotations`, `_get_ped_attributes`);
- the XML files themselves for set01/02/04/05/06. Set03 (test) was not opened.

Code: `src/stageA_cues.py`; outputs: `cues_train.csv`, `cues_val.csv`, `stageA_summary.json`.

## A1. Annotation semantics

| Field | Exact meaning (PIE README) | Value coding in the XML (→ `pie_data.py` integer) | Level | Notes |
|---|---|---|---|---|
| `action` | Whether the pedestrian is walking or standing | `standing` → 0, `walking` → 1 | **per frame** (each pedestrian box) | Present on every annotated box. Two classes only: there is no "running" or "other" |
| `look` | Whether the pedestrian is looking in the direction of the **ego-vehicle** | `not-looking` → 0, `looking` → 1 | **per frame** | Target is the ego-vehicle (the camera car), not "at traffic" in general. A head-orientation judgement made by the annotator |
| `gesture` | Hand gesture or nod towards traffic | `__undefined__` → 0, `hand_ack` 1, `hand_yield` 2, `hand_rightofway` 3, `nod` 4, `other` 5 | per frame | Too rare to use: any gesture in the 16 frames on 0.6% of train and 0.4% of val tracks |
| `designated` | Defined in `pie_data.py` (`ND` → 0, `D` → 1) and listed in its database docstring | — | — | **Not present in any attribute XML of this PIE release** (0/843 train, 0/239 val tracks). See D15 |
| `signalized` | "Indicates whether the crosswalk is signalized" | `n/a` (no signal, no crosswalk) → 0; `C` (crosswalk lines **or pedestrian crossing sign**) → 1; `S` (**signal or stop sign**) → 2; `CS` (crosswalk or crossing sign combined with traffic lights or stop sign) → 3 | **per track** (at the pedestrian's crossing point) | One field encodes two things: a crosswalk part (C) and a control part (S). In this CSV, `n/a` is written as `none` so pandas does not read it as missing |
| `intersection` | Type of intersection at the crossing point | `midblock` 0, `T` 1, `T-left` 2, `T-right` 3, `four-way` 4 | per track | — |
| `num_lanes` | Number of lanes at the point of crossing | integer (1, 2, 3, 4, 6) | per track | Not a cue in this study; kept in the CSV |
| `traffic_direction` | One-way or two-way street | `OW` 0, `TW` 1 | per track | Val is 238 TW / 1 OW, so useless as a val feature; kept in the CSV |
| `cross` (per frame) / `crossing` (per track) | The outcome | — | — | **Never used as a cue** (A2) |

Per-frame **scene objects** are also annotated (`crosswalk`, `traffic_light`, `sign`), with boxes. They say whether such an object is visible in a frame, not whether it applies to the target pedestrian. They are kept only as a cross-check column (`scene_*_box` = any such box in the 16 window frames).

## A2. The five cues (from the 16 observed frames only)

All are computed on the pilot's S1 windows (`samples_{train,val}_S1.jsonl`): the same tracks, windows and labels as the audit.

| Cue | Rule (as implemented) | VLM question (matched to the annotation meaning) |
|---|---|---|
| **walking** | `action == walking` in ≥ 8 of the 16 window frames | "Is the person in the red box walking (rather than standing still)?" |
| **looking** | `look == looking` in ≥ 1 of the 16 window frames | "At any point in this video, does the person in the red box look towards the camera car?" |
| **crosswalk** | `signalized ∈ {C, CS}` (stand-in for `designated`, D15) | "Is there a marked crosswalk or a pedestrian-crossing sign where the person in the red box is?" |
| **signal** | `signalized ∈ {S, CS}` | "Is the crossing where the person in the red box is controlled by a traffic light or a stop sign?" (D16: PIE's `S` includes stop signs) |
| **intersection** | `intersection ≠ midblock` | "Is the person in the red box at a road intersection (rather than in the middle of a block)?" |

None of the questions mentions crossing intention, and none uses the word "cross" except as part of the noun "crosswalk" or "pedestrian-crossing sign", which name the annotated infrastructure.

## A2b. Prediction cue set (D18)

For **prediction** (R1, R1-GBT, R1-text, R2, R3, R4 and cue-flip), crosswalk and signal are merged into one 3-level cue. For **perception** (RQ1) they remain two separate targets with the questions above.

| `control` level | `signalized` codes | Meaning | R2/R4 sentences (both always stated, consistent with the level) | train n (crossing rate) | val n (crossing rate) |
|---|---|---|---|---|---|
| 0 none | `n/a` | no crosswalk, no signal | "There is no marked crosswalk or pedestrian-crossing sign here. The crossing is not controlled by a traffic light or a stop sign." | 288 (9.7%) | 83 (7.2%) |
| 1 marked only | `C` | crosswalk lines or crossing sign, no signal | "There is a marked crosswalk or pedestrian-crossing sign here. The crossing is not controlled by a traffic light or a stop sign." | 30 (80.0%) | 5 (40.0%) |
| 2 controlled | `S`, `CS` | signal or stop sign (± crosswalk) | "There is a marked crosswalk or pedestrian-crossing sign here. The crossing is controlled by a traffic light or a stop sign." | 525 (33.3%) | 151 (29.8%) |

- Level 2 states the crosswalk sentence as present. This is literally false only for the `S`-only tracks: 4 train and 2 val.
- **Predictors:**
  - Cue-only predictors use walking, looking, intersection, and control coded as two indicators (level 1, level 2).
  - GBT and text use the same information.
- **Perceived level, for R3/R4.** The rule is fixed before any perception score is seen:
  - level 2 if P̂(signal) > 0.5;
  - else level 1 if P̂(crosswalk) > 0.5;
  - else level 0.

  Here P̂ = σ(mean s) from that cue's frozen best view.

## A3. Prevalence, missingness and checks

| | train | val |
|---|---|---|
| tracks / positives / clips | 843 / 227 / 23 | 239 / 53 / 11 |
| walking | 41.2% | 31.8% |
| looking | 27.6% | 18.4% |
| crosswalk (C or CS) | 65.4% | 64.4% |
| signal (S or CS) | 62.3% | 63.2% |
| intersection | 69.3% | 68.2% |
| missing, any cue | 0 | 0 |
| window frames without the pedestrian's annotation | 0 | 0 |
| max \|sample box − XML box\| | 0.0 px | 0.0 px |

**Behaviour is nearly constant within a window.**
- Walking frames per track are almost always 0 or 16: on val, 162 tracks have 0 and 70 have 16, leaving 7 in between.
- Looking frames are mostly 0 or 16: on val, 195 have 0 and 24 have 16.
- So the ≥ 8 and ≥ 1 thresholds change very few labels.

**The scene cues are nearly collinear.**

| Pair | φ, train | φ, val |
|---|---|---|
| crosswalk–signal | 0.91 | 0.94 |
| crosswalk–intersection | 0.82 | 0.79 |
| signal–intersection | 0.76 | 0.76 |

- `signalized` is `CS` for 521 of 843 train and 149 of 239 val tracks. Only 34 train and 7 val tracks are C-only or S-only.
- In effect, the three scene cues are one "signalised intersection with crosswalk" variable.
- The behaviour cues are uncorrelated with each other (walking–looking φ ≈ 0).

**Univariate AUC of each cue for the crossing label** (descriptive only):

| Cue | train | val |
|---|---|---|
| walking | 0.67 | 0.70 |
| looking | **0.48** | **0.45** |
| crosswalk | 0.65 | 0.66 |
| signal | 0.60 | 0.64 |
| intersection | 0.63 | 0.64 |

Looking is *less* common among crossers, both on train (25% vs 29%) and on val (11% vs 20%).

**Cross-check against the per-frame scene boxes (val).**
- Crosswalk cue vs "any crosswalk box in the window": 92% agreement. There are 15 tracks with a box and coded no; 4 coded yes with no box.
- Signal cue vs "any traffic-light box": 81% agreement. 34 tracks show a light belonging to another road or direction and are coded no.

**Clip split.**
- Train = set01/02/04 (23 clips); val = set05/06 (11 clips).
- No clip is shared between train and val, and none comes from set03.
- The test sample list has not been built yet. That happens at T1, from set03, using the same code, and needs no annotation reading before then.

**Spot-check (20 val tracks, `qa_stageA/spotcheck_*.jpg`).** Each panel shows the first and last window frames from the pilot's QA sheets, a 4× zoom on the target, and the oracle values.
- **Scene cues: 20/20 consistent.**
  - The CS tracks show traffic lights and/or zebra markings.
  - The midblock tracks show none.
  - The one `S` track (5_1_1744) is a residential four-way **stop-sign** junction with no lights, which confirms D16.
- **Walking: no clear contradiction.** 4–5 cases can't be judged from two stills (e.g. 6_2_1768, 6_5_1873, labelled walking but looking stationary in both frames).
- **Looking can't be verified at the QA sheets' 672 px resolution.** Faces are a few pixels wide. This is itself the motivation for RQ1's crop arm.
- **One questionable box: 6_3_1810.** It looks like a stack of construction barrels at this resolution, probably a heavily occluded pedestrian (occlusion is annotated per frame). It is kept and flagged.

## Data-validity gate

| Cue | Missing > 20%? | Meaning matchable to a visual question? | Status |
|---|---|---|---|
| walking | no (0%) | yes | OK |
| looking | no (0%) | yes (towards the ego-vehicle) | OK |
| crosswalk | **`designated`: 100% missing**; `signalized`-C: 0% | yes, via `signalized` C/CS ("crosswalk lines or pedestrian crossing sign") | **Gate triggered on the field named in the prompt.** Stand-in proposed (D15); awaiting a decision |
| signal | no (0%) | yes, if the question says "traffic light or stop sign" (D16) | OK with D16 |
| intersection | no (0%) | yes | OK |
