# Event handbook

Two sections: the **proxy rules actually used** in this pilot, and a **draft guide for human annotators** (not yet used).

## 1. Proxy labels used in Gate 1

These are derived automatically from existing per-frame annotations. They are **not** independent event annotations, and no agreement statistic can be computed for them.

| Proxy state | Rule (per frame) |
|---|---|
| Waiting | not crossing, standing, not looking |
| Assessing | not crossing, standing, looking |
| Preparing | not crossing, walking |
| Initiating | first 15 frames of a crossing bout |
| Crossing | crossing, after the first 15 frames |
| Unknown | fully occluded or `crossing-irrelevant` (excluded from losses) |

**Known weakness:** "preparing" includes anyone walking along a sidewalk, so it doesn't reflect crossing-directed movement. The labels describe visible motion and gaze; they say nothing about mental intention.

## 2. Draft guide for human annotators

Label **visible state only**, never inferred intention. Use *unknown/ambiguous* whenever evidence is insufficient.

| Event | Observable evidence | Boundary |
|---|---|---|
| Waiting | Stationary or idle; no orientation toward the road | Starts when no other state applies |
| Assessing | Head or body visibly oriented toward traffic, not moving toward the road | Needs a visible head turn; ends when crossing-directed movement starts |
| Preparing | Approaching the curb or orienting the body to the crossing path | Must be crossing-directed; ends at the first step onto the road |
| Initiating | Stepping off the curb or first entry into the roadway | The transition period onto the road |
| Crossing | Traversing the roadway | Ends on leaving the road |
| Aborting | A crossing attempt interrupted or reversed before completion | Optional in a first pass if rare |
| Unknown/ambiguous | Occluded, out of frame, or unclear | Use freely |

**Reliability plan (from `pilot.md`):** double-annotate a subset, then report Cohen's kappa or Krippendorff's alpha, per-class agreement and confusion matrices. Report frame-level agreement and **segment-level agreement with an onset-timing tolerance**, because frame-level kappa is inflated by temporal persistence. Check class prevalence before freezing the threshold.
