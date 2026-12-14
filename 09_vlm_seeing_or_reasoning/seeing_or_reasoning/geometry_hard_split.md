# Upgrade: "Where geometry fails" — a geometry-hard split as the paper's organising lens

## Why this is better than another new idea

A box + speed logistic regression already scores 0.91 AUC on PIE val. On most tracks, then, **no visual or behavioural understanding is needed**, and every published "contextual understanding" claim, VLM or trained, is measured mostly on cases geometry already solves.

The interesting question is narrower and sharper:

> **On the tracks where box geometry and ego speed fail, does anything else help: human-annotated behaviour cues, VLM perception, VLM prediction?**

This is the hypothesis-only / adversarial-filtering logic from NLP evaluation, applied to pedestrian crossing prediction. The searches found no PID paper that defines a shortcut-residual split. Kotseruba 2021 analyses data properties; Rasouli 2024 builds scenario-based splits for trajectories, not shortcut residuals.

It **keeps everything already built**. It adds about one day of CPU work, and makes every outcome of the decomposition paper more interesting.

## Definition (frozen before any VLM result is examined)

1. **Geometry model G:** the pilot's B-LR (10 features: speed v0, v1, Δv, mean; box cx, cy, w, h at the last frame; Δcx, Δh).
2. **Cross-fitting:** G's score for each PIE track comes from a model trained **without that track's clip**:
   - leave-one-clip-out on train + val;
   - for test, the model trained on train.
3. **Geometry-hard subset H:** tracks where G is wrong or unsure. Primary definition, fixed now:
   - tracks with |p_G − 0.5| < 0.25 (unsure), **or**
   - tracks misclassified at G's val-optimal threshold.
4. **Sensitivity:** bottom 30% of tracks by G's per-track log-likelihood of the true label.

Report n, positives, clips and positive rate for H on every split.

## What gets measured on H vs the easy complement E

| Quantity | Cost | Question answered |
|---|---|---|
| R1 cue-only LR, and R1 + G | CPU | Do **human-annotated** walking, looking or crosswalk cues carry signal *where geometry fails*? An upper bound on what perfect behaviour perception could add |
| R0 end-to-end VLM | already scored on val; test run | Does the VLM do better or worse than chance on H? |
| Per-cue VLM perception AUC on H vs E | from the perception runs | Is perception worse on the hard tracks (small, occluded pedestrians)? |
| R2, R4 on H | from the text runs | Does oracle-cue or cue-mediated VLM prediction add anything on H? |
| Incremental value: AUC(G + X) − AUC(G) on H, for X ∈ {oracle cues, VLM-perceived cues, VLM score} | CPU | The deployment-relevant number: does X help a geometry model? |

## Outcomes (all reportable)

| Result on H | Message |
|---|---|
| Oracle cues help, VLM perception does not | "Behaviour cues matter exactly where geometry fails, and VLMs cannot yet see them." Clear target for future work |
| Oracle cues help, VLM perception helps too | "VLM perception adds value precisely on geometry-hard cases." A positive, deployable result |
| Oracle cues do not help | "On PIE, even perfect behaviour labels do not resolve the geometry-hard cases." A benchmark-validity finding: the remaining errors may be label noise or unannotated factors |
| VLM below chance on H | "VLM errors concentrate where it matters." Safety-relevant |

## CPU-first order (results within one day, no GPU)

1. Cross-fitted G on train + val → define H on val.
2. R1 (cues only) and G + cues on H vs E, **val**. This tells you immediately whether human behaviour cues carry anything beyond geometry, which decides the paper's framing before any GPU spend.
3. Re-slice the existing pilot VLM scores (C1–C6) on H vs E. Free.

## Risks

- **H is small.** About 25–35% of tracks, so roughly 60–80 val and 180–250 test tracks, with few positives. Use test for claims and val for framing only; report CIs throughout.
- **H selects on G's errors**, so G's AUC on H is near 0.5 by construction. Compare *other* predictors on H. Never compare G vs X on H as evidence that X beats G; use incremental value on the full set as well.
- **Label noise concentrates in H.** That is a finding (third row of the outcome table), not a bug. Report it with examples.
