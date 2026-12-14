# Seeing or Reasoning? Summary of results

**Last updated:** 13 Dec 2026. This is a short version of `RESULTS_OVERALL.md`; every number is copied from there, and the § references point to it. Brackets are 95% clip-cluster confidence intervals. All headline numbers are on test data, scored once with the frozen code.

## The question

A vision-language model (VLM) watches 16 frames of dash-cam video and predicts whether a pedestrian will cross. When it fails, is that because it **cannot see** the key cues (walking, looking, crosswalk, signal, intersection) or because it **cannot use** them?

We split the task into two steps: the VLM answers five yes/no cue questions (seeing), then predicts crossing from a sentence listing five cue values (predicting). We give the predicting step either the **true** cues (R2) or the model's **own perceived** cues (R4).
- **P1 = R2 − R4** is the cost of seeing errors inside the VLM.
- **S1 = R1 − R3** is the same cost for a plain supervised reader.
- **Gap R1 − R2** is how much worse the VLM uses true cues than the supervised reader does.

## Main results (PIE test, four models)

| | Qwen-3B | Qwen-7B | InternVL-2B | InternVL-8B |
|---|---|---|---|---|
| R2, VLM + true cues | 0.680 | 0.782 | 0.734 | 0.768 |
| R4, VLM + own cues | 0.577 | 0.742 | 0.572 | 0.775 |
| **P1 = R2 − R4** | **+0.103** [+0.03, +0.18] | +0.041 [−0.03, +0.10] | **+0.162** [+0.10, +0.24] | −0.007 [−0.06, +0.05] |
| **S1 = R1 − R3** | **+0.163** [+0.07, +0.25] | **+0.091** [+0.03, +0.15] | **+0.163** [+0.12, +0.20] | **+0.168** [+0.13, +0.20] |
| Gap R1 − R2 (speed off) | +0.083 [+0.02, +0.15] | +0.071 [+0.00, +0.14] | +0.105 [+0.04, +0.17] | +0.158 [+0.08, +0.24] |
| R0, asking directly | 0.757 | 0.777 | 0.369 | 0.483 |
| Outcome row, PIE / JAAD | C / none | B / B | C / none | B / B |

**What holds in all four models**
- **Seeing loses information.** A supervised reader on each model's perceived cues loses 0.09 to 0.17 AUC (S1), and **walking is always the costliest cue** to get wrong.
- **The models also read true cues differently from the data** (gap +0.07 to +0.16). "Looking means crossing" shows up in three of the four models, although in PIE the data points slightly the other way.
- **A correct walking sentence helps the direct answer** in every model where it was tried.

**What depends on the model**
- **Size, not family, decides the outcome row.** The smaller models (Qwen-3B, InternVL-2B) give row C (seeing and cue use both cost accuracy). The larger ones (Qwen-7B, InternVL-8B) give row B: their own two-step answer barely suffers from their perception errors (P1 near 0), although S1 shows the errors are still there.
- **Asking directly works for Qwen but not InternVL** (R0 0.76–0.78 against 0.37–0.48). So the two-step route helps InternVL a lot and Qwen not at all.
- **Cue answers are badly placed even when ranking is good.** Qwen-3B says "walking" for 67% of pedestrians (true 31%) and "looking" for 4% (true 26%). Qwen-7B ranks crosswalk and signal well (AUC 0.91, 0.93) but says yes for 3% and 9% (true 76%, 75%). InternVL-8B is the best perceiver (scene cues AUC 0.94–0.95, yes-rates near the truth).

## JAAD (strict transfer, nothing tuned on JAAD)
- No model shows a perception cost that survives Holm correction. Qwen-3B's P1 is +0.102 [−0.00, +0.20], similar in size to PIE but not clear.
- Geometry falls to chance (0.486 against 0.931 on PIE).
- For Qwen-3B on JAAD, walking is perceived well (AUC 0.86), and most of the remaining cost is in traffic control (§17; 7B in §20, InternVL in §25.13).

## Follow-up studies (Qwen-3B unless stated)
- **Probes (§21):** linear probes on hidden states rank cues clearly better than the model's yes/no answers (walking 0.862 against 0.771; signal 0.938 against 0.841; crosswalk 0.949 against 0.882; Holm p 0.0015 each). The information is inside the model but not surfaced. Feeding the probe cues back through the frozen pipelines does **not** clearly improve crossing prediction, and the probes do not transfer to JAAD.
- **Walking sentence (§22):** telling the direct prompt the annotated walking label raises AUC from 0.572 to 0.665 (+0.092, Holm p 0.001). With *predicted* walking the gain mostly disappears; on PIE test the probe's walking sentence gives −0.001. Simulation suggests walking AUC of about 0.85 is needed for a clear gain. Writing the walking direction into the activations does nothing.
- **Soft-cue reader (§23):** a logistic reader on the probe's continuous cue scores reaches 0.762 on PIE test, +0.160 over asking directly without speed, closing 91% of the gap to true cues. It does not replicate on 7B, does not transfer to JAAD, and still trails box geometry. Whether it survives phase matching is **pending** (run done, held at data check SC-06).
- **Window-timing audit (§24, exploratory):** a box-only sequence model (no vision, no speed) scores **0.935** on standard PIE test but **0.571** once non-crossers' windows are matched to the crossers' track phase. Models with Qwen-3B vision features keep 0.71–0.79 there (box + vision − box only: +0.156 [+0.098, +0.217]). PIE's high geometry scores are largely a window-sampling artefact.

## What it means
1. **Perception is the main bottleneck**, and walking is the cue that matters most. Bigger models hide this in their own two-step answer, but the information loss is still measurable.
2. **Yes/no answers are the weak point**, not what the model encodes: probes and continuous scores carry much more than the binary answers do.
3. **"Describe the scene, then decide" is a diagnostic tool**, not a reliable accuracy gain. Whether it helps depends on how well the model answers directly.
4. **PIE scores need a phase-matched control.** Without it, box-only models look far stronger than they are.

## Limitations
- Two model families, two sizes each; one resolution (672 px).
- Annotations are treated as truth; crosswalk and signal come from a proxy attribute in PIE.
- Views, combiners and thresholds were frozen on validation; the InternVL freeze addenda were written after the Qwen test results were known.
- The soft-cue and timing-audit results on phase-matched windows depend on the SC-06 decision.

## Open decisions
- **SC-06:** accept the two anchor passes that miss tolerance by 0.00008 and 0.00007 (0.02008, 0.02007 against 0.02), so the phase-matched soft-cue analysis can run?
- **CBH:** awaiting your choice.
