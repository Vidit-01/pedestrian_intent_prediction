# Seeing or Reasoning? A perception bottleneck in cue-mediated pedestrian-intention prediction

## Full results (validation and test), what they mean, and what comes next

**Last updated:** 13 Dec 2026 (InternVL3-2B and -8B replication §25; window-timing audit §24; soft-cue route §23; probe study complete §21; walking-evidence pilot through Stage 4c §22; 7B replication §19–§20)

| | |
|---|---|
| Model | Qwen2.5-VL-3B-Instruct (revision 6628554), a 3-billion-parameter vision-language model (VLM) |
| Dataset | PIE (Pedestrian Intention Estimation): car dash-cam video with labelled pedestrians |
| Validation results | **Final.** Produced by the frozen analysis code `src/analysis.py` (git commit `48b16c8`) |
| **Test results** | **Final.** Produced by the *same* frozen code, run once on 7 Dec 2026, with no tuning after the test data were seen (git commit `c80ba7b`) |
| Second VLM | **Qwen2.5-VL-7B-Instruct (revision cc594898): done** on PIE test (frozen replication, §19) and JAAD test (strict transfer, §20). **InternVL3-2B and InternVL3-8B (a second model family): done** on PIE test and JAAD test (frozen replication, §25) |
| Follow-up studies on 3B | **Probe study (§21): complete.** H1 holds on PIE; H3 not supported. **Walking-evidence pilot (§22):** Stages 0–3 done. The activation write is inert; the annotated walking label given as a sentence raises crossing AUC by +0.092 (Holm p 0.001). With *predicted* walking (Stage 4a, CPU) the gain shrinks to +0.007 to +0.036; the probe's +0.025 is not clear. A noise simulation (Stage 4b) says walking AUC 0.85 would buy about +0.056. On PIE test (Stage 4c) the probe's sentence gives −0.001 [−0.046, +0.047], against +0.078 for the annotated label |

> **How to read this document.**
> - **§0** is the short version: read it if nothing else.
> - **§1–§5** explain the question, the vocabulary, the data, the cues and the setups.
> - **§6** explains *why we have two sets of results* (validation and test) and which one counts.
> - **§7** is the **test results, step by step**. This is the core of the document. Each step gives *what we asked*, *the numbers (test next to validation)* and *what it means*.
> - **§8** explains what changed between validation and test, and why.
> - **§9** gives the implications. **§10** gives the limitations. **§11** lists what is still unknown.
> - **§12** covers the technical health of every run. **§13** is what we run next. **§14** says where the files are.
> - **§15–§18** are follow-up studies on Qwen-3B: calibration (§15), local diagnostics (§16), JAAD transfer (§17) and the target switch (§18).
> - **§19** repeats the whole frozen PIE test analysis with **Qwen2.5-VL-7B**, step by step, with the 3B numbers alongside. **§20** does the same for JAAD.
> - **§21** is the probe study: is the cue information inside Qwen-3B's hidden states, and does reading it out help crossing prediction? **§22** is the walking-evidence pilot: does feeding the annotated walking label (as text or as an activation write) help the direct prompt? The write turned out inert.
> - **§23** is the soft-cue route: a reader fitted to the continuous cue scores, instead of yes/no sentences. It is the repair the paper rests on.
> - **§24** is an exploratory window-timing audit: a box-only sequence model against models with Qwen-3B vision features, on standard and phase-matched PIE test.
> - **§25** repeats the whole frozen analysis (PIE test and JAAD) with a second model family, **InternVL3-2B and InternVL3-8B**, step by step, with both Qwen models alongside, plus a four-model table.
>
> Every 3B number in §0–§14 comes from `analysis_test.md` / `analysis_test.json` (test) or `analysis_val.md` / `analysis_val.json` (validation). Every 7B number in §19–§20 and every InternVL number in §25 comes from the files listed at the top of those sections. Brackets `[a, b]` are 95% clip-cluster confidence intervals.

---

## Contents

0. [The short version](#0-the-short-version)
1. [The question, in plain words](#1-the-question-in-plain-words)
2. [Vocabulary](#2-vocabulary)
3. [Data](#3-data)
4. [The five cues](#4-the-five-cues)
5. [The seven setups we compare](#5-the-seven-setups-we-compare)
6. [Validation vs test: which results count](#6-validation-vs-test-which-results-count)
7. [Test results, step by step](#7-test-results-step-by-step)
8. [What changed between validation and test, and why](#8-what-changed-between-validation-and-test-and-why)
9. [What the results imply](#9-what-the-results-imply)
10. [Limitations](#10-limitations)
11. [What we still do not know](#11-what-we-still-do-not-know)
12. [Technical health of every run](#12-technical-health-of-every-run)
13. [What we are running next](#13-what-we-are-running-next)
14. [Where everything lives](#14-where-everything-lives)
15. [Pre-registered replication: does calibrating perception close the gap? (Phase 2a)](#15-pre-registered-replication-cross-fitted-train-does-calibrating-perception-close-the-gap-phase-2a)
16. [Local diagnostics on frozen test scores (Phase 2b)](#16-local-diagnostics-on-frozen-test-scores-phase-2b-steps-13)
17. [External replication (JAAD, strict transfer)](#17-external-replication-jaad-strict-transfer)
18. [Same-scene target switch and walking correction](#18-same-scene-target-switch-and-walking-correction-pie-test)
19. [Second VLM: Qwen2.5-VL-7B on PIE test, step by step](#19-second-vlm-qwen25-vl-7b-on-pie-test-step-by-step)
20. [Second VLM: Qwen2.5-VL-7B on JAAD (strict transfer)](#20-second-vlm-qwen25-vl-7b-on-jaad-strict-transfer)
21. [Probe study](#21-probe-study-is-the-cue-information-inside-qwen-3b-and-does-reading-it-out-help)
22. [Walking-evidence pilot (Stages 0–4c)](#22-walking-evidence-pilot-does-supplying-annotated-walking-evidence-help-the-direct-crossing-prompt-stages-04b)
23. [Soft-cue route (SCR)](#23-soft-cue-route-scr-read-the-cue-scores-with-a-fitted-reader-not-through-sentences)
24. [Window-timing audit (exploratory)](#24-window-timing-audit-a-box-only-sequence-model-on-standard-and-phase-matched-pie-test-exploratory)
25. [Second model family: InternVL3-2B and InternVL3-8B](#25-second-model-family-internvl3-2b-and-internvl3-8b-on-pie-test-and-jaad-step-by-step)

---

## 0. The short version

1. **The task.** From 16 frames of dash-cam video (about half a second), predict whether a pedestrian will cross the road in front of the car.

2. **The question.** When a vision-language model (VLM) gets this wrong, is it because it **cannot see** the important things (is the person walking? is there a traffic light?), or because it **cannot use** them to make a prediction?

3. **The method.** We force the model to do the task in two separate steps:
   - **seeing:** it answers five simple yes/no questions about the scene;
   - **predicting:** it is *told* five cue values in a sentence and predicts crossing.

   We then feed the predicting step either the **true** cue values (from human annotations) or the model's **own perceived** values, and compare.

4. **Main result, confirmed on unseen test data.**

   | | AUC |
   |---|---|
   | The VLM given **true** cues (R2) | **0.680** |
   | The same VLM given **its own perceived** cues (R4) | **0.577** |
   | **Difference: our pre-registered primary result, P1** | **+0.103 [+0.03, +0.18]** |

   - **The whole interval is above zero:** errors in *seeing* the cues really cost prediction accuracy.
   - **A plain statistical model shows the same thing:** true cues 0.777 against perceived cues 0.614, a difference of **+0.163 [+0.07, +0.25]**.

5. **Smaller than on validation.** On validation, P1 was +0.244. On test it is about 40% of that. The direction holds; the size shrank. Test is the number to quote (§6).

6. **New on test: the model also loses some accuracy in going from correct cues to a prediction.**
   - A simple supervised model given the true cues scores 0.777. The VLM given the same cues scores 0.694, a gap of **+0.083 [+0.02, +0.15]**.
   - On validation the gap was the same size (+0.076), but it could not be told apart from zero. On test, with three times more data, it can.

7. **Verdict under the pre-registered rules: row C, both limited.** Seeing errors cost accuracy, and there is also a smaller cost in going from cues to a prediction. Validation had given row A (seeing only). The change comes from the second gap becoming statistically clear, not from its size changing.
   - **Seeing is still the bigger cost:** +0.103 against +0.083 for the VLM, and +0.163 for the supervised model.

8. **What goes wrong in seeing.** The model *ranks* cues reasonably (AUC 0.66–0.88), but its yes/no answers are badly placed:
   - it says "walking" for 67% of pedestrians, against 31% true;
   - it almost never says "looking at the car" (4% against 26%);
   - it says "at an intersection" 95% of the time, against 75%;
   - at signal-controlled crossings, it misses the signal 37% of the time.

   **Walking and traffic control are the two errors that cost most.**

9. **Asking the VLM directly beat the two-step route on test.**
   - **The numbers:** end-to-end (R0) scored **0.757**, against 0.577 for the model working from its own cues (R4 − R0 = −0.181 [−0.27, −0.06]).
   - **Part of the reason:** much of R0's strength comes from the car's speed, which is in the prompt. Without speed, end-to-end scores 0.602.

10. **What it implies.** For this model, *"describe the scene, then decide"* is useful for **diagnosis**, because it shows exactly which perceptions fail. It does **not** improve accuracy over asking directly. The main lever is better perception, especially of motion and traffic control, plus calibrated yes/no thresholds. There is a smaller second lever in how the model uses cues. Whether this holds for other models was tested next: Qwen2.5-VL-7B (item 11) and InternVL3-2B / -8B (item 16).

11. **Second VLM done: the larger Qwen2.5-VL-7B, same frozen pipeline (§19, §20).**

    | PIE test | 3B | 7B |
    |---|---|---|
    | R2, VLM + true cues | 0.680 | **0.782** |
    | R4, VLM + own perceived cues | 0.577 | **0.742** |
    | **P1 = R2 − R4** | +0.103 [+0.03, +0.18] | **+0.041 [−0.03, +0.10]** |
    | S1 = R1 − R3 (supervised) | +0.163 [+0.07, +0.25] | +0.091 [+0.03, +0.15] |
    | Gap R1 − R2 (speed off) | +0.083 [+0.02, +0.15] | +0.071 [+0.00, +0.14] |
    | Outcome row | **C** | **B** |

    - **The 7B model uses its own cues much better.** Its R4 rises from 0.577 to 0.742, and P1 shrinks to +0.04 with a CI that includes 0.
    - **Its perceived cues still lose information.** S1 stays clearly above 0 (+0.091), and the cost is again mostly walking.
    - **The cue-use gap remains**, at about the same size as for 3B (+0.071 against +0.083).
    - **Its yes/no answers are placed even worse for scene cues.** It says "crosswalk" for 3% of tracks (true 76%) and "signal" for 9% (true 75%), although it ranks both very well (AUC 0.91 and 0.93).
    - **On JAAD (§20)**, P1 is again not clear (+0.046 [−0.06, +0.15]). S1 is +0.12 [+0.01, +0.22] but does not survive the Holm correction. The 7B model reads the 2-level control sentence in the wrong direction.
    - **The two models land in different outcome rows** (3B row C, 7B row B). The frozen rules give no mechanical test for row E, so we report the difference and do not assign row E.

12. **Probe study on 3B (§21): the cue information is inside the model, but the yes/no answer doesn't surface it, and the frozen pipelines can't use the probe's cues.**
    - **Probes beat the native answer.** Linear probes on Qwen-3B's hidden states rank every cue clearly better than its own yes/no answer on PIE test. Walking 0.862 against 0.771, signal 0.938 against 0.841, crosswalk 0.949 against 0.882 (Holm p 0.0015 each).
    - **Walking is encoded but not surfaced.** The probes are also well calibrated.
    - **Through the frozen supervised reader, the gain for crossing is small and not clear** (R3-probe − R3(a) = +0.042 [−0.03, +0.11]). A reader fitted to the probe *probabilities* gains +0.061 [+0.03, +0.11] over the same reader on native probabilities.
    - **On JAAD: no transfer.** The probe's crosswalk answer collapses (yes 12% against 63% true).
    - **In the VLM's own text route, probe cues make things worse** (P1 = R4-probe − R4(a) = −0.082 [−0.13, −0.01], speed on). The binary probe walking cue calls only 37% of crossers "walking". H3 is not supported: **better cue perception without a clear crossing gain**.

13. **Walking-evidence pilot on 3B (§22): giving the direct crossing prompt the annotated walking label as one sentence helps; moving the box tokens' hidden states along a learned walking direction does nothing.**
    - **The activation write is inert** (median |Δs| 0.0009, 0.2% of the sentence's effect), so Stage 3 ran text only.
    - **The track's own label as a sentence raises crossing AUC from 0.572 to 0.665** on PIE train + val (1,082 tracks): T1 − C0 = +0.092 [+0.057, +0.131], Holm p 0.001. A label taken from another track in the same clip gives nothing: T1 − TS = +0.105 [+0.062, +0.146], Holm p 0.001. Pre-registered decision: **use text**.
    - **The sentence moves the score by about the same amount for every kind of track** (median +0.40 to +0.45 in all four walking × crossing cells). The gain comes from the information the label carries. The annotated walking label on its own ranks crossing at 0.680, slightly above T1 (descriptive).
    - **But the VLM adds nothing beyond the label, and predicted walking gives much less (Stage 4a, CPU only).** The claim is "the direct answer responds correctly to a walking statement", not "the VLM combines walking with what it sees". C0's own crossing signal is itself a walking signal: inside walkers and inside non-walkers it ranks crossing at chance (0.53, 0.45). Picking the sentence with a *predicted* walking label gains +0.007 to +0.036 over C0. With the refit hidden-state probe the gain is +0.025 [−0.006, +0.053], not clear. The gain rises with walking-estimate quality (slope 0.22 AUC per AUC), but that line is anchored by the annotation point.
    - **How good would walking need to be? (Stage 4b, simulation.)** Flipping the annotated labels at random, with small pedestrians flipped twice as often, gives a gain of about +0.044 at walking AUC 0.80, +0.056 at 0.85 and +0.070 at 0.90. The gain reaches δ = 0.03 at walking AUC 0.75. The real estimators sit inside the simulated band on train + val. **On PIE test (Stage 4c)** the probe's sentence gives no gain: −0.001 [−0.046, +0.047] at binary walking AUC 0.752, where the simulation predicted about +0.03. The annotated label gives +0.078 [+0.045, +0.116] on test.
    - **Scope:** PIE train + val, no test, no JAAD.

14. **Soft-cue route on 3B (§23): reading the cue scores with a fitted reader, instead of through yes/no sentences, repairs the cue route on PIE, but nowhere else.**
    - **On PIE test, a logistic reader on the probe's continuous cue scores reaches 0.762**, against 0.602 for asking directly without speed (+0.160 [+0.057, +0.258]). It closes 91% of the gap from the frozen cue reader R3(a) to true cues.
    - **Pre-registered H1 holds** within track-position bins (+0.222 [+0.094, +0.308], Holm p 0.0015). But that bin control failed its own sanity check: geometry did not drop under it (SC-02). So the gain is **not yet shown to survive the phase artefact**. A phase-matched re-run has been done and is held at a data check (§23.4).
    - **It does not replicate on 7B** (H2, H3 fail; the 7B reader could only be fitted on val) **or transfer to JAAD** (H4 fails; the PIE-fitted probe's crosswalk breaks there).
    - **Geometry stays ahead.** Even box-only geometry without speed beats the soft-cue reader by about 0.10 on PIE.

15. **Window-timing audit (§24, exploratory): PIE's high box-only scores are mostly a window-sampling artefact, and vision features are what survives the control.**
    - **A box-only sequence model with no vision and no ego speed reaches 0.935 on standard PIE test, but 0.571 once non-crossers' windows are matched to the crossers' track phase.**
    - **Models with Qwen-3B vision features keep 0.71–0.79 on the phase-matched set.** Box + vision beats box only there by +0.156 [+0.098, +0.217]; on standard test the order is reversed.
    - **Caveats:** the phase-matched windows come from the SCR follow-up held at SC-06; this comparison was not pre-registered as a primary test; the box sequence partly carries ego motion (CG-05), though timing explains more than speed does.

16. **Second model family: InternVL3-2B and InternVL3-8B, same frozen pipeline (§25).**

    | PIE test | Qwen-3B | Qwen-7B | InternVL-2B | InternVL-8B |
    |---|---|---|---|---|
    | R2, VLM + true cues | 0.680 | 0.782 | 0.734 | 0.768 |
    | R4, VLM + own perceived cues | 0.577 | 0.742 | 0.572 | **0.775** |
    | **P1 = R2 − R4** | +0.103 [+0.03, +0.18] | +0.041 [−0.03, +0.10] | **+0.162 [+0.10, +0.24]** | **−0.007 [−0.06, +0.05]** |
    | S1 = R1 − R3 (supervised) | +0.163 [+0.07, +0.25] | +0.091 [+0.03, +0.15] | **+0.163 [+0.12, +0.20]** | **+0.168 [+0.13, +0.20]** |
    | Gap R1 − R2 (speed off) | +0.083 [+0.02, +0.15] | +0.071 [+0.00, +0.14] | +0.105 [+0.04, +0.17] | +0.158 [+0.08, +0.24] |
    | R0 C1, asking directly | 0.757 | 0.777 | **0.369** | **0.483** |
    | Outcome row, PIE test / JAAD | C / none | B / B | **C / none** | **B / B** |

    - **The perceived cues lose clear information in all four models** (S1 +0.09 to +0.17), and **walking is the costliest perceived cue every time** (swap gain +0.17 for both InternVL models, +0.11 for Qwen).
    - **The outcome rows split by size, not by family:** the smaller models give row C on PIE and none on JAAD; the larger ones give row B on both.
    - **InternVL cannot answer the crossing question directly** (R0 C1 0.37 and 0.48), so for InternVL the two-step route helps a lot (R4 − R0 +0.20 and +0.29), the reverse of Qwen.
    - **The 8B is the best perceiver of the four** (scene cues AUC 0.94–0.95, yes-rates close to the truth), and its own two-step answer loses nothing with its perceived cues (P1 −0.007), although a supervised reader on the same cues still loses +0.168.
    - **"Looking means crossing" appears in three of the four models**, most strongly in the 8B (+1.77 log-odds; data −0.015).
    - **A correct walking sentence helps the direct answer in both InternVL models** (T1 − C0 +0.159 and +0.110, Holm p 0.001), as in Qwen-3B.
    - **On JAAD no model shows a perception cost that survives Holm correction.**

---

## 1. The question, in plain words

Think of a human driver approaching a pedestrian at the kerb. To guess whether they will step out, the driver does two things:

1. **Sees** things: *Is the person walking or standing? Looking at me? Is there a zebra crossing? A traffic light? An intersection?*
2. **Judges** from those observations: *walking + at a zebra crossing + no traffic light → probably crossing.*

A VLM asked "Will this pedestrian cross?" does both steps internally, and we can't see which step fails. So we **force the two steps apart**:

```
            ┌───────────── SEEING ─────────────┐     ┌──────── JUDGING ────────┐
  video ──► │ "Is the pedestrian walking?" yes │ ──► │ "Given: walking, at a   │ ──► will cross?
            │ "Is there a traffic signal?" no  │     │  crosswalk, no signal…  │
            │  … (5 questions)                 │     │  will they cross?"      │
            └──────────────────────────────────┘     └─────────────────────────┘
                     (perceived cues)                     (cue-conditioned prediction)
```

Then we swap pieces:

- **Give the judging step the true cues** (from human annotations). If it now predicts well, *judging is fine*.
- **Give it the model's own perceived cues.** If it now predicts badly, *seeing is the problem*.
- **Give both kinds of cues to a simple statistical model** (logistic regression) trained on the training data. That separates "the VLM is bad at judging" from "the perceived cues are bad".

> **Important wording.** When we say the VLM "judges" or "predicts from cues", we mean exactly one thing: it maps five stated cue values to a yes/no crossing answer. We call this **cue-conditioned prediction**. It is *not* a test of general reasoning ability.

---

## 2. Vocabulary

| Term | Plain meaning |
|---|---|
| **Track** | One pedestrian in one stretch of video. Each track is one example. |
| **Clip** | One video file. A clip contains many tracks, and tracks in one clip share the road, the weather and the camera, so they are not independent. |
| **Label** | Whether the pedestrian actually crossed (from PIE's annotations). |
| **Score** | How strongly a model leans to "yes, will cross". For the VLM it is log P(Yes) − log P(No) for the answer token. Positive means it leans yes. |
| **AUC** | The chance that a randomly picked crosser gets a higher score than a randomly picked non-crosser. 0.5 = coin flip, 0.7 = useful, 0.9 = very good, 1.0 = perfect. It measures only *ordering*, not where the yes/no line is drawn. |
| **95% CI** (numbers in brackets) | The range the true value plausibly lies in. If a difference's whole CI is above 0, we treat the difference as real. |
| **Clip-cluster bootstrap** | How we compute CIs. We resample whole *clips*, not single tracks, 2,000 times and recompute. This is stricter than resampling tracks, because tracks in one clip are alike. |
| **Paired difference** | A − B computed on the *same* resampled clips each time, so the shared noise cancels. All our "gap" numbers are paired. |
| **True cues** ("oracle cues") | Cue values taken from PIE's human annotations. |
| **Perceived cues** | Cue values the VLM read off the video itself. |
| **Geometry (G)** | A simple model using only the pedestrian's bounding box: where it is, how big, and how it moves. No semantics. |
| **U30** | The **hard subset**: the 30% of tracks where geometry is *least sure*. Its cut-off was fixed on validation and is applied unchanged to test. It is chosen **without looking at labels**, so it is fair to use for claims. |
| **U70** | The other 70%, the "easy" tracks for geometry. |
| **H / E** | Older hard and easy subsets defined *using labels* (where geometry was wrong or right). Only for description, never for claims. |
| **Apparent scale** | How big the pedestrian looks: the box height in pixels. Small is under 90 px, mid is 90–132 px, large is over 132 px. The cut-offs were frozen on validation. |
| **Brier score** | The average squared error of a probability, from 0 (perfect) up. It punishes over-confidence and wrong base rates. |
| **Yes-rate vs prevalence** | How often the model says "yes" against how often the answer really is yes. A big difference means the model's yes/no line is in the wrong place, even if its AUC is fine. |
| **Pre-registration / freeze** | Before touching the test set, we wrote down and git-committed exactly what we would compute and how we would interpret it (`prereg.md`, commit `48b16c8`). That rules out moving the goalposts after seeing test results. |
| **Deviation (Dxx)** | Any change from the original plan, logged with its reason in `../deviations.md` (now D14–D29). |
| **Outcome row** | A letter (A–G) that the frozen rules assign from the CIs, with no judgement involved (§7.13). |

---

## 3. Data

### 3.1 Splits

| Split | PIE sets | Tracks | Crossers | Clips | Used for |
|---|---|---|---|---|---|
| Train | set01, set02, set04 | 843 | 227 (27%) | — | Training the simple supervised models (G, R1) |
| Validation | set05, set06 | 239 | 53 (22%) | 11 | Development: choosing views, building the analysis |
| **Test** | set03 | **694** | **197 (28%)** | **19** | **Final confirmation.** Run once with the frozen code |

The test set is **about three times larger** than validation, with nearly twice as many clips. Its CIs are therefore much narrower. That matters for §8.

### 3.2 What one example looks like
- **Observation:** 16 consecutive frames of video around the pedestrian.
- **Timing:** the last observed frame is 30–60 frames (1–2 seconds) before the crossing moment or the matching "non-crossing" moment.
- **Images:** frames are resized to 672 px wide. The target pedestrian is marked with a red box.

### 3.3 Data checks (all passed, on train, validation and test)

| Check | Result on test |
|---|---|
| Our annotation parser vs PIE's official parser | 0 mismatches (frames, boxes, crossing labels, intention, speed) |
| Our examples vs the official benchmark generator | 694 in common, 0 mismatches |
| Same clip in two splits | None |
| Frames needed vs frames written | 8,926 / 8,926 |
| Cue boxes vs XML boxes | Exact match (0 px difference) |
| Missing cue values | 0 |
| Person and scene crops | 694 / 694 tracks, 0 failures |

These are the **only** checks allowed to stop the study. We set no stopping rule based on results, so a disappointing number can't end the study early or be quietly dropped.

---

## 4. The five cues

| Cue | Question asked of the VLM | How the true value comes from PIE | Val prevalence | **Test prevalence** |
|---|---|---|---|---|
| **walking** | Is the pedestrian walking? | `action` = walking | 32% | **31%** |
| **looking** | Is the pedestrian looking toward the vehicle? | `look` attribute | 18% | **26%** |
| **crosswalk** | Is there a marked crosswalk? | `signalized` ∈ {C, CS} (D15) | 64% | **76%** |
| **signal** | Is there a traffic signal or stop control? | `signalized` ∈ {S, CS} (D16) | 63% | **75%** |
| **intersection** | Is the pedestrian at an intersection? | `intersection` ≠ midblock | 68% | **75%** |

**Three facts about the cues that matter later:**

1. **Crosswalk and signal almost always occur together.** For *prediction* they are merged into one three-level cue, **crossing control** (D18):

   | Level | Meaning | Val tracks (cross %) | **Test tracks (cross %)** |
   |---|---|---|---|
   | 0 | none | 83 (7%) | **168 (10%)** |
   | 1 | marked crossing only, no signal | 5 (40%) | **6 (67%)** *(not supported, n = 6; §16)* |
   | 2 | signal or stop controlled | 151 (30%) | **520 (34%)** |

   For the *perceived* version, a fixed rule decides the level: level 2 if the model thinks there is a signal (probability > 0.5), else level 1 if it thinks there is a crosswalk, else level 0.

2. **"Looking" runs against intuition in PIE.** People who cross look at the car *slightly less* often than those who don't. Looking on its own scores AUC 0.45 on both validation and test, below chance. The intuitive belief "looking means about to cross" is wrong for this dataset.

3. **PIE's `designated` attribute is missing from every annotation file.** Crosswalk and signal are read from the `signalized` attribute instead (D15, D16).

How well each true cue predicts crossing on its own (univariate AUC):

| Cue | Val | Test |
|---|---|---|
| walking | 0.70 | 0.69 |
| crosswalk | 0.66 | 0.61 |
| signal | 0.64 | 0.60 |
| intersection | 0.64 | 0.62 |
| looking | 0.45 | 0.45 |

**The test set has more controlled crossings** (75% against 63%), and its crossing rate is a little higher (28% against 22%). The cues carry similar information in both splits.

---

## 5. The seven setups we compare

| ID | Who predicts crossing | Gets as input | What it isolates |
|---|---|---|---|
| **G** | Logistic regression (trained on train) | Only box geometry: 10 numbers | How far you get without any semantics |
| **R0** | The VLM, directly | The video. **C1** = with vehicle speed in the prompt; **C2** = without | End-to-end performance, both steps at once |
| **R1** | Logistic regression (trained on train) | The **true** cues | How much the cues *can* tell you: the **supervised oracle-cue reference** |
| **R1-full** | Logistic regression | True cues + geometry | The best realistic combination |
| **R2** | The VLM | The **true** cues written as sentences | How well the VLM *uses* correct cues |
| **R3** | The same frozen R1 model | The VLM's **perceived** cues | How much information survives the VLM's seeing step, judged by a fixed, fair predictor |
| **R4** | The VLM | Its **own perceived** cues written as sentences | The full cue-mediated pipeline: the VLM sees, then judges its own observations |

**The key comparisons:**

| Comparison | Name in this study | Question it answers |
|---|---|---|
| **R2 − R4** | **P1, the primary endpoint** | Same VLM, same prompt; only the cue *values* change from true to perceived. How much does imperfect seeing cost? |
| **R1 − R3** | **S1, supporting** | The same question, with the judging done by a fixed model that cannot have VLM quirks |
| R1 − R2 | Oracle-to-VLM gap | With correct cues, how much worse is the VLM than a supervised model at turning cues into a prediction? |
| R4 − R0 | Cue-mediated gain | Does forcing the VLM through cues help or hurt, compared with asking directly? |
| R2 − R0 | — | How would the cue route compare with asking directly if seeing were perfect? |
| X + G − G | Incremental AUC | Does X add anything on top of geometry? |

**How the VLM is run (identical for every setup and both splits):**
- **Answer orders:** each question is asked twice, with the options in both orders ("Yes/No" and "No/Yes"), and the scores are averaged. This cancels any bias toward the first option.
- **Precision:** 16-bit, except the last layer, which runs in 32-bit so that scores are not rounded into ties (D14).
- **Views:** each cue is asked about in two of three views: the **full frame**, a **person crop** (2× the pedestrian box) and a **scene crop** (6× the box). The best view per cue was chosen on validation and frozen:

  | Cue | Frozen view |
  |---|---|
  | walking | person crop |
  | looking | person crop |
  | crosswalk | full frame |
  | signal | scene crop |
  | intersection | full frame |

---

## 6. Validation vs test: which results count

We have **two complete sets of results**, and they play different roles.

| | Validation | Test |
|---|---|---|
| Size | 239 tracks, 11 clips | 694 tracks, 19 clips |
| Was it used to make choices? | **Yes.** Views, the control rule, the hard-subset cut-off, combiners and the analysis code were all designed while looking at it | **No.** Nothing was chosen or tuned on it. It was run once with frozen code |
| Role | Exploratory: where hypotheses came from | **Confirmatory: the numbers to quote** |

**Why the difference matters:** when you make choices while looking at some data, results on that data tend to look better than they really are. Choices that happen to suit that data get picked. The test set is protected from this. So:

- **If validation and test agree in direction,** the finding is real.
- **If they differ in size,** trust the test number.
- **If something shows up on validation but not on test,** treat it as not established.

**In short:** §7 reports test numbers, with validation alongside for comparison. §8 explains the differences.

---

## 7. Test results, step by step

All numbers in this section are on **test: 694 tracks, 197 crossers, 19 clips**, unless marked "val". Brackets are 95% clip-cluster CIs.

### 7.1 Step 1: How far does geometry alone get?

| | All tracks | U30 (hard) | U70 (easy) |
|---|---|---|---|
| G, geometry, **test** | **0.931** [0.90, 0.96] | **0.782** [0.69, 0.85] | 0.950 [0.92, 0.97] |
| G, geometry, val | 0.910 | 0.494 | 0.944 |

**What it shows:**
- **Geometry alone is excellent on test (0.93).** Where the pedestrian is in the image and how their box moves already tells you most of the answer.
- **The "hard" subset is much less hard on test.** On validation, geometry was at coin-flip on U30 (0.49), which is how U30 was meant to work. On test, with the same frozen cut-off, geometry still scores 0.78 there.

**What it means:**
- U30 still picks out tracks where geometry is *less* reliable (0.78 against 0.95 on the rest), so it remains a fair "harder" subset.
- But on test it is no longer the place where geometry knows nothing. **Comparisons on U30 are less dramatic on test than they were on validation**, and §7 keeps that in mind. The frozen cut-off was tuned to validation's geometry scores and doesn't carry over exactly.

### 7.2 Step 2: Are the cues worth having?

| | Test, all | Test, U30 | Test, U70 | Val, all |
|---|---|---|---|---|
| **R1**, true cues only (logistic) | **0.777** [0.72, 0.83] | 0.834 [0.75, 0.92] | 0.778 | 0.804 |
| R1-GBT, true cues, boosted trees | 0.754 [0.69, 0.82] | 0.791 | 0.758 | 0.816 |
| R1-text, simple model on the *sentence version*, no speed | 0.760 [0.70, 0.81] | 0.807 | 0.760 | 0.814 |
| R1-text, *with* speed sentence | 0.895 [0.84, 0.93] | 0.860 | 0.907 | 0.886 |
| **R1-full**, true cues + geometry | **0.952** [0.92, 0.97] | **0.892** [0.82, 0.96] | 0.964 | 0.937 |

**What it shows:**
- **True cues alone give 0.78 on test,** close to validation (0.80). On the harder subset they do even better (0.83).
- **Writing cues as sentences loses almost nothing** (0.760 against 0.777). Giving the VLM the cues as text is therefore a fair channel.
- **Vehicle speed is very informative.** Adding the speed sentence lifts the simple text model from 0.76 to 0.90. Remember this for §7.3 and §7.11.
- **True cues add to geometry:** 0.931 → 0.952 overall, and 0.782 → 0.892 on U30.

**What it means:**
- The five cues carry real, useful information, and some of it is information geometry lacks.
- A predictor that *saw the cues correctly* should do clearly better than chance, especially where geometry is unsure.

### 7.3 Step 3: Can the VLM *use* correct cues? (R2)

| | Test, all | Test, U30 | Test, U70 | Val, all |
|---|---|---|---|---|
| **R2**, VLM + true cues, speed sentence included | **0.680** [0.60, 0.77] | 0.730 [0.59, 0.89] | 0.677 | 0.761 |
| R2, VLM + true cues, no speed | 0.694 [0.63, 0.76] | 0.733 | 0.678 | 0.728 |
| **Oracle-to-VLM gap**, R1 − R2 (no speed) | **+0.083 [+0.02, +0.15]** | +0.102 [+0.04, +0.17] | +0.100 [+0.03, +0.17] | +0.076 [−0.04, +0.19] |

**What it shows:**
- **With correct cues the VLM reaches 0.68–0.69 on test,** clearly better than chance but below the supervised reference (0.78).
- **The gap to the supervised model is +0.083, and its whole CI is above zero.** On validation the gap was almost the same size (+0.076), but its CI included zero, because validation is small.
- **The VLM ignores the speed sentence in this setup.** With speed 0.680, without 0.694. Yet speed lifts the simple text model from 0.76 to 0.90 (§7.2). The VLM is told the car's speed and does not use it when predicting from cue sentences.
- **On U30 the VLM with true cues (0.73) is below geometry (0.78).** On validation it was the best predictor on U30 (0.86 against 0.49). That validation highlight does **not** carry over.

**What it means:**
- **The VLM's cue-conditioned prediction is decent but imperfect.** It turns correct cue values into a prediction less well than a simple model trained on the dataset. §7.10 shows why: some of its built-in assumptions about cues are wrong for PIE.
- **This cost is real but moderate,** about 0.08 AUC.

### 7.4 Step 4: How well does the VLM *see* each cue?

Perception AUC against the human annotation, with the frozen view per cue:

| Cue | View | AUC test | AUC val | Says yes (test) | Truly yes (test) | Brier (test) | Brier if you guessed the base rate |
|---|---|---|---|---|---|---|---|
| walking | person crop | **0.771** [0.72, 0.82] | 0.803 | **67%** | 31% | 0.248 | 0.215 |
| looking | person crop | **0.660** [0.60, 0.71] | 0.703 | **4%** | 26% | 0.196 | 0.190 |
| crosswalk | full frame | **0.882** [0.82, 0.93] | 0.801 | 79% | 76% | 0.146 | 0.185 |
| signal | scene crop | **0.841** [0.80, 0.89] | 0.847 | **50%** | 75% | 0.222 | 0.188 |
| intersection | full frame | **0.835** [0.77, 0.89] | 0.850 | **95%** | 75% | 0.151 | 0.187 |

**Ranking vs calibration, the key distinction:**
- **Ranking is decent.** For every cue, the model's score puts true-yes cases above true-no cases 66–88% of the time, much as on validation.
- **Calibration is poor.** The model's yes/no line is in the wrong place:
  - **walking is over-called:** "walking" for 67% of pedestrians, against 31% true. That is more than double, the same as on validation (69% against 32%);
  - **looking is almost never called:** 4% against 26%;
  - **signal is under-called:** 50% against 75%;
  - **intersection is over-called:** 95% against 75%. Nearly every scene is called an intersection, so this answer carries almost no information.
- **For walking, looking and signal, the model's probabilities are worse than just guessing the base rate** (Brier above the base-rate Brier).

**Views on test** (diagnostic; the views stay frozen):

| Cue | Full frame | Person crop | Scene crop | Frozen view |
|---|---|---|---|---|
| walking | 0.704 | **0.771** | — | person ✅ |
| looking | 0.537 | **0.660** | — | person ✅ |
| crosswalk | **0.882** | — | 0.830 | full ✅ |
| signal | 0.750 | — | **0.841** | scene ✅ |
| intersection | 0.835 | — | **0.894** | full (scene would have been better on test) |

- **Person crops clearly help pedestrian cues,** as on validation: walking +0.07, looking +0.12. From the full frame alone, "looking" is near chance (0.54), and the model *never* says yes (0% yes-rate).
- **Four of the five frozen views were also best on test.** For intersection, the scene crop would have been better on test. We did not switch, because switching after seeing test data would break the freeze.

**Apparent scale:** perception is generally worse for small pedestrians (walking 0.68 small against 0.83 large; intersection 0.65 against 0.91).

### 7.5 Step 5: The traffic-control cue in detail

The perceived control level comes from the fixed rule (signal first, then crosswalk). Accuracy on test is **62%** (val 61%).

| True level ↓ / perceived → | 0 none | 1 marked only | 2 signal/stop | Total |
|---|---|---|---|---|
| 0 none | **96** | 49 | 23 | 168 |
| 1 marked only | 1 | **5** | 0 | 6 |
| 2 signal/stop | 19 | **174** | **327** | 520 |

**What it shows:**
- **At signal-controlled crossings, the model finds the signal 327 of 520 times (63%).**
  - 174 times (33%) it sees the crosswalk but misses the signal.
  - 19 times it sees neither.
  - On validation, 60 of 151 signals were missed (40%); on test it is 193 of 520 (37%). **The same failure, the same size.**
- **Where there is no control, it invents some 72 of 168 times (43%)**, mostly a crosswalk.

**What it means:**
- The model **systematically under-detects traffic signals and stop control**, and **over-detects crosswalks**.
- Because of how PIE behaves, this matters. Crossing rates are 10% with no control, 34% with a signal, and 67% at a marked crossing without a signal. So pushing a signal-controlled scene into "marked only" makes crossing look much more likely than it is. **[Not supported: rests on n = 6 marked-only test tracks; see §16.]**

### 7.6 Step 6: What happens when the model must use its *own* perceptions? (R3, R4)

| | Test, all | Test, U30 | Test, U70 | Val, all |
|---|---|---|---|---|
| R1, supervised, true cues (reference) | 0.777 | 0.834 | 0.778 | 0.804 |
| **R3**, same supervised model, **perceived** cues | **0.614** [0.54, 0.69] | 0.633 | 0.618 | 0.498 |
| R2, VLM, true cues (reference) | 0.680 | 0.730 | 0.677 | 0.761 |
| **R4**, VLM, **its own perceived** cues | **0.577** [0.50, 0.65] | 0.665 | 0.558 | 0.517 |
| R4, no speed | 0.585 [0.52, 0.66] | 0.671 | 0.565 | 0.509 |

**What it shows:**
- **Both predictors lose a lot when they get perceived cues instead of true ones.**
  - Supervised: 0.777 → 0.614.
  - VLM: 0.680 → 0.577. The R4 CI reaches down to 0.50, chance level.
- **On test the collapse is less total than on validation.** On validation both fell to chance (0.50 and 0.52). On test, some signal survives (0.61 and 0.58).
- **The puzzle from validation remains.** Each cue alone is perceived with AUC 0.66–0.88, yet the combination loses much of its value. The errors are *systematic* (walking over-called, signals missed, intersection nearly always "yes"), so they do not average out. They **stack up**.

### 7.7 Step 7: The main result (pre-registered estimands)

| Estimand | Test, all | Test, U30 | Test, U70 | Val, all |
|---|---|---|---|---|
| **P1, PRIMARY: R2 − R4** (VLM, true vs own perceived cues, speed on) | **+0.103 [+0.03, +0.18]** | +0.065 [−0.06, +0.21] | +0.119 [+0.05, +0.19] | +0.244 [+0.17, +0.33] |
| **S1, SUPPORTING: R1 − R3** (supervised, true vs perceived cues) | **+0.163 [+0.07, +0.25]** | +0.201 [+0.05, +0.36] | +0.160 [+0.06, +0.25] | +0.306 [+0.19, +0.41] |
| R2 − R4, no speed | +0.109 [+0.01, +0.21] | +0.062 [−0.08, +0.22] | +0.113 [+0.02, +0.21] | +0.219 |
| Oracle-to-VLM gap, R1 − R2 (no speed) | +0.083 [+0.02, +0.15] | +0.102 [+0.04, +0.17] | +0.100 [+0.03, +0.17] | +0.076 [−0.04, +0.19] |

**In plain words:**
- **The primary result replicates.** Swapping the model's own perceived cues for true cues improves its predictions by **+0.10 AUC**, and the whole CI is above zero.
- **Its size is less than half of validation's** (+0.24). §8 explains why. The test value is the one to quote.
- **The supervised check agrees:** +0.16. So the cost is in the *perceived cues themselves*, not in how the VLM reads text.
- **It holds without the speed sentence too** (+0.11).
- **On the hard subset (U30), P1 is not clearly above zero** (+0.065, CI includes 0). The supervised version S1 *is* clearly positive on U30 (+0.20). This partly reflects U30 being less hard on test (§7.1) and having only 208 tracks.
- **Comparing the two costs:**
  - seeing (P1) +0.10 against using cues (oracle-to-VLM gap) +0.08 for the VLM;
  - with the supervised predictor, seeing costs +0.16;
  - **seeing is the larger cost, but no longer three times larger, as it looked on validation.**

### 7.8 Step 8: Is the main result robust?

| Check | Test result | Val result | Verdict |
|---|---|---|---|
| Drop each clip in turn (19 clips) | P1 between **+0.079 and +0.130**; S1 between +0.127 and +0.179 | P1 +0.223 to +0.265 | **No single clip drives the result.** P1 stays positive whichever clip is removed |
| Does P1 differ between hard and easy tracks? (U30 − U70) | −0.053 [−0.16, +0.07] | −0.063 | No evidence of a difference |
| P1 by apparent scale: small / mid / large | **+0.173** [+0.01, +0.31] / +0.105 [+0.00, +0.21] / +0.047 [−0.04, +0.14] | +0.35 / +0.28 / +0.16 | The same ordering as validation. **The perception cost is largest for small, far-looking pedestrians** and fades for large, near ones |
| Numerical drift (D24): every score perturbed by the worst observed drift (0.028) | Worst change in P1: **0.018**; P1's CI lower bound: **+0.028** | 0.0069 against +0.171 | **Robust, but with a thin margin** (about 1.6×, against 25× on validation) |
| Speed sentence removed | P1 = +0.109 [+0.01, +0.21] | +0.219 | Holds |

**What it means:**
- **P1 is not an artefact** of one clip, of numerical noise or of the speed sentence.
- **The size pattern is the most consistent secondary finding.** In both splits, perception errors cost most for small pedestrians. This fits common sense: a person 60 px tall gives the model very few pixels to judge "walking" or "looking" from.

### 7.9 Step 9: *Which* perception errors cause the damage?

A diagnostic (D25), not part of the pre-registration. We take the supervised model R1 and swap **one cue at a time** between true and perceived.

| Input to R1 | Test AUC | Change | Val AUC |
|---|---|---|---|
| All true cues (= R1) | 0.777 | — | 0.804 |
| True, but **perceived walking** | 0.686 | **−0.091** | 0.717 |
| True, but **perceived control** | 0.708 | **−0.069** | 0.669 |
| True, but perceived looking | 0.781 | +0.004 | 0.811 |
| True, but perceived intersection | 0.780 | +0.003 | 0.798 |
| **All perceived (= R3)** | **0.614** | −0.163 | 0.498 |
| Perceived, but **true walking** | 0.727 | **+0.113** over R3 | 0.648 |
| Perceived, but **true control** | 0.684 | **+0.070** over R3 | 0.697 |
| Perceived, but true looking | 0.617 | +0.003 | 0.500 |
| Perceived, but true intersection | 0.627 | +0.013 | 0.542 |

**What it shows:**
- **Two cues do the damage on both splits: walking and traffic control.** Errors in looking and intersection cost almost nothing.
- **The order swapped between splits.**
  - On test, **walking** is the costlier error: fixing it alone recovers +0.11.
  - On validation, **control** was (+0.20). There are more signal-controlled scenes in test, but the signal-vs-marked distinction carries less weight in the R1 model on test data. **[Not supported: rests on n = 6 marked-only test tracks; see §16.]**
- **Why looking and intersection don't matter:** looking carries little weight in the predictor, and "intersection" has limited predictive value. So even though the model's "intersection" answers are nearly always "yes", little is lost.

### 7.10 Step 10: Does the VLM use each cue in the right direction? (cue-flip test)

For each track we change one cue in the text (for example "walking" to "standing") and measure how the VLM's score moves. Δs > 0 means the cue pushes the VLM toward "will cross". We compare this with the direction found in the training data.

| Cue | VLM shift, test (speed on / off) | VLM shift, val | Direction in data | Same direction? |
|---|---|---|---|---|
| walking | +0.43 / +0.78 | +0.43 / +0.79 | +0.30 | ✅ yes |
| looking | +0.12 / +0.33 | +0.11 / +0.32 | −0.02 | ❌ **no**: the VLM treats looking as a sign of crossing; in PIE it isn't |
| intersection | −0.01 / −0.15 | +0.00 / −0.13 | +0.13 | ❌ **no**: ignored with speed, the wrong sign without |
| control: marked vs none | +0.28 / +0.35 | +0.28 / +0.36 | +0.54 | ✅ yes, but too weak *(not supported, n = 6; §16)* |
| control: signal vs none | +0.29 / +0.29 | +0.28 / +0.31 | +0.21 | ✅ yes |
| control: signal vs marked | +0.01 / −0.06 | +0.01 / −0.05 | −0.33 | ❌ barely tells them apart *(not supported, n = 6; §16)* |

**What it shows:**
- **The VLM's cue-use pattern is almost identical on validation and test.** Every shift matches to about ±0.03. This is a stable property of the model, not of the data.
- **The VLM brings common-sense assumptions from its training text.** Most are right (walking → crossing; any control → crossing). Three don't fit PIE:
  - it thinks **looking** signals crossing;
  - it thinks **intersections** make crossing less likely, or doesn't care;
  - it barely separates **signal-controlled** from **marked-only** crossings. In PIE that difference matters a lot: 34% against 67% cross. **[Not supported: rests on n = 6 marked-only test tracks; see §16.]**

**What it means:** these mismatches explain the oracle-to-VLM gap of +0.08 (§7.3). The VLM uses cues roughly like a person with general road knowledge, not like a model fitted to PIE's specific statistics. A supervised model learns PIE's quirks; the VLM can't.

### 7.11 Step 11: Is going through cues better than asking directly?

| | Test, all | Test, U30 | Test, U70 | Val, all |
|---|---|---|---|---|
| **R0**, VLM end-to-end, **with speed** (C1) | **0.757** [0.66, 0.82] | 0.696 | 0.782 | 0.599 |
| R0, VLM end-to-end, **without speed** (C2) | 0.602 [0.52, 0.69] | 0.583 | 0.608 | 0.526 |
| R4, cue route with own perceptions, with speed | 0.577 | 0.665 | 0.558 | 0.517 |
| **Cue-mediated gain, R4 − R0** | **−0.181 [−0.27, −0.06]** | −0.031 [−0.21, +0.13] | −0.224 [−0.32, −0.10] | −0.082 [−0.22, +0.06] |
| R2 − R0 (if seeing were perfect) | −0.078 [−0.17, +0.05] | +0.034 [−0.16, +0.27] | −0.105 [−0.20, +0.01] | +0.162 [−0.04, +0.37] |
| R3 − R0 | −0.143 [−0.25, −0.01] | −0.062 | −0.164 | −0.101 |

**What it shows:**
- **On test, asking the VLM directly (0.757) clearly beats the cue route (0.577):** R4 − R0 = −0.18, with the whole CI below zero. On validation the difference was not clear (−0.08).
- **Even with perfect cues, the cue route would not beat asking directly on test** (R2 − R0 = −0.08, CI includes 0). On validation it looked like it might (+0.16, CI includes 0). That validation hint does **not** replicate.
- **Why is R0 so much stronger on test than on validation (0.757 against 0.599)?** Mostly the **speed sentence**.
  - With speed, end-to-end scores 0.757; without speed, 0.602, about the same as the cue route (0.58–0.59).
  - In the video prompt, the VLM *uses* the car's speed. In the cue-sentence prompt it ignores it (§7.3: R2 and R4 change by less than 0.015 when speed is removed).
  - Speed is genuinely predictive in PIE (it lifted the simple text model from 0.76 to 0.90, §7.2). On test the VLM exploits it in one setup but not the other.

**What it means:**
- **For this model, "describe, then decide" is not an accuracy win.** It is a diagnostic tool.
- **Part of the gap between R0 and R4 is about how speed is used,** not about perception. This is a descriptive observation; the C2-vs-R4 comparison was not pre-registered.

### 7.12 Step 12: What does each predictor add on top of geometry?

Each predictor's score is combined with geometry (two-input models, fitted on validation and frozen) and the AUC gain over geometry alone is measured.

| Added to geometry | Test, all | Test, U30 | Val, all | Val, U30 |
|---|---|---|---|---|
| **True cues** (R1-full − G) | **+0.021 [+0.01, +0.03]** | **+0.110 [+0.06, +0.19]** | +0.027 | +0.239 |
| VLM score from true cues (R2) | +0.014 [+0.00, +0.03] | +0.038 [−0.04, +0.14] | +0.029 | +0.291 |
| VLM score from its own perceived cues (R4) | +0.005 [+0.00, +0.01] | +0.024 [+0.00, +0.05] | +0.004 | +0.064 |
| Perceived cues, supervised (R3-full − G) | −0.005 [−0.02, +0.01] | −0.024 [−0.11, +0.05] | −0.022 | −0.057 |
| VLM end-to-end (R0) | −0.003 [−0.00, −0.00] | −0.018 [−0.05, +0.00] | +0.001 | +0.008 |

**What it shows:**
- **True cues add real value on top of geometry,** especially on the harder subset (+0.11 on test).
- **The VLM's own outputs add almost nothing on top of geometry.** At most +0.005 overall, whichever route.
- **Perceived cues add nothing.** End-to-end R0 is *slightly harmful* when combined with geometry on test.

**What it means:**
- **In a practical system that already tracks pedestrian boxes, this VLM, used in any of these ways, would not improve crossing prediction.** The information it gets right is information geometry already has.
- **Correct cues would help.** So the value is there to be had if perception were better.

### 7.13 Step 13: The verdict under the pre-registered rules

These rules were written and committed **before** the test set was opened. They decide the row from the CIs, with no judgement.

| Row | Meaning | Rule | Val | **Test** |
|---|---|---|---|---|
| A | Seeing-limited only | P1 lower bound > 0, **and** oracle-to-VLM gap lower bound ≤ 0 | ✅ | ✗ |
| B | Cue-use limited only | Oracle-to-VLM gap lower bound > 0, P1 not | ✗ | ✗ |
| **C** | **Both limited** | **P1 lower bound > 0 and oracle-to-VLM gap lower bound > 0** | ✗ | ✅ **this one** |
| D | Neither, and the cue route helps | Neither, and R4 − R0 lower bound > 0 | ✗ | ✗ |
| F | Cues too weak to matter | R1 < 0.60 | ✗ | ✗ (R1 = 0.78) |
| G | Every VLM route at chance | R0, R2 and R4 all with lower bound ≤ 0.5 | ✗ | ✗ (R0 lower bound 0.66, R2 0.60) |
| E | Depends on the model | Needs a second VLM | — | Not yet testable |

**The official result for Qwen2.5-VL-3B on PIE is row C.** Both imperfect seeing and imperfect cue use cost accuracy. Seeing is the larger of the two (P1 +0.10 and S1 +0.16, against +0.08).

**Why the row changed from A to C:**
- **On both splits, the oracle-to-VLM gap is about +0.08.** On validation (239 tracks) the CI was too wide to exclude zero; on test (694 tracks) it isn't.
- **This is the expected kind of change when a small study is followed by a larger one:** an effect that was "probably there but not shown" becomes "shown".
- **It is not a reversal.** Validation never showed the VLM was *as good as* the supervised model; it only couldn't show that it was worse.

---

## 8. What changed between validation and test, and why

| Quantity | Val | Test | Change |
|---|---|---|---|
| P1: R2 − R4 | +0.244 | +0.103 | **Smaller** |
| S1: R1 − R3 | +0.306 | +0.163 | **Smaller** |
| Oracle-to-VLM gap | +0.076 (not clear) | +0.083 (clear) | Same size, now clear |
| R2 (VLM, true cues) | 0.761 | 0.680 | Lower |
| R4 (VLM, own cues) | 0.517 | 0.577 | Higher |
| R3 (supervised, perceived cues) | 0.498 | 0.614 | Higher |
| R0 (end-to-end, speed) | 0.599 | 0.757 | Much higher |
| G on U30 | 0.494 | 0.782 | The hard subset is less hard |
| Outcome row | A | C | |

**Why P1 shrank.** Three things moved together.

1. **The VLM with true cues did worse on test** (0.761 → 0.680). Validation's R2 may have been flattered: the speed and no-speed prompt versions, and the way the speed sentence was phrased, were finalised while looking at validation.
2. **Perceived-cue routes did better on test** (R4 0.517 → 0.577; R3 0.498 → 0.614). Two reasons:
   - test has more controlled scenes (75% against 63%), and crosswalk perception happens to be better on test (0.88 against 0.80);
   - on validation, a few unlucky clips pushed R3 and R4 all the way to chance. With 19 clips instead of 11, that kind of bad luck averages out.
3. **Regression to the mean.** We built the study around validation, so validation's effect is likely to be on the high side. The test number is the honest estimate.

**What did *not* change:**
- **The direction of every main result.**
- **The two costly perception errors:** walking over-called, signals missed.
- **The model's cue-use pattern** (cue-flip shifts identical to ±0.03).
- **The size gradient:** the perception cost is largest for small pedestrians.

These are the findings you can rely on most.

**What did *not* replicate:**
- **"With true cues, the VLM is the best predictor on hard cases"** (val U30 0.86). On test it is 0.73, below geometry's 0.78.
- **"With perfect perception, the cue route would beat asking directly"** (val +0.16 overall, +0.39 on U30). On test: −0.08 overall, +0.03 on U30, neither clear.
- **"The seeing cost is about three times the cue-use cost."** On test it is closer to 1.2–2×.

---

## 9. What the results imply

### 9.1 About *why* this VLM fails at pedestrian intention
- **Mostly seeing, partly cue use.**
  - The largest, most consistent cost comes from perceiving cues wrongly: walking, traffic control and, for small pedestrians, everything.
  - A smaller, consistent cost comes from the VLM's built-in assumptions about what cues mean. These are general common sense, not PIE-specific statistics.
- **"VLMs can't reason about traffic" is too blunt.** Given correct cues the VLM predicts clearly above chance (0.68–0.69), with mostly sensible cue directions. Its problems are specific:
  - **Seeing:** miscalibrated yes/no answers; missed signals; motion over-called.
  - **Cue use:** looking treated as a crossing sign; signal and marked crossings barely told apart. **[Not supported: rests on n = 6 marked-only test tracks; see §16.]**
- **Ranking is better than calibration.** The model "knows" more than its yes/no answers show (perception AUC 0.66–0.88). Its yes/no line sits in the wrong place for walking, looking, signal and intersection.

### 9.2 About *what to fix*, in priority order
1. **Motion perception (walking)**, especially for small pedestrians. Over-called by more than 2× on both splits; fixing it alone recovers +0.11 AUC (supervised diagnostic, test).
2. **Traffic-control perception.** Signals are missed in 37–40% of controlled scenes; fixing control alone recovers +0.07 (test) to +0.20 (val).
3. **Calibrating the yes/no thresholds of the perception step.** A cheap lever: the information is partly there (good AUC) but thresholded wrongly. **Update (Phase 2a, §15): tested and ruled out.** Recalibration fixes the yes-rates but recovers almost none of P1 (closure +0.09 [−0.20, +0.34]).
4. **Dataset-specific cue use.** The VLM's assumptions about looking, intersections and signal vs marked crossings don't match PIE. This is where the +0.08 cue-use cost comes from. **[Not supported: rests on n = 6 marked-only test tracks; see §16.]**
5. **Low priority:** looking and intersection *perception*. Their errors cost almost nothing downstream.

Any of these fixes would be a **new study with its own pre-registration**. Testing a change on data that was used to design it would be unfair. None of them is part of this study.

### 9.3 About *building* cue-based driving systems with VLMs
- **A "first describe, then decide" pipeline with this VLM is worse than asking directly** on test (−0.18). Even with perfect cues it would not clearly beat asking directly.
- **Its value is diagnostic.** It shows *which* perception failed for *which* pedestrian, and the failures are consistent across splits. End-to-end prediction gives no such view.
- **How context such as vehicle speed is given to the model matters.** In the video prompt the VLM uses speed; in the cue-sentence prompt it ignores it. Pipelines that pass context as text should check that the model actually uses it.
- **Given box tracking, this VLM adds essentially nothing** in any of the routes tested.

### 9.4 About *evaluating* on PIE and similar benchmarks
- **Box geometry alone reaches 0.93 AUC on PIE test.** Overall AUC is dominated by tracks where box motion gives the answer. Always report a geometry-only baseline.
- **Report a phase-matched evaluation too.** A box-only sequence model with no speed scores 0.935 on standard PIE test and 0.571 on phase-matched windows (§24, exploratory). Standard-window AUCs mostly measure the sampling artefact.
- **Fix the hard-subset definition in a way that transfers.** Our validation-tuned U30 cut-off was far less "hard" on test (geometry 0.49 → 0.78). Future studies should define it by rank within each split, or check it transfers.
- **Validation-sized studies (about 240 tracks, 11 clips) overstate effects.** Here the primary effect shrank by 58% from validation to test. Clip-clustered CIs and a held-out test are essential.
- **Language-model assumptions can be confidently wrong for a dataset.** "Looking means crossing" is false in PIE, and the VLM believes it on both splits.

---

## 10. Limitations

1. **Two models from one family.** Qwen2.5-VL-3B and 7B share an architecture and training recipe. The 7B replication (§19) shows that the balance between seeing and cue use does shift with scale: P1 shrinks, while S1 and the cue-use gap remain. A second family with a different vision encoder (InternViT) and training recipe, InternVL3-2B and -8B, is now done (§25): S1 and the walking cost repeat, and the outcome rows split by size in the same way. The InternVL freeze addenda were written after the Qwen test results were known; they fix only views and combiners from PIE val. The 7B freeze uses the full-frame view for signal (3B: scene crop), chosen on 7B validation.
2. **One dataset.** PIE has its own quirks (looking runs backwards, geometry is very strong). The findings may differ on other datasets.
3. **Annotations are treated as truth.** Annotator mistakes count as "model perception errors". Crosswalk and signal come from a proxy attribute (D15, D16), because PIE's `designated` field is empty.
4. **Choices made on validation.** Views, the control rule, the combiners and the U30 cut-off were chosen on validation and frozen. One frozen view (intersection) turned out not to be the best on test, and U30 did not transfer well (§7.1). Both are reported, not fixed.
5. **The D24 safety margin is thin on test.** The worst observed numerical drift could move P1 by up to 0.018, against a CI lower bound of +0.028. P1 is robust under the frozen policy, but with less room than on validation. The drift itself only appears when the same item is re-scored inside one run; separate runs reproduce the scores exactly (§12).
6. **R0 on validation reuses the pilot's scores**, while R0 on test is scored fresh with the frozen settings. The R0V check confirms they match: r = 0.9996 over 239 tracks, max |Δs| 0.018, val AUC unchanged to within 0.001 (§13).
7. **One resolution.** All frames are 672 px wide (D23).
8. **Cue-conditioned prediction is not general reasoning.** R2 tests one narrow skill: mapping five stated cues to a crossing guess.
9. **The speed observation in §7.11 is descriptive.** Comparing C2 with R4 directly was not pre-registered.

---

## 11. What we still do not know

| Open question | How we will answer it |
|---|---|
| Is the row-C pattern specific to Qwen-3B? | Answered (§25): the smaller model of each family gives row C on PIE test (Qwen-3B, InternVL-2B) and the larger one row B (Qwen-7B, InternVL-8B). On JAAD: none for the smaller models, B for the larger ones |
| Why can't InternVL answer the crossing question directly (R0 C1 0.37–0.48)? | Descriptive only (§25.9); already seen on val and noted in the freeze addenda |
| Why does 7B rank scene cues well but almost never say yes? | Descriptive only (§19.4). Calibrating them would be a new pre-registered study |
| Why does 7B read the 2-level control sentence backwards on JAAD? | Descriptive only (§20.5). The 3-level sentence works (R2 0.740) |
| Does fresh R0 scoring reproduce the pilot's validation R0? | Yes: R0V, r = 0.9996, AUC within 0.001 (§13) |
| Would calibrating perception close most of the gap? | Future work, with its own pre-registration. **Not** part of this study |
| Why does the VLM use speed in video prompts but not in cue-sentence prompts? | Future work. Descriptive only so far |
| Can the cue route use the probe's better cue information? | Not through the frozen readers (§21.4). The soft-cue route (§23) does it on PIE: +0.160 over the direct prompt. Not on 7B or JAAD |
| Does the soft-cue gain survive true phase matching? | Phase-matched run done (§23.4); held at data check 3 (SC-06), awaiting the user's decision |
| Does vision help once window timing is controlled? | Exploratory yes (§24): box + vision beats box only by +0.156 on phase-matched windows. Not pre-registered for this comparison; uses the SC-06-held windows |
| Does supplying the annotated walking label, as text or as an activation write, help the direct prompt? | The activation write at the box tokens is inert (§22.3). The text route helps with the annotated label (+0.092, §22.4), much less with predicted walking (§22.5). Walking AUC about 0.85 would be needed for a clear gain in simulation (§22.6). On PIE test the probe's sentence gives no gain (§22.7) |
| Would a transferable hard-subset definition change the U30 conclusions? | Future work. Can only be decided *before* a new test |

---

## 12. Technical health of every run

### 12.1 Test runs (all passed every validity check)

| Run | Computes | Account | Jobs scored | NaN in final scores | Notes |
|---|---|---|---|---|---|
| **TC** | R2 + cue-flip variants | own | 16,656 / 16,656 | 0 | fp32 last layer; determinism 0 |
| **TD3a** | Perception, first third of tracks | second (D29) | 4,620 / 4,620 | 0 | 60 temporary NaN passes, all re-scored by the built-in retry |
| **TD3b** | Perception, second third | second (D29) | 4,620 / 4,620 | 0 | 24 temporary NaN passes, all re-scored |
| **TD3c** | Perception, last third | own | 4,640 / 4,640 | 0 | 29 temporary NaN passes, all re-scored |
| **TD5** | R4 | own | 2,776 / 2,776 | 0 | determinism 0 |
| **TR0** | R0 (C1, C2) | own | 2,776 / 2,776 | 0 | 16 temporary NaN passes, all re-scored |

- **Coverage:** together, TD3a/b/c cover all **694 tracks and 13,880 jobs**, with no duplicates, no overlap and nothing missing.
- **Two accounts (D29):** to finish faster, perception was split into thirds. Two thirds ran on a second Kaggle account, with the same code, job files and data checks; only the account differed.
- **Three run issues, all fixed:**
  - **TD3a's first attempt stopped before scoring.** A copy of the sample list made the notebook look for frames in the wrong folder. The copy was removed; no code changed.
  - **Two runs sat stuck in the Kaggle queue.** They were deleted and pushed again.
  - **One step needed file paths, not folders.** The analysis was given score *files* rather than folders, which is how the code reads them. No code changed.

### 12.2 Reproducibility (D24, D28)
- **Separate runs reproduce exactly.** A full repeat of the 4,780 validation perception passes on different GPUs matched the original **bit for bit** (largest difference 0).
- **Within-run rescoring drifts.** When a run's own check re-scores an item later in the same session, the score can differ by up to 0.007 (val) or 0.028 (test, part a).
- **DIAG shows this drift is not random noise in the model itself.**
  - It re-scored 80 items forward, then in reverse, then forward again, inside one session, under both old and new settings: **every difference was exactly 0**.
  - So the drift comes from the context in which the check re-runs an item, not from the forward pass.
- **The frozen policy** perturbs every score by the worst drift and checks whether P1 could flip. On test, P1 survives (worst change 0.018 against a lower bound of +0.028).

---

## 13. What we are running next

### 13.1 Status

| Step | Status |
|---|---|
| Stages A–D on validation | ✅ done |
| Stage F, freeze (commit `48b16c8`) | ✅ done |
| Test data build and checks | ✅ done |
| Test GPU runs (TC, TD3a/b/c, TD5, TR0) | ✅ done, all valid |
| Frozen test analysis | ✅ done: **row C** |
| `results_test.md`, this document, deviations D29 | ✅ done (commit `c80ba7b` plus this update) |
| DIAG (determinism diagnostic) | ✅ done: 0 drift in clean within-run rescoring |
| R0V (do fresh R0 scores reproduce the pilot's validation R0?) | ✅ R0V done (8 Dec): fresh scores match the pilot's on all 239 val tracks (r = 0.9996; largest per-track difference 0.014 C1, 0.018 C2; val AUC C1 0.599 → 0.599, C2 0.526 → 0.525) |
| Figures 1–3 | ⏳ next |
| Second VLM: Qwen2.5-VL-7B, freeze addendum (`frozen_7b.json`, commit `ca1bc97`) | ✅ done |
| Qwen-7B PIE test runs (T7 C, D3a/b/c, D5, R0 + R0r) and frozen analysis | ✅ done: **row B** (§19; commit `e39f8a0`, S7-30) |
| Qwen-7B JAAD runs (J7a, J7b, J7c, J7R4) and strict-transfer analysis | ✅ done: no outcome row (§20; S7-31) |
| Probe study (separate pre-registration, `probe/`) | ✅ complete (§21; `probe/results_probe.md`): H1 holds on PIE, H3 not supported, no transfer to JAAD |
| Walking-evidence pilot (`walk_pilot/`) | ✅ Stages 0–3 done: activation write inert (WP-16); Stage 3 text-only, 6,492/6,492 passes, 0 NaN after the D12 retry fix (WP-17, WP-18); decision "Use text". Stage 4a (CPU, predicted walking) done (WP-20 to WP-22). Stage 4b (noise simulation) done (WP-23). Stage 4c (frozen PIE-test check) done: T-probe − C0 −0.001 [−0.046, +0.047], not clear (WP-24). **Stage 4 skipped (user decision, 11 Dec 2026)**; the paper's repair is the soft-cue route |
| Soft-cue route (`scr/`) | ✅ done (§23; commit `57a0701`): H1 holds as computed, phase control invalid (SC-02); H2, H3, H4 fail. G6 post hoc (SC-04) |
| SCR phase-matched follow-up | Run done (12 Dec, 6,048 passes, 0 NaN); **analysis stopped at data check 3 (SC-06)**, awaiting the user's decision |
| CueGraph pilot (`cuegraph/`) | ✅ done (commits `4594cd2`, `381c68b`): **stopped by its frozen rule E1** (CG-06). Its phase-matched result is kept as the exploratory audit in §24 |
| Cue-bottleneck heads (`cbh/`) | Stage 0 done (smokes pass, costing 15.4 GPU-h); Stages 1–2 await user approval |
| InternVL3-2B and InternVL3-8B (`internvl/`) | ✅ done (§25; commits `aceac79` freeze, `91a7def` results): PIE test **row C (2B), row B (8B)**; JAAD none (2B), B (8B). All runs complete, 0 NaN, determinism 0 (IV-01 to IV-14) |

### 13.2 Figures (next, local, minutes)
1. **Fig 1:** AUC by setup (G, R0, R1, R2, R3, R4), validation against test, with CIs.
2. **Fig 2:** P1, S1 and the oracle-to-VLM gap with CIs, on all tracks and U30, validation against test.
3. **Fig 3:** per-cue perception: AUC against yes-rate and prevalence (calibration), test.

### 13.3 Replication on a second VLM
**Status: done** for Qwen2.5-VL-7B (§19–§20) and for InternVL3-2B and -8B (§25). The plan below is kept as it was written.

As agreed, this starts only once everything for Qwen is finished and written up.
1. **Models** (D27): InternVL3-2B first, then a 7B model.
2. **Freeze addendum** before each model's test run. It fixes the model revision and its best views, chosen on that model's validation run. Everything else stays as frozen for Qwen: prompts, cues, rules, analysis code and outcome rules.
3. **Runs:** the same pipeline (C, D3, D5, R0) on validation, then on test. That is about 12–15 GPU-hours per model on Kaggle.
4. **What it answers:** whether row C, and especially the large perception cost, is **general** or **specific to Qwen-3B** (outcome row E).

### 13.4 What we are deliberately **not** running

| Not run | Why |
|---|---|
| Switching the intersection view to the scene crop | It was better on test, but switching after seeing test data would break the freeze |
| Re-defining U30 to fit test | The same reason |
| More prompting strategies, or new cues | Tuning, and outside the frozen design |
| Calibrating perception | A new study, which needs its own pre-registration |
| Audit-only conditions C3–C6 on test | Not part of any estimand (D27) |
| The 896 px resolution rescue | Closed by decision D23 |

---

## 14. Where everything lives

Paths are relative to `seeing_or_reasoning/`.

| What | File |
|---|---|
| This document | `RESULTS_OVERALL.md` |
| **Test results, short form** | `results_test.md` |
| **Frozen test analysis** (source of every test number) | `analysis_test.md`, `analysis_test.json`, `analysis_predictions_test.csv` |
| Frozen validation analysis | `analysis_val.md`, `analysis_val.json`, `analysis_predictions_val.csv` |
| Pre-registration and frozen parameters | `prereg.md`, `frozen.json`; git commit `48b16c8` |
| Analysis code (frozen) | `src/analysis.py` |
| Stage reports | `cue_definitions.md`, `stageB_report.md`, `stageC_report_qwen.md`, `stageD_report.md` |
| Every change from plan, with reasons | `../deviations.md` (D14–D29) |
| Test data checks | `outputs/test_data/pie_test/setup_report.json`, `stageA_summary_test.json`, `outputs/crops_test/crop_report.json` |
| Test job files | `jobs/jobs_C_test.jsonl`, `jobs/jobs_D3_test_{a,b,c}.jsonl`, `jobs/jobs_D5_test.jsonl`, `jobs/jobs_R0_test.jsonl` |
| Raw test scores | `outputs/t_tc/`, `outputs/t_td3a/`, `outputs/t_td3b/`, `outputs/t_td3c/`, `outputs/t_td5/`, `outputs/t_tr0/` |
| Raw validation scores | `outputs/c_qwen/v2/`, `outputs/d3_qwen/v1/` (repeat: `rep/`), `outputs/d5_qwen/v1/` |
| Determinism diagnostic | `outputs/diag_qwen/` |
| **Qwen-7B** freeze addendum and deviations | `../scale_7b/frozen_7b.json`, `../scale_7b/deviations_7b.md` (S7-xx) |
| **Qwen-7B PIE test analysis** (source of every §19 number) | `../scale_7b/val_rushabh/study7b/analysis_test.{md,json}`, `analysis_predictions_test.csv` |
| **Qwen-7B JAAD analysis** (source of every §20 number) | `../scale_7b/jaad7b/results/results_jaad.json`, `predictions_test.csv`, `predictions_val.csv` |
| **Probe study** (source of every §21 number) | `../probe/prereg_probe.md`, `../probe/frozen_probe.json`, `../probe/outputs/stage5/{h1h2,h3_s1}.json`, `../probe/outputs/stage6/stage6_extra.json`, `../probe/deviations_probe.md` (PR-xx) |
| **Soft-cue route** (source of every §23 number) | `../scr/prereg_scr.md`, `../scr/frozen_scr.json`, `../scr/results_scr.md`, `../scr/outputs/scr_results.json`, `../scr/outputs/scr_posthoc.json`, `../scr/prereg_scr_pm.md`, `../scr/deviations_scr.md` (SC-xx) |
| **Window-timing audit** (source of every §24 number) | `../cuegraph/prereg_cuegraph_pilot.md`, `../cuegraph/results_pilot.md`, `../cuegraph/results_pilot.json`, `../cuegraph/deviations_cuegraph.md` (CG-xx) |
| **InternVL3-2B / -8B** (source of every §25 number) | `../internvl/results_internvl.md`, `../internvl/frozen_{8B,2B}.json`, `../internvl/study_{8b,2b}/analysis_test.{md,json}`, `../internvl/jaad_ivl/{8b,2b}/results/results_jaad.json`, `../internvl/addons/` (A1, A2, cross-model table), `../internvl/deviations_internvl.md` (IV-xx) |
| **Walking-evidence pilot** (source of every §22 number) | `../walk_pilot/AGENT_PROMPT.md`, `../walk_pilot/frozen_walk_pilot.json`, `../walk_pilot/outputs/s2/stage2_34clips.json`, `../walk_pilot/stage3a_prereg.md`, `../walk_pilot/stage3_prereg.md`, `../walk_pilot/outputs/s3/stage3_result.json`, `../walk_pilot/stage4a_prereg.md`, `../walk_pilot/outputs/s4a/stage4a_result.json`, `../walk_pilot/stage4bc_prereg.md`, `../walk_pilot/outputs/s4b/stage4b_result.json`, `../walk_pilot/outputs/s4c/stage4c_result.json`, `../walk_pilot/deviations_walk.md` (WP-xx) |

---

## 15. Pre-registered replication (cross-fitted train): does calibrating perception close the gap? (Phase 2a)

**Tag: pre-registered replication (cross-fitted train).** This is a cross-fitted replication on PIE train (843 tracks,
227 crossers, 23 clips), **not** an untouched holdout. Pre-registration `prereg_calib.md` (commit `dde646e`); full
write-up `results_calibration_train.md`. The frozen test analysis (§7, row C) is unchanged.

**The question.** §7.4 showed that the model *ranks* cues reasonably but puts its yes/no line in the wrong place. If that
misplaced line were the whole problem, recalibrating each cue's threshold should recover most of P1.

**Methods compared** (all calibration fitted on val only, then applied unchanged to train):
- (a) the original rule, s > 0;
- (b) a per-cue threshold that makes the yes-rate equal the val prevalence;
- (c) Platt scaling, p > 0.5;
- (d) a supervised LR on the five calibrated probabilities, fitted within training folds.

| | (a) original | (b) prevalence-matched | (c) Platt |
|---|---|---|---|
| R4, VLM on its own perceived cues | 0.584 | 0.597 | 0.547 |
| **P1 = R2 − R4** (R2 = 0.727) | **+0.143 [+0.09, +0.20]** | **+0.130 [+0.08, +0.18]** | **+0.180 [+0.13, +0.23]** |
| Closure of the gap | — | +0.09 [−0.20, +0.34] | −0.26 [−0.75, +0.03] |
| S1 = R1 − R3 (R1 = 0.771) | +0.176 [+0.10, +0.26] | +0.138 [+0.10, +0.19] | +0.161 [+0.10, +0.23] |

- **(d) information gap:** R1 − R3-learned = **+0.149 [+0.06, +0.25]** (R3-learned 0.622).
- **Significance:** every P1, every S1 and (d) are Holm p < 0.001. Neither closure is significant.

**Mechanical verdict: PERCEPTION-DOMINANT**, the pre-registered label: "extracted cue representations are less useful
under this protocol", not "cannot see".

**What it means.**
- **The calibration works as calibration.** Under (b), walking drops from 71% "yes" to 37% (true 41%), signal rises from 32% to 57% (true 62%), and intersection drops from 90% to 70% (true 69%).
- **It does not help prediction.** P1 stays at +0.13 to +0.18, and Platt scaling makes the continuous route worse.
- **The missing information is not in the scores at all.** Even a learned combination of all five calibrated perception probabilities stays 0.15 below the true cues.
- **So the perception cost found on test (§7.7) is not a thresholding artefact.** Fixing the yes/no line, the cheap lever listed in §9.2 item 3, recovers almost nothing on this model.
- **The sizes match the frozen results:** train P1 (a) = +0.143 against test +0.103; train S1 (a) = +0.176 against test +0.163.

---

## 16. Local diagnostics on frozen test scores (Phase 2b, Steps 1–3)

**Tag: diagnostic on frozen test scores.** Pre-registered in `phase2b/prereg_2b.md` (commit `823f073`). None of this changes the frozen row-C analysis (§7, commit `c80ba7b`). Details: `phase2b/audit_geometry.md`, `phase2b/shapley.md`, `phase2b/control2.md`.

**Step 1: geometry audit.**
- In PIE's standard sampling, crossers' windows sit early in their tracks and non-crossers' late (mean relative position 0.42 vs 0.72 on test).
- G works mostly through speed: speed alone gets 0.889, against 0.931 for full G.
- With non-crossers re-sampled to match the crossers' track phase, G drops to **0.756 [0.69, 0.81]**, a drop of +0.174 [+0.13, +0.23]. On train the drop is +0.227; on val, +0.196.

**Step 2: Shapley split of S1 (+0.163).**

| Cue | Share of S1 |
|---|---|
| walking | **+0.098 [+0.05, +0.15], 61%** |
| control | +0.064 [−0.01, +0.12], 39% |
| looking | 0.000 |
| intersection | 0.000 |

On val, control has the largest share (54%), then walking (38%).

**Step 3: control collapsed to none vs any** (run TC2L: 16,656 passes, 0 NaN, repeats bit-identical).

| Quantity | 2-level | Frozen 3-level |
|---|---|---|
| P1, speed on | +0.088 [+0.02, +0.16] | +0.103 [+0.03, +0.18] |
| S1 | +0.110 [+0.05, +0.18] | +0.163 [+0.07, +0.25] |
| Gap, speed off | +0.044 [−0.01, +0.09] | +0.083 [+0.02, +0.15] |
| R1-3L − R1-2L | −0.001 | – |

- **The seeing cost survives.** P1 and S1 stay above 0 with 2-level control.
- **The marked vs signal split adds nothing to R1.**
- **The cue-use gap halves and is no longer clear at clip level.** What remains is mostly "looking means crossing": cue-flip Δs is +0.13, while the data direction is −0.015.
- **Claims marked not supported:** the eight claims above that rest on marked-only vs signal-controlled (n = 6), in §4, §7.5, §7.9, §7.10, §9.1 and §9.2. Claims about missed signals (n = 520) stand.

**Step 4 (InternVL second-model replication)** was deferred on 7 Dec 2026, started on 12 Dec 2026 and finished on 13 Dec 2026 with InternVL3-2B and InternVL3-8B (§25).

---

## 17. External replication (JAAD, strict transfer)

**Tag: external replication (JAAD, strict transfer).** Same model (Qwen2.5-VL-3B), with the PIE-frozen views, prompts, calibration parameters, 2-level control sentence and statistics. Nothing was tuned on JAAD test.
- Pre-registration: `jaad/prereg_jaad.md`; phase-matched R0 addendum: `jaad/prereg_jaad_addendum_pmR0.md`.
- Deviations: DJ-00 to DJ-09.
- Full results: `jaad/results/results_jaad.md`.
- JAAD test: 206 tracks, 132 crossers (64%), 93 clips. All runs complete, 0 NaN.

| Quantity | PIE test | JAAD test |
|---|---|---|
| G (geometry + vehicle state) | 0.931 | **0.486** (chance) |
| R0 C1, video + speed / C2, no speed | 0.757 / 0.602 | 0.602 / 0.630 |
| R1, true cues | 0.778 | 0.745 |
| R2, VLM + true cues (speed on / off) | 0.685 / 0.734 | 0.734 / 0.709 |
| R4(a), VLM + own perceived cues | 0.597 | 0.632 |
| R3(a), R1 + perceived cues | 0.668 | 0.665 |
| **P1 = R2 − R4(a)** | +0.088 [+0.02, +0.16] | **+0.102 [−0.00, +0.20]** (Holm p 0.46) |
| **S1 = R1 − R3(a)** | +0.110 [+0.05, +0.18] | **+0.080 [−0.03, +0.18]** |
| Gap R1 − R2 (speed off) | +0.044 [−0.01, +0.09] | +0.036 [−0.06, +0.15] |
| Outcome row | C | none (no CI excludes 0) |

**What transferred.**
- The direction and size of the perception cost: P1 is +0.10 on JAAD against +0.09 on PIE, and the leave-one-clip-out range is +0.08 to +0.12. The CI touches 0, so it does not reach the pre-registered criterion.
- The VLM's cue-use pattern is nearly identical:
  - cue-flip with speed on: walking +0.55 (PIE +0.46), control +0.44 (+0.44), looking +0.27 (+0.13);
  - looking is again used against the data direction (JAAD train −0.06).
- Looking is again rarely perceived: the model says yes for 7% against a true 34%.

**What did not.**
- **Walking perception is good on JAAD** (AUC 0.86; yes 87% against a true 78%). So walking contributes almost none of S1: Shapley +0.004, against 61% of S1 on PIE.
- **On JAAD, S1 is mostly control** (+0.067 [+0.00, +0.13], 84% of S1). Signals are almost never perceived: scene-view AUC 0.51, yes 1% against a true 11%.
- **Geometry is at chance on JAAD** (G 0.486). JAAD's S1 windows don't separate crossers by track phase the way PIE's do. Phase matching barely moves G (+0.071) or R0 (C1 +0.026 [−0.06, +0.12]).

**Secondary.** None of these changes the picture:
- 3-level control: P1 +0.096;
- JAAD-tuned perception: P1 +0.065 to +0.102;
- JAAD val (27 tracks): descriptive only.

---

## 18. Same-scene target switch and walking correction (PIE test)

**Tag: target-switch study (PIE test, Qwen2.5-VL-3B).**
- Pre-registration: `target_switch/prereg_target_switch.md` (commit `a4d03e0`, hashes in `frozen_ts.json`).
- Deviations: TS-01 to TS-09 in `target_switch/deviations_ts.md`.
- Full results: `target_switch/results_target_switch.md`.
- 70 new Kaggle passes (`TTS3A_qwen`), 0 NaN, determinism 0. The rebuilt R4(a) prompts are identical to the frozen TD5 prompts. The frozen PIE test analysis is untouched.

**1. The pair test is not possible on these datasets (gate STOP).**
- **PIE test:** 12 same-scene crosser / non-crosser encounters from 4 videos. The gate needs at least 20 encounters and 5 videos.
- **JAAD test:** 6 encounters from 2 videos.
- **Why:** people visible next to a crosser for its whole window are almost always crossing too (914 of 946).
- **Consequence:** Stages 2, 3b and 4 (pair inference and pair concordance) were not run.

**2. Pooled vs within-video AUC** (existing frozen scores; descriptive):

| Method | Pooled | Within-video, pair-weighted | Within-video, each video equal | Gap (each video equal) |
|---|---|---|---|---|
| R0-C1 | 0.757 | 0.741 | 0.651 | +0.107 [+0.02, +0.19] |
| G | 0.931 | 0.928 | 0.920 | +0.011 [−0.02, +0.05] |
| R2 | 0.680 | 0.712 | 0.639 | +0.040 [−0.04, +0.13] |
| R4(a) | 0.577 | 0.581 | 0.548 | +0.028 [−0.05, +0.11] |

Part of R0's pooled AUC comes from telling videos apart; G's does not. Co-temporal AUC can't be computed, because no crosser and non-crosser windows overlap.

**3. Walking correction on all 694 test tracks** (R4walk is R4 with the true walking cue in place of the perceived one):

| Calibration, speed | R4 | R4walk | R4walk − R4 [95% CI] | Share of P1 |
|---|---|---|---|---|
| **(a), on (primary)** | 0.577 | 0.631 | **+0.055 [−0.02, +0.14]**, Holm p 0.38 | 0.53 |
| (b), on | 0.489 | 0.645 | +0.156 [+0.06, +0.27] | 0.82 |
| (c), on | 0.422 | 0.610 | +0.188 [+0.08, +0.31] | 0.73 |
| (a), off | 0.585 | 0.723 | +0.138 [+0.07, +0.21] | 1.27 |
| (b), off | 0.529 | 0.686 | +0.157 [+0.07, +0.25] | 0.95 |
| (c), off | 0.541 | 0.688 | +0.147 [+0.06, +0.23] | 0.96 |

- **Primary:** positive, but the CI includes 0, so not clear.
- **Secondary:** all five other families are clear (Holm p < 0.001), recovering 73–96% of P1 (127% for (a) with speed off).
- **The gain follows the error type:**
  - (a) over-calls walking: fixing its false positives carries the gain with speed off (+0.123);
  - (b) and (c) under-call it: fixing their false negatives carries it (+0.138 and +0.180 with speed on).
- **Additive:** making only walking perceived, with every other cue true, costs R2 about as much as the correction gains (R2 − R2walkwrong within 0.03 of R4walk − R4 in every family).
- **New descriptive result:** on test with speed on, the calibrated R4 routes rank worse than (a): (b) 0.489, (c) 0.422. Before this run they had only been scored on train.

---

## 19. Second VLM: Qwen2.5-VL-7B on PIE test, step by step

**Tag: frozen replication with a second VLM (PIE test).**
- **Model:** Qwen2.5-VL-7B-Instruct, revision `cc594898`. It is the same family as the 3B model and about 2.3 times larger.
- **Freeze addendum:** `../scale_7b/frozen_7b.json` (commit `ca1bc97`). It was written after 7B validation and before any 7B test pass.
  - **The views were chosen on 7B validation.** They are the same as for 3B, except signal, which uses the **full frame** instead of the scene crop.
  - **Everything else stays as frozen for 3B:** prompts, cues, the control rule, combiners, U30 cut-off, analysis code (`src/analysis.py`, commit `48b16c8`) and outcome rules.
  - The addendum notes, before test, that on 7B validation the frozen yes/no rule almost never says yes to crosswalk or signal. Nothing was changed because of it.
- **Source of every number:** `../scale_7b/val_rushabh/study7b/analysis_test.md` / `.json`, run once on 10 Dec 2026 (S7-30).
- **Test set:** the same 694 tracks, 197 crossers, 19 clips as §7. All 7B runs finished with 0 NaN; the 7B determinism re-runs were bit-identical (§19.10).

The steps below follow §7. In every table, **3B** is the frozen 3B test result from §7.

### 19.1 Step 1: Model-free references (unchanged)

G (geometry) = **0.931** and R1 (true cues, logistic) = **0.777**. R1-full = 0.952. These do not involve the VLM, so they are identical to §7.1–§7.2.

### 19.2 Step 2: Can the 7B model use correct cues? (R2)

| | 7B, all | 7B, U30 | 3B, all |
|---|---|---|---|
| **R2**, VLM + true cues, speed on | **0.782** [0.73, 0.83] | 0.795 [0.71, 0.88] | 0.680 |
| R2, speed off | 0.706 [0.64, 0.78] | 0.741 | 0.694 |
| **Gap R1 − R2** (speed off) | **+0.071 [+0.00, +0.14]** | +0.094 [+0.03, +0.17] | +0.083 [+0.02, +0.15] |

**What it shows:**
- **With correct cues and the speed sentence, 7B matches the supervised reference** (0.782 against R1 0.777).
- **Unlike 3B, the 7B model uses the speed sentence.** Speed lifts R2 from 0.706 to 0.782. 3B ignored it (0.694 → 0.680, §7.3).
- **Without speed, the gap to the supervised model is the same size as for 3B** (+0.071 against +0.083), and its lower bound is just above 0.

**What it means:**
- 7B fixes one of 3B's specific problems: it now uses context given as text.
- The model's assumptions about what the five cues mean still cost about 0.07 AUC against a simple model trained on PIE (§19.8 shows which ones).

### 19.3 Step 3: Does the 7B model use its own perceived cues? (R4, R3)

| | 7B, all | 7B, U30 | 3B, all |
|---|---|---|---|
| **R4**, VLM + own perceived cues, speed on | **0.742** [0.69, 0.79] | 0.733 | 0.577 |
| R4, speed off | 0.593 [0.55, 0.64] | 0.586 | 0.585 |
| **R3**, supervised model on perceived cues | **0.686** [0.60, 0.77] | 0.726 | 0.614 |

**What it shows:**
- **The 7B model's two-step route is much better than 3B's** (0.742 against 0.577).
- **Most of that improvement comes from speed.** Without the speed sentence, R4 is 0.593, the same as 3B (0.585).
- **The perceived cues themselves are better than 3B's**, but still well below the true cues: R3 0.686 against R1 0.777.

### 19.4 Step 4: How well does the 7B model see each cue?

| Cue | Frozen view | AUC 7B | AUC 3B | Says yes, 7B | Says yes, 3B | Truly yes | Brier 7B | Base-rate Brier |
|---|---|---|---|---|---|---|---|---|
| walking | person crop | **0.800** [0.77, 0.83] | 0.771 | 38% | 67% | 31% | 0.179 | 0.215 |
| looking | person crop | 0.635 [0.59, 0.68] | 0.660 | **1%** | 4% | 26% | 0.183 | 0.190 |
| crosswalk | full frame | **0.907** [0.86, 0.95] | 0.882 | **3%** | 79% | 76% | 0.494 | 0.185 |
| signal | full frame (3B: scene) | **0.934** [0.89, 0.97] | 0.841 | **9%** | 50% | 75% | 0.316 | 0.188 |
| intersection | full frame | **0.911** [0.86, 0.95] | 0.835 | 69% | 95% | 75% | 0.116 | 0.187 |

**Ranking vs calibration:**
- **The 7B model ranks every cue except looking better than 3B.** Scene cues reach AUC 0.91–0.93.
- **Walking and intersection are now well calibrated.** Walking: 38% yes against 31% true (3B: 67%). Intersection: 69% against 75% (3B: 95%). Both have Brier scores better than the base rate.
- **Crosswalk and signal are almost never called "yes".** Crosswalk: 3% against 76% true. Signal: 9% against 75%. Their Brier scores are far worse than guessing the base rate (crosswalk ECE 0.59).
  - The scores still carry the information: in the reliability bin where the model gives a crosswalk probability of about 0.15, 96% of tracks truly have a crosswalk.
  - So the 7B model's scores for these cues rank scenes very well, but the fixed yes/no rule (s > 0) is in the wrong place for them.
- **Looking stays the weakest cue** (AUC 0.64), and the model almost never says yes (1%).

**Other views on test** (diagnostic; views stay frozen): crosswalk scene 0.847, intersection scene 0.906, signal scene 0.899 (yes 35%), walking full frame 0.672, looking full frame 0.512. As for 3B, person crops help the pedestrian cues.

**Apparent scale:** perception is again worse for small pedestrians. Small vs large: walking 0.696 vs 0.853; crosswalk 0.814 vs 0.952; signal 0.853 vs 0.980; intersection 0.742 vs 0.961.

### 19.5 Step 5: The traffic-control cue

Because signal and crosswalk are rarely called "yes", perceived control is mostly "none". Accuracy is **0.33** (3B: 0.62).

| True level ↓ / perceived → | 0 none | 1 marked only | 2 signal/stop |
|---|---|---|---|
| 0 none | **167** | 0 | 1 |
| 1 marked only | 5 | **1** | 0 |
| 2 signal/stop | **446** | 15 | **59** |

- **At signal-controlled crossings, 7B reports no control 446 of 520 times (86%).** 3B missed the signal 37% of the time, and usually reported a crosswalk instead.
- **It almost never invents control** (1 of 168 none tracks, against 72 of 168 for 3B).
- This is the same error direction as 3B (signals missed) but much larger, and it comes from the yes/no threshold, not from ranking (signal AUC 0.934).

### 19.6 Step 6: The pre-registered estimands

| Estimand | 7B, all | 7B, U30 | 7B, U70 | 3B, all |
|---|---|---|---|---|
| **P1 (primary): R2 − R4, speed on** | **+0.041 [−0.03, +0.10]** | +0.062 [−0.08, +0.22] | +0.037 [−0.04, +0.11] | +0.103 [+0.03, +0.18] |
| **S1 (supporting): R1 − R3** | **+0.091 [+0.03, +0.15]** | +0.108 [−0.07, +0.32] | +0.101 [+0.04, +0.16] | +0.163 [+0.07, +0.25] |
| R2 − R4, speed off | +0.113 [+0.04, +0.18] | +0.154 | +0.102 | +0.109 |
| Gap R1 − R2, speed off | +0.071 [+0.00, +0.14] | +0.094 [+0.03, +0.17] | +0.084 | +0.083 |

**What it shows:**
- **P1 shrinks from +0.103 to +0.041, and its CI now includes 0.** With speed on, the 7B model loses little by working from its own cues.
- **With speed off, the cost of the model's own cues is as large as for 3B** (+0.113 against +0.109) and clearly above 0. The speed sentence hides part of the perception cost in the primary comparison: the model leans on speed when its cues are poor.
- **S1 stays clearly above 0** (+0.091). A supervised model loses 0.09 AUC when given 7B's perceived cues instead of the true ones. That is about half of 3B's loss.

**What it means:**
- Under the pre-registered primary comparison, the 7B model's seeing errors no longer cost a clear amount of accuracy.
- The perceived cues still carry clearly less information than the true cues (S1), and the speed-off comparison shows the cost has not gone away.

### 19.7 Step 7: Which perceived cue costs most? (swap ablation, supervised diagnostic)

Starting from R3 (all perceived, 0.686), put one true cue in; starting from R1 (all true, 0.777), put one perceived cue in.

| Cue | Perceived → true (from 0.686) | 7B gain | 3B gain | True → perceived (from 0.777) | 7B change | 3B change |
|---|---|---|---|---|---|---|
| walking | 0.793 | **+0.107** | +0.113 | 0.680 | **−0.097** | – |
| control | 0.702 | +0.016 | +0.070 | 0.777 | 0.000 | −0.069 |
| intersection | 0.701 | +0.015 | – | 0.810 | +0.033 | – |
| looking | 0.688 | +0.002 | – | 0.768 | −0.009 | – |

**What it shows:**
- **Walking is still the costly cue, at the same size as for 3B** (+0.107 against +0.113), even though 7B's walking yes-rate is now close to the truth. The remaining cost is in which pedestrians are called walking, not how many.
- **Control now costs almost nothing in the supervised model**, although 7B misses 86% of signals. Perceived control is mostly "none", so the supervised model learns to give it little weight.
- **Using 7B's perceived intersection in place of the true one raises R1** (0.777 → 0.810). This is a descriptive finding only.

### 19.8 Step 8: How does the 7B model use each cue? (cue-flip)

Δs is the change in the model's crossing score when one cue in the sentence is flipped, with the others fixed. "Data" is the direction learned from PIE train (GBT partial dependence).

| Cue | Δs, speed on | Δs, speed off | Data | Agrees with data? | 3B, speed on / off |
|---|---|---|---|---|---|
| walking | +0.847 | +1.072 | +0.296 | yes / yes | +0.43 / +0.78 |
| looking | **+1.151** | +0.510 | −0.015 | **no / no** | +0.12 / +0.33 |
| intersection | −0.095 | −0.069 | +0.131 | **no / no** | – |
| control 1 − 0 | +0.360 | +0.396 | +0.540 | yes / yes | – |
| control 2 − 0 | +0.089 | −0.125 | +0.206 | yes / no | – |
| control 2 − 1 | −0.271 | −0.522 | −0.333 | yes / yes | – |

**What it shows:**
- **The 7B model responds more strongly to every cue than 3B.**
- **"Looking means crossing" is now the model's strongest belief** (+1.15 with speed on), and it is wrong for PIE (data −0.015). This is the same belief as 3B, about ten times stronger.
- **Intersection is used in the wrong direction** (slightly negative; data positive).
- **The control directions mostly agree with the data.** The 2 − 1 comparison rests on 6 marked-only test tracks, so it carries the same caveat as in §16.

### 19.9 Step 9: Two-step route vs asking directly (R0), and what cues add to geometry

| | 7B | 3B |
|---|---|---|
| R0 C1, video + speed | **0.777** [0.68, 0.85] | 0.757 |
| R0 C2, video, no speed | 0.708 [0.62, 0.78] | 0.602 |
| R4 − R0 | −0.035 [−0.09, +0.03] | −0.181 [−0.27, −0.06] |
| R2 − R0 | +0.006 [−0.08, +0.11] | – |
| R3 − R0 | −0.090 [−0.15, −0.03] | – |

- **Asking directly is no longer clearly better than the two-step route** (R4 − R0 = −0.035, CI includes 0). For 3B the end-to-end route was clearly better (−0.181).
- **Without speed, end-to-end 7B is much better than 3B** (0.708 against 0.602).

**Incremental AUC over geometry** (G + score combiner − G):

| Added to G | All | U30 |
|---|---|---|
| True cues (R1-full − G) | +0.021 [+0.01, +0.03] | **+0.110 [+0.06, +0.19]** |
| Perceived cues (R3-full − G) | +0.008 [−0.00, +0.02] | +0.067 [−0.01, +0.13] |
| R2 score | +0.012 [+0.00, +0.02] | +0.046 [+0.01, +0.10] |
| R4 score | +0.005 [+0.00, +0.01] | +0.043 [+0.01, +0.09] |
| R0 score | +0.002 [−0.00, +0.00] | +0.013 [−0.01, +0.04] |

- **Given box tracking, the 7B model adds little overall** (+0.002 to +0.012).
- **On the hard subset (U30), its cue-route scores add a small, clear amount** (R2 +0.046, R4 +0.043). For 3B, the VLM added essentially nothing in any route (§9.3).

### 19.10 Step 10: Robustness

- **Leave-one-clip-out:** P1 ranges from +0.027 to +0.059 and S1 from +0.077 to +0.108. No single clip drives either result.
- **Hard vs easy (U30 − U70):** P1 +0.025 [−0.14, +0.20]. There is no clear difference.
- **P1 by apparent scale:** small pedestrians **+0.177 [+0.03, +0.30]**, mid +0.036, large −0.032. The perception cost that remains for 7B sits mostly with small pedestrians.
- **D24 reproducibility:** the 7B determinism re-runs gave δ = 0, so the worst-case P1 change is 0. The frozen code prints "FRAGILE" only because P1's CI lower bound is already below 0. It does not mean the result is sensitive to drift.

### 19.11 Step 11: Outcome under the frozen rules

**Row B.** The gap from true cues to the VLM's prediction (R1 − R2, speed off) has a CI lower bound above 0 (+0.003). The P1 lower bound (−0.025) does not.

| | 3B | 7B |
|---|---|---|
| P1 lower bound > 0 | yes (+0.03) | no (−0.03) |
| Gap R1 − R2 (speed off) lower bound > 0 | yes (+0.02) | yes (+0.00, barely) |
| Row | **C** | **B** |

**Reading the change carefully:**
- **The row moves because P1 shrinks, not because cue use got worse.** The cue-use gap is about the same for both models.
- **The B lower bound is +0.003, so row B is marginal.** A slightly different sample could give no outcome row at all.
- **S1 and the speed-off P1 both stay clearly above 0.** Row B does not mean the 7B model sees the cues correctly. It means its own prediction step compensates, mainly through speed, so the primary comparison no longer shows a clear cost.
- **Row E ("needs the second VLM") has no mechanical rule.** We report that the two models land in different rows and do not assign E.

**7B validation, for reference** (freeze addendum): R0 0.628, R2 0.767, R4 0.697, R3 0.617; P1 +0.070 [+0.004, +0.161] (3B val +0.244). As for 3B, P1 on test is smaller than on validation.

---

## 20. Second VLM: Qwen2.5-VL-7B on JAAD (strict transfer)

**Tag: external replication (JAAD, strict transfer), second VLM.**
- **What was fixed in advance:** the JAAD pre-registration of §17 (`jaad/prereg_jaad.md`), with the 7B views and settings from `frozen_7b.json`. Nothing was tuned on JAAD test.
  - The primary control sentence is the 2-level one (none vs any).
  - Calibration families (a) original rule, (b) prevalence-matched, (c) Platt; Holm correction within each family.
  - The 7B addendum recorded, before JAAD, that rule (a) almost never says yes to crosswalk or signal.
- **Runs:** J7a, J7b, J7c and J7R4, all complete, 0 NaN, determinism 0.
- **Analysis:** `../scale_7b/jaad7b/analysis7b.py final`, which calls the frozen JAAD analysis (S7-31).
  - Output: `../scale_7b/jaad7b/results/results_jaad.json`.
  - The heading of the frozen markdown report still says "Qwen2.5-VL-3B" (a hard-coded string), but its contents are 7B.
- **JAAD test:** 206 tracks, 132 crossers (64%), 93 clips.

### 20.1 Setups

| | 7B JAAD | 3B JAAD | 7B PIE |
|---|---|---|---|
| G, geometry + vehicle state | 0.486 [0.39, 0.58] | 0.486 | 0.931 |
| R0 C1, video + speed / C2, no speed | 0.635 / 0.613 | 0.602 / 0.630 | 0.777 / 0.708 |
| R1, true cues (2-level control) | **0.745** [0.66, 0.83] | 0.745 | 0.777 |
| R1-full, cues + geometry | 0.698 [0.59, 0.80] | – | 0.952 |
| **R2**, VLM + true cues, speed on / off | **0.616** [0.50, 0.73] / 0.542 | 0.734 / 0.709 | 0.782 / 0.706 |
| R2, 3-level control sentence | 0.740 | – | – |
| **R4(a)**, VLM + own perceived cues | **0.571** [0.46, 0.69] | 0.632 | 0.742 |
| R4(b) / R4(c) | 0.570 / 0.555 | 0.645 / 0.658 | – |
| **R3(a)** / (b) / (c), supervised on perceived cues | **0.627** / 0.587 / 0.633 | 0.665 (a) | 0.686 |
| R3-learned (LR on calibrated probabilities) | 0.674 [0.56, 0.78] | – | – |

**What it shows:**
- **Geometry is at chance on JAAD** for both models (0.486), as in §17.
- **The 7B model predicts worse from true cues on JAAD than 3B** (R2 0.616 against 0.734), but only with the 2-level control sentence. With the 3-level sentence it reaches 0.740. §20.5 explains why.

### 20.2 Pre-registered estimands

| Estimand | (a) original | (b) prevalence | (c) Platt | 3B JAAD (a) |
|---|---|---|---|---|
| **P1 = R2 − R4** | **+0.046 [−0.06, +0.15]**, Holm p 1.0 | +0.046 [−0.05, +0.15], Holm p 1.0 | +0.061 [−0.05, +0.17], Holm p 1.0 | +0.102 [−0.00, +0.20] |
| **S1 = R1 − R3** | **+0.118 [+0.01, +0.22]**, Holm p 0.17 | +0.157 [+0.04, +0.27], Holm p 0.06 | +0.111 [+0.01, +0.22], Holm p 0.27 | +0.080 [−0.03, +0.18] |
| Information gap R1 − R3-learned (E4) | +0.071 [−0.03, +0.17] | | | – |

- **Closure is undefined.** P1(a) includes 0, so there is no gap for calibration to close. The calibration verdict is "no gap to close".
- **P1 does not transfer clearly**, as for 3B on JAAD and for 7B on PIE.
- **S1 is positive in all three families, and every raw CI excludes 0.** None survives the pre-registered Holm correction (lowest 0.063, family b), so S1 does not meet the pre-registered criterion on JAAD.

### 20.3 Other comparisons (descriptive)

| | 7B JAAD | 3B JAAD |
|---|---|---|
| Gap R1 − R2, speed off | **+0.203 [+0.08, +0.34]** | +0.036 [−0.06, +0.15] |
| P1(a), speed off | +0.015 [−0.11, +0.12] | – |
| R4(a) − C1 | −0.065 | – |
| R1-full − G | +0.213 [+0.11, +0.31] | – |
| R2 / R4 / C1 added to G | +0.053 / +0.047 / +0.115, all CIs include 0 | – |

- **The cue-use gap is large on JAAD for 7B (+0.203).** By the frozen rule this gives **row B** on JAAD as well (3B JAAD: no row). Most of it comes from the 2-level control sentence (§20.5), so we do not read it as a general cue-use failure.

### 20.4 Perception on JAAD

| Cue | AUC | Says yes | Truly yes | 3B JAAD |
|---|---|---|---|---|
| walking (person crop) | **0.867** | 81% | 78% | AUC 0.86, yes 87% |
| looking (person crop) | 0.743 | **1%** | 34% | yes 7% |
| crosswalk (full frame) | 0.830 | **7%** | 63% | – |
| signal (full frame) | 0.588 [0.21, 0.86] | 2% | 11% | scene AUC 0.51, yes 1% |
| intersection (full frame) | 0.814 | 37% | 80% | – |

- **Walking is well perceived and well calibrated**, as for 3B on JAAD.
- **Crosswalk and looking are again almost never called "yes"**, the same pattern as on PIE.
- **Signals are rare on JAAD (11%) and poorly seen** (AUC 0.59, very wide CI).
- **Perceived control (none vs any) accuracy:** (a) 43% (says "any" for 8% against a true 65%); (b) 76%; (c) 80%. Calibration fixes the yes-rate here but, as §20.2 shows, does not change P1.

**Where S1 comes from** (Shapley split of S1(a) = +0.118):

| Cue | Share |
|---|---|
| control (any) | **+0.076 [+0.02, +0.13], 64%** |
| intersection | +0.048, 41% |
| walking | −0.004 |
| looking | −0.002 |

As for 3B on JAAD, the perceived-cue cost is mostly control (3B: 84%), and walking contributes nothing because it is seen well.

### 20.5 How the 7B model uses each cue on JAAD (cue-flip)

| Cue | Δs, speed on | Δs, speed off | Data (JAAD train) | Agrees? | 3B JAAD, speed on / off |
|---|---|---|---|---|---|
| walking | +0.77 | +0.96 | +0.13 | yes | +0.55 / – |
| looking | +0.39 | +0.28 | −0.06 | **no** | +0.27 / – |
| intersection | +0.37 | +0.56 | +0.44 | yes | – |
| **control (any − none)** | **−0.39** | **−0.70** | +0.09 | **no** | **+0.44 / +0.45** |

- **The 7B model reads the 2-level control sentence backwards.** Being told that the crossing is controlled lowers its crossing score. 3B raised it, matching the data.
- **This explains the weak R2 and the large cue-use gap on JAAD.** With the frozen 3-level sentence, 7B's R2 is 0.740, about the same as 3B.
- **"Looking means crossing" appears again**, against the data direction, as for every model and dataset so far.

### 20.6 Secondary analyses (pre-registered, not primary)

- **3-level control:** P1 **+0.148 [+0.05, +0.26]**; S1 +0.106 [+0.00, +0.21]. With the 3-level sentence, the perception cost is clear on JAAD. This is a secondary analysis and does not change the primary result.
- **JAAD-tuned perception:** P1 (a) +0.065, (b) −0.004, (c) +0.110, all CIs include 0. S1 +0.109 to +0.115.
- **Leave-one-clip-out P1:** +0.031 to +0.068.
- **P1 by scale tercile:** −0.065 / +0.155 / +0.069, none clear.
- **Phase-matched R0** (addendum): C1 drops by +0.015, C2 by −0.006, the same small effect as for 3B.
- **Ties:** R2 has 148 tied scores (the same as for 3B), because R2 uses text-only prompts that repeat across tracks.
- **JAAD val (27 tracks, descriptive):** G 0.35, C1 0.743, R1 0.771, R2 0.575, R4(a) 0.607, R3(a) 0.700.

### 20.7 What the two models together show

| | 3B PIE | 7B PIE | 3B JAAD | 7B JAAD |
|---|---|---|---|---|
| P1 (primary) | **+0.103** clear | +0.041 | +0.102 | +0.046 |
| S1 | **+0.163** clear | **+0.091** clear | +0.080 | +0.118 (not after Holm) |
| Cue-use gap (speed off) | +0.083 clear | +0.071 clear | +0.036 | +0.203 clear |
| Outcome row | C | B | none | B |

- **Consistent across both models and both datasets:**
  - the perceived cues carry less information than the true cues (S1 positive everywhere, and clear on PIE for both models);
  - "looking means crossing" is used against the data;
  - the model ranks scene cues much better than its yes/no answers suggest.
- **What changes with scale:**
  - 7B uses the speed sentence, which makes its two-step route far better and hides much of the perception cost in P1 with speed on;
  - 7B fixes 3B's walking and intersection over-calling, but almost never says yes to crosswalk and signal;
  - the walking cost in the supervised diagnostic stays the same on PIE.
- **Specific to 7B on JAAD:** the 2-level control sentence is read backwards.
- **No row E.** The frozen rules have no mechanical test for row E. The two models give different rows on PIE (C and B), and this document reports that difference as it stands.

---

## 21. Probe study: is the cue information inside Qwen-3B, and does reading it out help?

**Tag: separate pre-registered study on Qwen2.5-VL-3B (`../probe/`).**
- **Pre-registration:** `../probe/prereg_probe.md`; frozen selection `../probe/frozen_probe.json` (committed before Stage 5).
- **Deviations:** PR-01 to PR-16 in `../probe/deviations_probe.md`.
- **Status: complete.** H1, H2 and H3 are final. Stage 6 diagnostics (§21.5–§21.7) are pre-declared secondary or descriptive, with no new tests. Full report: `../probe/results_probe.md`.
- **Sources:** `../probe/outputs/stage5/h1h2.json`, `h3_s1.json`, `h3_p1.json`; `../probe/outputs/stage6/stage6_extra.json`, `train_clip_purity.json`.
- **P1 run** `R4P_qwen`: 14,400 / 14,400 passes, 0 NaN, determinism 0. The native R4(a) prompts scored in the same run reproduce the cached scores (largest difference 4e-16).

**The question.** Phase 2a (§15) showed that even a learned reader on the five calibrated perception probabilities stays about 0.15 AUC below the true cues. This study asks:
1. Is that cue information **absent** from Qwen's internal states, or **present but lost** at the yes/no answer?
2. Does a frozen linear readout ("probe") of those states recover part of the perception cost?

**Method in one paragraph.** Read-only hooks store three kinds of hidden state for each cue's frozen view and question:
- **ENC:** the vision encoder output;
- **VIS(L):** the language model's states at the visual tokens, at 8 layers;
- **Q(L):** the final prompt position, at 8 layers.

A linear probe (scaler → PCA 256 → L2 logistic regression, C by clip-grouped CV) is fitted on PIE train for each of 26 location/layer/feature combinations. The val-best combination is the **primary probe** and is frozen. Its probability, thresholded at 0.5, replaces the native yes/no answer. Nothing about the model changes.

### 21.1 H1: is the information present? (PIE test, Holm over walking, signal, crosswalk)

| Cue | Primary probe | Probe AUC | Native AUC | Probe − native [95% CI] | Holm p |
|---|---|---|---|---|---|
| **walking** | Q, layer 27 | **0.862** [0.82, 0.90] | 0.771 | **+0.091 [+0.059, +0.124]** | 0.0015 |
| **signal** | VIS, layer 32 | **0.938** [0.91, 0.96] | 0.841 | **+0.097 [+0.056, +0.131]** | 0.0015 |
| **crosswalk** | VIS, layer 36 | **0.949** [0.92, 0.98] | 0.882 | **+0.068 [+0.034, +0.107]** | 0.0015 |
| looking (secondary) | Q, layer 36 | 0.731 | 0.660 | +0.071 [+0.029, +0.125] | – |
| intersection (secondary) | Q, layer 36 | 0.939 | 0.835 | +0.104 [+0.066, +0.150] | – |

- **H1 holds on PIE for all three primary cues.** A linear readout of Qwen's own states ranks every cue clearly better than Qwen's yes/no answer.
- **Robust to the mismatched passes (PR-12, PR-15):** without the 43 test passes whose stored states differ from the cached native score by more than 0.02, the differences are +0.094, +0.100 and +0.067, all with Holm p 0.0015.
- **The probes also fix the yes/no placement on PIE.** At p > 0.5:
  - walking yes-rate is 26%, against 31% true (native 67%);
  - signal is 76% against 75% (native 50%);
  - crosswalk is 77% against 76%.

  ECE (10 bins) is 0.02–0.05 for the probes, against 0.13–0.28 for native.
- **Gains are largest for small pedestrians.** For example, walking 0.787 against native 0.684 in the smallest scale tercile, and signal 0.886 against 0.731.

**Walking is not just box motion.**
- A box-motion model (G10, trained to predict walking) reaches 0.752; the probe minus G10 is +0.110 [+0.03, +0.19].
- The probe plus G10 beats G10 by +0.126 [+0.06, +0.20].
- With the box-only G6, the results are the same: probe minus G6 is +0.103, and probe plus G6 minus G6 is +0.107.

**Wording.** Walking is **encoded but not surfaced**: the states carry it (0.862), but the yes/no answer does not (0.771, yes-rate 67%).

**JAAD test (strict transfer, separate family): no transfer.**

| Cue | Probe AUC | Native AUC | Probe − native | Holm p |
|---|---|---|---|---|
| walking | 0.890 | 0.863 | +0.026 [−0.003, +0.056] | 0.11 |
| signal | 0.528 | 0.507 | +0.021 [−0.19, +0.15] | 0.84 |
| crosswalk | 0.673 | **0.790** | **−0.116 [−0.21, −0.02]** | 0.99 |

- **Walking:** the probe stays good, but native is already good on JAAD (§17).
- **Signal:** both are at chance.
- **Crosswalk:** the probe is clearly **worse** than native (§21.7).

### 21.2 H2: where in the network is the information? (descriptive)

| Cue (PIE test) | ENC-best | VIS-best | Q-best | ENC − Q | VIS − Q |
|---|---|---|---|---|---|
| walking | 0.828 | 0.803 | **0.862** | −0.034 [−0.045, −0.020] | −0.059 [−0.082, −0.038] |
| signal | 0.936 | 0.938 | 0.927 | +0.009 [−0.007, +0.022] | +0.011 [−0.008, +0.028] |
| crosswalk | 0.947 | 0.949 | 0.952 | −0.005 | −0.003 |
| looking | 0.726 | 0.725 | 0.731 | −0.005 | −0.006 |
| intersection | 0.920 | 0.924 | **0.939** | −0.019 [−0.035, −0.002] | −0.015 |

- **Every location carries the information, and well above native.** That includes the vision encoder output and the question position.
- **For walking, the question position is best:** Q beats ENC and VIS, so the language model adds motion information after the encoder.
- **For the scene cues, the encoder, the visual tokens and the question position are about equal.** The information reaches the answer position.
- **So the loss is at the yes/no readout, not inside the network.** This fits the pre-registered row "ENC high, VIS stays high, Q high, native low".
- **On JAAD, ENC is much worse than Q** for looking (−0.168) and intersection (−0.145), and for walking (−0.051).

### 21.3 Controls: are the probes reading the cue or the scene?

| PIE test | walking | signal | crosswalk | looking | intersection |
|---|---|---|---|---|---|
| Primary probe | 0.862 | 0.938 | 0.949 | 0.731 | 0.939 |
| Shuffle within clip, selected on val (pre-registered) | 0.691 | 0.865 | 0.838 | 0.466 | 0.865 |
| Shuffle within clip, at primary combination | 0.551 | 0.731 | 0.746 | 0.501 | 0.856 |
| **Shuffle across train, at primary combination (PR-14)** | **0.523** | **0.503** | **0.490** | **0.467** | **0.520** |

- **The across-train shuffle is at chance for every cue.** No probe scores well by accident of the pipeline.
- **The within-clip shuffle stays high for signal, crosswalk and intersection.** It is **not a valid null for those cues**.
  - Shuffling labels within a clip keeps each clip's share of yes labels. A probe can then score well just by recognising *which kind of scene* it is in.
  - The A4.4 diagnostic confirms this. No PIE clip is fully constant in any cue (the 19 test clips are long videos with 10–75 tracks each, median 36). But on PIE train, the clip-mean label alone ranks signal, crosswalk and intersection at AUC 0.76–0.78, against 0.58–0.68 for walking and looking.
  - **For the scene cues, the across-train shuffle is the valid null.** For walking and looking, the within-clip shuffle (0.55, 0.50) is fine too.
- **On JAAD, most clips are constant in each cue.** 84–98% of the 93 clips are constant, 45 of them with a single track. So the within-clip shuffle has almost nothing to shuffle there.

### 21.4 H3: does a better cue help crossing prediction? (Holm over S1, P1)

- **S1 here is the probe study's S1: R3-probe − R3(a).** It is the gain from swapping the native perceived walking and control for the probe's, inside the frozen supervised reader R1. It is *not* the main study's S1 (R1 − R3).
- **P1 here is R4-probe − R4(a).** It uses the frozen R4 prompt (the VLM reading cue sentences), with the probe-derived walking and control in place of the native ones.

| | PIE test, 3-level (primary) | PIE 2-level | JAAD test, 2-level (primary) | JAAD 3-level |
|---|---|---|---|---|
| R1, true cues | 0.777 | 0.778 | 0.745 | 0.738 |
| R3(a) → R3-probe | 0.614 → 0.656 | 0.668 → 0.697 | 0.665 → 0.597 | 0.677 → 0.629 |
| **S1 = R3-probe − R3(a)** | **+0.042 [−0.033, +0.107]** | +0.028 [−0.002, +0.057] | **−0.068 [−0.140, −0.002]** | −0.048 [−0.142, +0.035] |
| R4(a) → R4-probe, speed on | 0.577 → 0.495 | 0.597 → 0.491 | 0.632 → 0.550 | 0.616 → 0.546 |
| **P1 = R4-probe − R4(a), speed on** | **−0.082 [−0.131, −0.012]** | −0.106 [−0.157, −0.036] | **−0.082 [−0.169, +0.001]** | −0.069 [−0.159, +0.012] |
| P1, speed off | +0.009 [−0.047, +0.078] | +0.020 [−0.031, +0.079] | −0.112 [−0.228, −0.007] | −0.110 [−0.218, −0.009] |
| **Holm-adjusted p (S1, P1)** | **0.24, 0.99** | – | **1.0, 1.0** | – |

- **H3 is not supported on either dataset.** On PIE, S1 is positive but not clear: it recovers about a quarter of the gap to true cues (closure 0.26 [−0.39, 0.50]).
- **P1 goes the wrong way.** With the speed sentence on, the VLM predicts crossing *worse* from the probe's cues than from its own (−0.082, CI below 0).
- **Without the mismatched passes, the picture is the same:** PIE S1 +0.031, P1 −0.094 [−0.143, −0.025].
- **Why P1 goes the wrong way (descriptive).**
  - Turned into a yes/no sentence at 0.5, the probe's walking cue says "walking" for only **37% of crossers** (native 74%, true 58%). Its link to crossing is weak: binary AUC 0.572, against native 0.548 and true 0.689.
  - With speed on, the VLM leans heavily on the stated walking cue (cue-flip +0.43, §7.10). So the probe prompt tells it that most crossers are standing.
  - With speed off, PIE P1 is +0.009.
  - The probe's better *ranking* of walking does not survive being made binary.
- **Wording (pre-registered row 6):** **better cue perception without a clear crossing gain**. In the VLM text route, the crossing prediction gets worse.

### 21.5 Why better cues didn't improve crossing: which cue carries the gain (A2, secondary)

Same frozen reader. One cue at a time is swapped from native to probe; true cues are shown for reference.

| Change vs R3(a) | PIE 3-level | PIE 2-level | JAAD 2-level | JAAD 3-level |
|---|---|---|---|---|
| Probe walking + probe control (R3-probe) | +0.042 [−0.033, +0.107] | +0.028 | −0.068 [−0.140, −0.002] | −0.048 |
| **Probe walking only** | +0.013 [−0.008, +0.036] | +0.030 [−0.001, +0.063] | +0.011 | +0.010 |
| **Probe control only** | +0.019 [−0.055, +0.075] | −0.000 | **−0.058 [−0.116, −0.005]** | −0.036 |
| True walking only (reference) | **+0.112 [+0.060, +0.164]** | +0.114 | +0.021 | +0.020 |
| True control only (reference) | +0.070 [−0.009, +0.131] | +0.014 | +0.077 [+0.004, +0.151] | +0.073 [+0.012, +0.137] |

- **Walking:** the probe ranks walking much better than native (0.862 against 0.771), yet in the frozen reader it recovers only about a tenth of what true walking does (+0.013 against +0.112).
  - **Why:** R1 was fitted on *binary* true walking and takes the perceived walking probability as input. A probe probability with AUC 0.86 is still far from the 0/1 truth. The tracks the reader most needs to get right are the ones the probe still gets wrong.
- **Control:** on PIE, probe control is far more accurate than native: 86% against 62%.
  - At signal-controlled crossings, it finds the signal 486 of 520 times (native 327).
  - Yet it adds only +0.019 in the 3-level reader, and nothing in the 2-level reader. None-vs-any accuracy barely changes (89% against 87%). The signal-vs-marked distinction that the probe fixes carries little weight in R1 on PIE test (§16, n = 6 marked-only tracks).
- **On JAAD, the probe's control cue is wrong for most marked crossings.**
  - It calls 78 of 111 marked-only tracks "none". Accuracy is 38%, against native 70%.
  - That is the whole of the JAAD loss.

### 21.6 Soft cues and thresholds (A3, A4.2; secondary / post hoc)

**Soft cues (A3).**
- **The readers.** A crossing reader was fitted on PIE train with the R1 procedure, from probe *probabilities* instead of binarised cues. The walking, signal and crosswalk probe probabilities on train are cross-fitted (5 clip-grouped folds); looking and intersection use native probabilities. The same reader was also fitted on the five native probabilities.

| | PIE test | JAAD test (PIE reader, no refit) |
|---|---|---|
| R1, true cues | 0.777 | 0.745 |
| R3-learned-probe | **0.737** [0.66, 0.80] | 0.540 [0.43, 0.65] |
| R3-learned-native | 0.676 [0.59, 0.75] | 0.653 [0.55, 0.75] |
| **Learned-probe − learned-native** | **+0.061 [+0.025, +0.106]** | −0.113 [−0.186, −0.047] |
| R1 − learned-probe | +0.040 [−0.003, +0.091] | +0.204 [+0.087, +0.328] |
| R1 − learned-native | +0.101 [+0.037, +0.171] | +0.092 [−0.016, +0.193] |

- **On PIE, the probe information does help crossing, once the reader is fitted to it.**
  - The learned reader on probe probabilities beats the same reader on native probabilities by +0.061 (CI above 0).
  - It closes most of the gap to true cues: R1 is only +0.040 ahead, and that CI includes 0.
  - For comparison, the native gap (+0.101) matches the Phase 2a information gap (+0.149 on train, §15).
- **What the frozen-reader result means.** The small S1 and the negative P1 in §21.4 reflect how the frozen readers use the binarised probe outputs: R1 was fitted on binary true cues, and the VLM reads cue sentences. They do not show an absence of crossing-relevant information.
- **On JAAD this does not transfer** (−0.113): the PIE-trained reader leans on the probe's crosswalk and signal, which fail on JAAD.

**Thresholds (A4.2, post hoc).**
- **Rule:** each probe was thresholded at the value that makes its PIE val yes-rate equal the val prevalence (walking 0.47, signal 0.40, crosswalk 0.28), instead of 0.5.
- **PIE:** nothing material changes. R3-probe is +0.036 against +0.042 at 0.5. Binarising walking at either threshold gives +0.027 to +0.028.
- **JAAD:** slightly worse (−0.083 against −0.068).
- **So on PIE the 0.5 threshold is not the bottleneck.** The probes are already calibrated there (§21.1).

**Why better cues didn't (or did) improve crossing, in short (PIE):**
1. **Walking-only vs control-only.** Both probe cues help only a little through the frozen reader (+0.013 and +0.019). Walking falls short because even AUC 0.86 is far from the truth that the reader was fitted on. Control falls short because the part it fixes (signal vs marked) carries little weight in R1.
2. **Soft vs binary.** Used as probabilities by a reader fitted to them, the probe cues give a clear gain (+0.061) and close most of the gap to true cues.
3. **Thresholds.** Re-thresholding changes nothing material on PIE. The bottleneck is the reader–cue match, not the cut-off.

### 21.7 JAAD crosswalk: ranking or threshold failure? (A4.5, descriptive)

| JAAD test, crosswalk (prevalence 63%) | Probe | Native |
|---|---|---|
| AUC | 0.673 [0.56, 0.79] | 0.790 [0.69, 0.88] |
| Says yes (p > 0.5 / s > 0) | **12%** | 62% |
| Accuracy at the frozen rule | 42% | 77% |
| Accuracy at the best possible threshold | 71% | – |
| Mean probe probability, true crosswalk vs none | 0.18 vs 0.12 | – |

| By scale tercile (edges from JAAD val) | Probe AUC | Native AUC | n |
|---|---|---|---|
| small | 0.491 | 0.585 | 52 |
| mid | 0.762 | 0.787 | 57 |
| large | 0.783 | 0.917 | 97 |

- **Both a threshold and a ranking failure.**
  - The probe almost never says yes on JAAD: 12% against 63% true. On PIE it said yes 77% against 76% true.
  - It also ranks worse than native in every tercile.
- **No resolution split is possible:** all JAAD test tracks are 1920×1080, and the build tables have no per-clip source field.
- **The likely reading** (descriptive): a linear readout fitted to PIE's scene statistics does not carry over to JAAD's scenes. Native perception, which uses the language model's own concept of "crosswalk", transfers better.

### 21.8 Interpretation table (pre-registered rows)

| Observation | Reading | Observed |
|---|---|---|
| ENC high, VIS stays high, Q high, native low | Information present through the network; the yes/no readout loses it | **Yes on PIE**, for all five cues. Walking is **encoded but not surfaced** |
| ENC high, VIS falls, Q low | Lost inside the language model | No |
| ENC high, VIS high, Q low | Visual tokens carry it; the question position doesn't collect it | No (Q is equal or best) |
| All locations ≈ native | Not in the states at this input | No on PIE. JAAD signal: probe and native both at chance |
| Walking probe ≈ box-motion baseline, and probe + G ≈ G | The walking probe reads box motion | **No:** probe − G10 = +0.110; probe + G10 − G10 = +0.126 |
| H1 holds, H3 doesn't | Better cue perception without a clear crossing gain | **Yes on PIE.** S1 +0.042, not clear (Holm p 0.24); P1 −0.082, the wrong direction (Holm p 0.99) |
| JAAD | – | **No transfer** (H1 not clear for any cue; crosswalk worse than native; S1 and P1 negative) |

---

## 22. Walking-evidence pilot: does supplying annotated walking evidence help the direct crossing prompt? (Stages 0–4c)

**Tag: go/no-go pilot on Qwen2.5-VL-3B (`../walk_pilot/`).**
- **Brief:** `../walk_pilot/AGENT_PROMPT.md`.
- **Deviations:** WP-01 to WP-23 in `../walk_pilot/deviations_walk.md`.
- **Frozen directions:** `../walk_pilot/frozen_walk_pilot.json` (commit `4be04e6`).
- **Crossing labels are used only in Stage 3** (§22.4); Stages 0–3a never read them.

**The question.** Take the direct crossing prompt (R0, no speed: R0-C2) and give it the **annotated** walking label, either as a sentence ("The pedestrian is walking." / "…standing still.") or as an **activation write**. The write moves the model's hidden states at the target pedestrian's box tokens along a learned walking direction. Does crossing AUC improve? Does it matter that each track gets its own label rather than another track's?

**Data.** PIE train plus val (1,082 tracks, 34 clips; val added by user decision, WP-11), in 5 clip-grouped folds. No PIE test, no JAAD.

### 22.1 Stage 1: hooks and extraction (843 train + 239 val tracks, both answer orders)
- **The hooks are exactly neutral.** Read-only hooks, and a write of zero, reproduce the unhooked score bit for bit.
- **Fresh scores vs the cached R0-C2 val scores.**
  - The 20 replay tracks differ by up to 0.0097, inside the D24 envelope (0.028). The cause is the GPU-card two-valued passes found in the probe study (PR-12b). The result was accepted (WP-10, WP-14).
  - In the full val extraction, 476 of 478 passes are exactly equal to the cache, with a largest difference of 0.0019.
- **A +1 SD write along a random direction at the box tokens moves the final hidden state at every layer, but barely moves the score.** Median |Δs| is 0.0003–0.0018 by layer, and the largest is 0.0055.

### 22.2 Stage 2: walking directions (walking labels only; nested selection inside each outer fold)

| Fold | Layer (Site A, box tokens) | Held-out walking AUC | Class-mean gap μ⁺ − μ⁻ (SD of z) |
|---|---|---|---|
| 0 | 34 | 0.733 | 1.62 |
| 1 | 16 | 0.763 | 1.68 |
| 2 | 16 | 0.739 | 1.48 |
| 3 | 28 | 0.699 | 1.53 |
| 4 | 16 | 0.698 | 1.46 |

- **Walking is linearly readable from the box tokens** (held-out AUC 0.70–0.76). The folds don't fully agree on a layer: 3 of 5 pick layer 16.
- **The real walking write (from the non-walking mean to the walking mean) is about 1.5–1.7 SD of z.** That is 2.1–2.9 SD measured against the within-class spread. It is only modestly larger than the +1 SD test in Stage 1, which barely moved the score.
- **Site B (final prompt position)** gives similar walking AUCs (0.73–0.78). It is dropped from Stage 3 (WP-15) and stays descriptive.

### 22.3 Stage 3a: response check with a futility rule
- **Futility rule, committed before the run** (`../walk_pilot/stage3a_prereg.md`):
  - The run covers 100 tracks (39 walking), both orders. Each track gets the write to the walking mean and to the non-walking mean, and the walking and standing sentences: 800 passes.
  - **The write is inert** if the median |Δs(write walk − write stand)| is below 0.05 **and** below 10% of the text arm's median.
- **Run:** 800 of 800 passes, 0 NaN, each track on one card in one session.

| Per track, mean over orders | Median | IQR | Range |
|---|---|---|---|
| Write: Δs(write walk − write stand) | +0.0003 | [−0.0004, +0.0014] | [−0.005, +0.007] |
| Text: Δs(walking sentence − standing sentence) | **+0.439** | [+0.351, +0.485] | [+0.213, +0.639], all 100 positive |

- **Verdict: write inert at this site; use text or the cue route.**
  - The median |Δs| of the write is 0.0009, which is 0.2% of the text arm's.
  - The write did land as specified: the walking coordinate reached its target with a median relative error of 0.02%.
  - But moving the box tokens along the walking direction, from the non-walking mean to the walking mean, does not change the crossing answer.
  - A one-line sentence does change it, for every track.
- **Consequence.** All write arms are dropped. Stage 3 becomes text-only: the unchanged prompt plus the two sentences per track, 6,492 passes, roughly 5.4 h on two T4s. It was approved on 11 Dec and run the same day (pre-registration `../walk_pilot/stage3_prereg.md`, WP-17; results §22.4). Its primary Holm family is T1 − C0 and T1 − TS.
- **Scope.** This covers this site (box tokens, the chosen layers, a learned linear walking direction). It does not show that the model has no usable walking signal elsewhere.

### 22.4 Stage 3: text only, all 1,082 tracks (pre-registered, `../walk_pilot/stage3_prereg.md`)
- **Design.**
  - Every track is scored three ways, in both answer orders, all on one card in one session:
    - P0: the unchanged R0-C2 prompt;
    - PT-walk: the prompt with "The pedestrian is walking." added before the question;
    - PT-stand: the prompt with "The pedestrian is standing still." added.
  - The conditions are read off those passes per track:
    - **C0** = P0.
    - **T1** = the sentence matching the track's own annotated walking label.
    - **TF** = the flipped label.
    - **TS** = the label of another track in the same clip (within-clip derangement, seeds 0–4; seed 0 is primary). The label changes for 43% of tracks under seed 0.
  - Crossing AUC is computed on the mean over the two answer orders. CIs and p values come from a clip-resampling bootstrap (B = 2000). Holm is applied over {T1 − C0, T1 − TS}; δ = 0.03.
- **Run health.**
  - 6,492 of 6,492 passes, 0 NaN, each track on one card, GPU UUID on every pass.
  - The first run had 30 NaN passes, all six passes of five tracks, because the frozen D12 fp32-vision retry had been left out of the Stage 3 script. The retry was restored and those five tracks rescored before any result was read (WP-18).
  - P0 against the Stage 1 scores: 1,633 of 2,164 passes identical, 441 differ by more than 1e-3, largest difference 0.019. These are the GPU-card two-valued passes (PR-12b). C0 AUC is 0.5723 here and 0.5724 with the Stage 1 scores.

| Condition | Crossing AUC [95% CI] |
|---|---|
| C0: no sentence | 0.572 [0.511, 0.634] |
| **T1: own annotated walking label** | **0.665 [0.616, 0.718]** |
| TS: another track's label, same clip (seeds 0–4) | 0.556–0.567 (seed 0: 0.559 [0.504, 0.621]) |
| TF: flipped label | 0.342 [0.296, 0.386] |

| Contrast | Δ AUC [95% CI] | Holm p |
|---|---|---|
| **T1 − C0** (primary) | **+0.092 [+0.057, +0.131]** | **0.001** |
| **T1 − TS** (primary, seed 0) | **+0.105 [+0.062, +0.146]** | **0.001** |
| T1 − TS, seeds 1–4 (diagnostic) | +0.098 to +0.109, every lower bound ≥ +0.048 | n/a |
| TS − C0 (diagnostic) | −0.013 [−0.055, +0.031] | n/a |
| TF − C0 (diagnostic) | −0.230 [−0.304, −0.162] | n/a |

- **Decision (pre-registered rule): Use text.**
  - Both primary contrasts are clear.
  - The whole T1 − C0 interval lies above δ = 0.03.
  - Under the brief, the walking evidence should be delivered as text or through the cue route. The next step is better walking *measurement* (Stage 4), which needs user approval.
- **What the result says.**
  - The gain is specific to the track's own label: a same-clip label from another track does no better than no sentence, and the flipped label does much worse.
  - The model does act on the walking evidence it is given in text, while it does not act on the same evidence written into its box-token hidden states (§22.3).
- **Descriptive (Stage 3b, not used for the decision).**
  - **The sentence moves the score by about the same amount everywhere.** The median Δs (walking sentence − standing sentence) is +0.44 and +0.45 for non-walkers (not crossing / crossing) and +0.40 and +0.41 for walkers (n = 563 / 96 / 239 / 184). The model does not weigh the sentence against what it sees. It adds a near-constant shift, so the gain is the label's own information.
  - **For comparison, the annotated walking label on its own ranks crossing at AUC 0.680**, slightly above T1 (0.665).
  - **By frozen box-height tercile** (0 = smallest):

    | Tercile | C0 → T1 | n |
    |---|---|---|
    | 0 | 0.710 → 0.748 | 218 |
    | 1 | 0.569 → 0.691 | 303 |
    | 2 | 0.535 → 0.637 | 561 |

  - **By split:** train 0.578 → 0.668 (n = 843); val 0.525 → 0.634 (n = 239).
- **Scope.**
  - The labels are *annotated* walking, not the model's perception of it.
  - Data is PIE train + val only: no test, no JAAD.
  - This shows the text channel can carry walking evidence into the direct answer. It does not show that the model's own walking perception would give the same gain.

### 22.5 Stage 4a: predicted walking through the text route (CPU only, no new passes; `../walk_pilot/stage4a_prereg.md`)
- **Why no GPU is needed.** For any binary walking estimate ŵ, the text-route score is the track's Stage 3 PT-walk score if ŵ = 1, else its PT-stand score (**T-est**). Stage 3 already has both for all 1,082 tracks.
- **Design (pre-registered, committed before computing, WP-20).**
  - Five walking estimators, all cross-fitted over the same 5 clip-grouped folds:
    - `native`: Qwen-3B's yes/no walking answer, s > 0;
    - `native_prev`: the same score at a threshold matching the training folds' walking prevalence;
    - `box`: an L2 LR on G6 box-motion features;
    - `probe`: the probe study's walking probe (Q L27, static), refit;
    - `true`: the annotation.
  - Learned estimators are binarised at the prevalence-matched threshold; 0.5 thresholds are a sensitivity check.
  - Each estimator gets three scores: T-est, label-only (ŵ as the score) and late fusion (a cross-fitted LR on [C0, ŵ]).
  - Statistics: clip bootstrap, B = 2000. The single primary test is T-probe − C0.
- **Fixes after the first run (WP-21).** The Spearman float was rounded (exactly 0.9 must meet "≥ 0.9"). The missing figure was added. T − label-only was added as a descriptive row, because the pre-registered fusion turned out to be a weak baseline (see below). The numbers did not change between runs.

C0 (no sentence) = 0.572.

| Estimator | Walking AUC, binary [CI] | Walk rate | T-est AUC | **T-est − C0** [95% CI] | Label-only AUC | Fusion AUC | T − fusion [CI] | T − label-only [CI] (descriptive) |
|---|---|---|---|---|---|---|---|---|
| native (s > 0) | 0.661 | 0.70 | 0.594 | +0.021 [−0.019, +0.063] | 0.543 | 0.543 | +0.051 [+0.010, +0.087] | +0.051 [+0.015, +0.089] |
| native, prevalence threshold | 0.726 | 0.39 | 0.608 | **+0.036 [+0.002, +0.070]** | 0.597 | 0.570 | +0.037 [+0.007, +0.062] | +0.011 [−0.020, +0.043] |
| box motion (G6) | 0.635 | 0.38 | 0.579 | +0.007 [−0.033, +0.057] | 0.550 | 0.529 | +0.049 [+0.013, +0.084] | +0.029 [−0.004, +0.062] |
| **probe (Q L27), primary** | **0.762** | 0.39 | 0.597 | **+0.025 [−0.006, +0.053]** | 0.583 | 0.550 | +0.047 [+0.015, +0.072] | +0.014 [−0.015, +0.043] |
| annotation (= T1) | 1.000 | 0.39 | 0.665 | +0.092 [+0.057, +0.131] | 0.680 | 0.617 | +0.048 [+0.001, +0.082] | −0.015 [−0.039, +0.010] |
| *box, 0.5 threshold (sensitivity)* | 0.584 | 0.18 | 0.537 | −0.035 [−0.059, −0.004] | 0.504 | 0.503 | +0.034 [−0.008, +0.076] | +0.033 [−0.011, +0.077] |
| *probe, 0.5 threshold (sensitivity)* | 0.761 | 0.33 | 0.585 | +0.013 [−0.010, +0.036] | 0.576 | 0.538 | +0.047 [+0.012, +0.075] | +0.009 [−0.021, +0.039] |

- **Dose-response** (`../walk_pilot/outputs/s4a/dose_response.png`):
  - Over the five primary estimators, the crossing gain rises with walking AUC: Spearman 0.9 (one swap: probe and native-prevalence), slope **0.22 [0.13, 0.31]** AUC of gain per unit of walking AUC.
  - The fitted line reaches δ = 0.03 at walking AUC **x\* = 0.73**.
  - It predicts about +0.06 at walking AUC 0.85 and +0.07 at 0.90.

![Stage 4a dose-response](../walk_pilot/outputs/s4a/dose_response.png)

- **Readings (pre-registered rules):**
  - **Primary:** T-probe − C0 = +0.025 [−0.006, +0.053]. The interval includes 0, so **predicted walking from the probe is not good enough yet.** The native answer at a prevalence threshold does clear zero (+0.036 [+0.002, +0.070]), but that row is descriptive.
  - **Dose-response:** a steady rise (Spearman ≥ 0.9, slope lower bound > 0), and x\* = 0.73 is within reach (≤ best non-oracle 0.76 + 0.10). So by the rule, **Stage 4 is worth it.**
  - **Caveat on that reading.** The line is pinned by the annotation point at 1.0. Inside the range actually measured (walking AUC 0.64–0.76), the gains are flat at +0.01 to +0.04, and the probe already sits past x\* with a gain of only +0.025. A worthwhile Stage 4 would need to lift walking AUC well beyond the probe's 0.76, towards 0.85 or more.
  - **Text vs late fusion:** by the rule, text beats the pre-registered fusion for every primary estimator (+0.04 to +0.05). **Don't read this as text being a better method.** The fusion LR is a weak baseline here: it scores below the label alone even with the true label (0.617 vs 0.680).
- **Why the fusion baseline is weak (descriptive, WP-21).**
  - C0's crossing AUC within walkers is 0.53 and within non-walkers 0.45, while C0 ranks walking at 0.71. So **almost all of C0's crossing signal is walking.**
  - Given ŵ, C0 has little left to add. The LR gives it a near-zero weight whose sign varies by fold, and that only reshuffles tracks within each label class.
  - The stronger comparator is the label alone:
    - With the annotation, T1 is no better than the label itself (−0.015 [−0.039, +0.010]).
    - With noisy estimates, T-est beats label-only by +0.01 to +0.05. This is clear only for native s > 0, where the PT scores still carry the model's own walking signal and correct some of the estimate's errors.
- **What this means.**
  - The text route is a correct, person-specific interface for walking evidence. It is not a way for the VLM to combine walking with what it sees.
  - With the walking estimates available today, it buys at most about +0.03 AUC.
  - Its value depends on better walking measurement, and the curve says how much: roughly +0.02 crossing AUC per +0.1 walking AUC.
- **Scope.** PIE train + val; cross-fitted; no test, no JAAD.

### 22.6 Stage 4b: how good must walking be? (noise simulation, CPU; `../walk_pilot/stage4bc_prereg.md`)
- **Why the walking AUCs differ between sections.** The 0.762 in §22.5 is the refit probe's *binary* walking AUC (prevalence threshold) on train + val; its continuous AUC there is 0.839. The 0.862 in §21.1 is the frozen probe's *continuous* AUC on PIE test. On test, the same probe at p > 0.5 has binary AUC 0.752 and says "walking" for 26% of tracks against a true 31%. Native on test: continuous 0.771, binary 0.651, yes-rate 67%. The text route uses only the binary answer, so the binary AUC is the one that matters.
- **Design (pre-registered, WP-23, committed before computing).**
  - Start from the annotated walking label on the 1,082 train + val tracks and flip a fraction f of them, f = 0 to 0.40 in steps of 0.025, 200 seeded draws per level.
  - **Random:** every track is equally likely to be flipped.
  - **Structured:** the smallest box-height tercile (218 tracks) is flipped at twice the rate of the rest, with the overall rate kept at f. This matches where real walking errors concentrate (§21.1).
  - For each draw: the binary walking AUC of the noisy label, and the crossing gain T − C0 using the Stage 3 PT-walk / PT-stand scores. No new passes.
  - The draw spread covers flip randomness only, not track sampling (the clip-bootstrap CI of T1 − C0 is about ±0.037 wide).

| Walking AUC of the estimate | Structured: mean gain [2.5%, 97.5% of draws] | Random: mean gain |
|---|---|---|
| 1.00 (annotation) | +0.092 | +0.092 |
| 0.90 | **+0.070 [+0.052, +0.088]** | +0.070 |
| 0.85 | **+0.056 [+0.036, +0.077]** | +0.057 |
| 0.80 | +0.043 [+0.021, +0.065] | +0.045 |
| 0.75 | +0.031 [+0.007, +0.054] | +0.033 |
| 0.70 | +0.016 [−0.012, +0.042] | +0.019 |
| 0.65 | +0.001 [−0.030, +0.029] | +0.006 |

![Stage 4b simulated gain against walking AUC](../walk_pilot/outputs/s4b/sim_curve.png)

- **Reading (pre-registered):** "walking AUC 0.85–0.90 buys ≥ δ under structured errors; target walking AUC = 0.751". The mean gain first reaches δ = 0.03 at walking AUC 0.75.
- **The real estimators fit the simulation.** Their Stage 4a gains (native +0.021 at 0.66, box +0.007 at 0.64, native-prevalence +0.036 at 0.73, probe +0.025 at 0.76) fall inside the simulated band at their walking AUCs. Their small gains are what their walking accuracy predicts. No extra penalty comes from the kind of errors they make.
- **Structured and random errors give almost the same curve** (within 0.005). Concentrating the errors on small pedestrians does not change the gain for a given walking AUC.
- **What it means.**
  - The target walking AUC of 0.75 is the point where the *mean* gain reaches δ. At that point the gain is not yet clearly above zero for a single sample. For a gain that would be clear, a binary walking AUC of about 0.85 is needed (+0.056, lower draw percentile +0.036).
  - The best estimate we have (the probe, 0.75–0.76 binary) sits at the threshold, not past it. Lifting walking from there to 0.85 would be worth about +0.03 crossing AUC.
- **Scope.** 4b: PIE train + val, simulated noise on annotated labels. Its prediction is tested on PIE test in §22.7.

### 22.7 Stage 4c: the probe's walking sentence on PIE test (frozen re-evaluation; `../walk_pilot/stage4bc_prereg.md`, WP-24)
- **What was run.**
  - All 694 PIE test tracks, both answer orders: P0 (the R0-C2 prompt), PT-walk and PT-stand. That is 4,164 passes on Kaggle (2×T4, about 4 h).
  - The frozen walking probe chooses the sentence: "walking" if p > 0.5.
  - This is a frozen re-evaluation of a split already used in the main and probe studies.
- **Checks pass.**
  - 4,164/4,164 passes, 0 NaN after the D12 retry (24 retries), one GPU per track.
  - P0 reproduces the cached test R0-C2 scores: 1,386/1,388 identical, max 0.009.

| Walking estimate (binary) | Yes-rate (true 31%) | Walking AUC | Crossing AUC, T | T − C0 [95% CI] | T − label alone |
|---|---|---|---|---|---|
| None (C0, direct prompt) | – | – | 0.602 | – | – |
| **Frozen probe, p > 0.5 (primary)** | 26% | 0.752 | 0.601 | **−0.001 [−0.046, +0.047]**, p 0.49 | +0.029 [−0.040, +0.099] |
| Native answer, s > 0 | 67% | 0.651 | 0.603 | +0.002 [−0.054, +0.060] | +0.055 [−0.003, +0.109] |
| Native, prevalence threshold | 33% | 0.699 | 0.575 | −0.026 [−0.077, +0.030] | +0.033 [−0.024, +0.092] |
| Annotated walking (T1, ceiling) | 31% | 1.000 | 0.679 | **+0.078 [+0.045, +0.116]** | −0.010 [−0.052, +0.028] |

- **The probe-delivered sentence does not help on test.** It leaves the crossing AUC where the direct prompt is (0.601 against 0.602). The annotated label still helps (+0.078), so the text route itself works on test, as it did on train + val (+0.092).
- **By box-height tercile (small / mid / large):** T-probe 0.564 / 0.669 / 0.604, against C0 0.637 / 0.625 / 0.565. The probe sentence hurts small pedestrians and helps the other two. Overall, the effects cancel.
- **The 4b simulation does not hold on test.**
  - At binary walking AUC 0.75, 4b predicted a mean gain of +0.031, with a flip-randomness band of [+0.007, +0.054]. The probe sits at 0.752 and gains −0.001.
  - The test CI is wide (±0.046), so this is not a sharp contradiction. But the "real estimators fit the simulation" reading from train + val (§22.6) is not confirmed on test.
- **Pre-registered decision.**
  - Row 1 (repair shown with predicted walking) is **not met**.
  - Row 2 is met as written: test is not clear, and the structured gain at walking AUC 0.85/0.90 is ≥ δ. So "Stage 4 justified, target walking AUC 0.75".
  - **But that target is already reached by the frozen probe on test, with no gain.** The table's target is therefore not a usable bar. Any Stage 4 would need a walking estimate well past 0.75, and the evidence that it would pay off comes only from simulated noise on train + val.
  - **Decision (user, 11 Dec 2026): Stage 4 is skipped.** This is a decision, not a deviation. The repair the paper rests on is the soft-cue route (SCR, `../scr/`), which reads the probe's *continuous* walking output (walking AUC 0.862 on test) rather than a binary label. Stage 4 targeted only the *binary* walking label for the text route, and Stages 4a/4b put its best case at about +0.03.

---

## 23. Soft-cue route (SCR): read the cue scores with a fitted reader, not through sentences

**Tag: separate pre-registered study, CPU only on existing scores (`../scr/`).**
- **Pre-registration:** `../scr/prereg_scr.md` and `../scr/frozen_scr.json`, commit `12ac970`, made before any SCR result on PIE test or JAAD test.
- **Results:** `../scr/results_scr.md` (commit `57a0701`); outputs `../scr/outputs/scr_results.json`, `scr_posthoc.json`, `predictions_{pie,jaad}_test.csv`.
- **Deviations:** SC-01 to SC-06 in `../scr/deviations_scr.md`.
- **Validity checks, all passed:**
  - the inputs are unchanged since the freeze;
  - the frozen probes reproduce their stored PIE and JAAD predictions;
  - the A3 readers, rebuilt, reproduce §21.6 exactly (0.737 and 0.676).

**Why this study.**
- §21.4 and §22.7 showed that the probe's better cues are lost when they are turned into yes/no sentences.
- §21.6 showed that a reader fitted to the probe's *probabilities* does help.
- The SCR makes that the pipeline:
  - it takes five continuous cue scores, with no binarisation and no sentences;
  - it feeds them to a logistic reader fitted on PIE train with the R1 procedure (scaler, L2 LR, C by clip-grouped CV);
  - the reader is then applied unchanged to PIE test and JAAD test.

| Variant | Cue scores | Fitted on |
|---|---|---|
| **SCR-probe-3B** (primary) | logit of the frozen probe for walking, signal, crosswalk; native s for looking, intersection | PIE train (probe inputs cross-fitted, as in §21.6) |
| SCR-native-3B | 3B native s for all five cues | PIE train |
| **SCR-native-7B** | 7B native s for all five cues, 7B frozen views | PIE val (7B has no train scores) |
| SCR-anchored-3B | probe refitted with the native score as an offset (penalty λ on the probe part), for transfer to JAAD | PIE train, λ on PIE val |

R0-C1 (speed on) is flagged as leakage-prone: the speed sentence carries ego-vehicle information. The fair direct-prompt baseline is **R0-C2** (speed off).

### 23.1 Full PIE test (Step A; 3B rows are descriptive confirmation of §21.6)

| Reader | AUC [95% CI] |
|---|---|
| G (geometry, model-free) | 0.931 [0.896, 0.957] |
| G6 (box only, no speed; post hoc, SC-04) | 0.871 |
| R1 (true cues) | 0.777 [0.716, 0.830] |
| SCR-anchored-3B | 0.767 [0.697, 0.815] |
| **SCR-probe-3B** | **0.762** [0.691, 0.810] |
| SCR-native-3B | 0.677 [0.588, 0.751] |
| R3(a)-3B | 0.614 [0.539, 0.692] |
| **R0-C2-3B** (direct, speed off) | **0.602** [0.516, 0.691] |
| R4(a)-3B, speed on | 0.577 |
| SCR-native-7B | 0.712 [0.637, 0.773] |
| R0-C2-7B | 0.708 [0.623, 0.777] |
| R3(a)-7B | 0.686 [0.599, 0.765] |

| Paired difference | Estimate [95% CI] |
|---|---|
| SCR-probe-3B − R0-C2-3B | **+0.160 [+0.057, +0.258]** |
| SCR-probe-3B − SCR-native-3B | **+0.085 [+0.021, +0.150]** |
| SCR-probe-3B − R3(a)-3B | **+0.147 [+0.061, +0.221]**; closure toward R1 **0.91** [0.51, 1.46] |
| R1 − SCR-probe-3B | +0.015 [−0.050, +0.089] |
| SCR-probe-3B − G6 (post hoc) | **−0.109 [−0.174, −0.059]** |
| SCR-native-7B − R0-C2-7B | +0.004 [−0.058, +0.058] |
| R1 − SCR-native-7B | +0.065 [+0.013, +0.128] |

**What it shows:**
- **On PIE with 3B, the soft-cue route works.**
  - It beats the direct prompt by +0.160.
  - It closes 91% of the gap between the frozen cue reader R3(a) and true cues; R1 is only +0.015 ahead, not clear.
  - For comparison, the same probe cues sent through sentences *lowered* the VLM's prediction (§21.4: P1 −0.082).
- **The reader's weights follow the data.** Walking, signal and crosswalk get positive weights. Looking gets a negative weight in every reader, which matches PIE: pedestrians who look at the car cross slightly *less* often. The VLM's text route gets this sign wrong (§7.10).
- **Geometry stays far ahead.** Even the speed-free box-only G6 beats SCR-probe-3B by about 0.10. The SCR repairs the cue route; it does not beat box tracking on PIE.

### 23.2 Pre-registered tests (Holm within family)

| Test | Estimate [95% CI] | Holm p | Outcome |
|---|---|---|---|
| **H1** SCR-probe-3B − R0-C2-3B, phase-stratified (5 position bins) | **+0.222 [+0.094, +0.308]** | **0.0015** | Holds as computed; but see SC-02 below |
| **H2** SCR-native-7B − R0-C2-7B, phase-stratified | −0.006 [−0.076, +0.044] | 0.59 | Fails |
| **H3** SCR-native-7B − R3(a)-7B, full test | +0.026 [−0.012, +0.062] | 0.19 | Fails (closure 0.29 [−0.20, 0.77]) |
| **H4** JAAD: SCR-anchored-3B − SCR-native-3B, non-inferiority at −0.03 | −0.056 [**−0.119**, +0.004] | – | Fails |

**The phase control failed its own sanity check (SC-02).**
- The prereg expected geometry to drop sharply when crossers and non-crossers are compared only within the same track-position bin. It did under true phase-matched re-sampling (0.931 → 0.756, §16).
- Instead, G *rose* (0.931 → 0.964), and G6 also stayed high (0.899).
- Stratifying on the existing windows keeps what geometry exploits, so H1 does **not** show that the SCR gain survives the phase artefact.
- **What H1 does support:** the gain is not explained by crossers and non-crossers sitting at different *relative positions* in their tracks.
- Within every position bin, SCR-probe-3B stays at 0.77–0.87. R0-C2-3B falls from 0.71 in the earliest bin to 0.37 in bin 3.

**7B (H2, H3): a soft reader on 7B's own scores does not repair its readout.**
- 7B's scene scores rank well (AUC 0.91–0.93, §19.4), but a linear reader on its five native scores is no better than the direct prompt or R3(a).
- **This is weak evidence either way.** The reader could only be fitted on PIE val (239 tracks, 11 clips). One val clip has no crossers, so the pre-registered C selection fell back to the most shrunk reader (SC-01). Post hoc refits were worse, not better.
- Fitting on PIE train would need 7B perception on train: about 12 GPU-h, not run.

**JAAD (H4): the repair does not transfer.** All readers are PIE-fitted and applied unchanged.

| JAAD test | AUC |
|---|---|
| R1 (true cues) | 0.745 |
| SCR-native-3B | 0.655 |
| R0-C2-3B | 0.630 |
| SCR-anchored-3B | 0.599 |
| SCR-probe-3B | 0.562 |
| G | 0.486 |

- **The frozen probe's crosswalk fails on JAAD** (§21.7), and the PIE-fitted reader leans on it.
- **Anchoring the probe to the native score recovers part of the loss.** SCR-anchored-3B − SCR-probe-3B = +0.036 [+0.003, +0.073], and the anchored crosswalk is +0.068 over the frozen probe.
- **But it stays below the native reader** (−0.056). On PIE, anchoring costs nothing: the anchored probes equal the frozen ones on every cue.
- The val-selected λ sits at the top of the grid for walking and signal. The grid was not extended after seeing JAAD (SC-03).

### 23.3 Small pedestrians (PIE test, box-height tercile)

| | small (169) | mid (209) | large (316) |
|---|---|---|---|
| SCR-probe-3B | 0.650 | 0.708 | **0.843** |
| SCR-native-3B | 0.506 | 0.647 | 0.759 |
| R0-C2-3B | 0.637 | 0.626 | 0.565 |
| R1 | 0.698 | 0.754 | 0.813 |

- **The SCR gain over the direct prompt sits in large pedestrians** (0.843 against 0.565). For small pedestrians the two are about equal.
- The probe still helps small pedestrians relative to native scores (0.650 against 0.506), as in §21.1.

### 23.4 Phase-matched follow-up (GPU; pre-registered addendum, result pending)

- **Why:** SC-02 left H1's reading open. Only re-sampled windows can settle it.
- **Design (`../scr/prereg_scr_pm.md`, commit `3c010c7`, frozen before any pass):**
  - crossers keep their S1 windows; 494 non-crossers get windows re-sampled to match the crossers' track phase;
  - 12 Qwen-3B passes per window (probe passes, native passes, R0-C2);
  - 10 anchor tracks re-scored at their unchanged windows, to check that the new kernel reproduces S1;
  - primary test: AUC(SCR-probe-3B) − AUC(R0-C2-3B) on the phase-matched set (694 tracks, 197 crossers), one-sided, holds if the 95% lower bound is above 0.
- **Already known, VLM-free (seen when the addendum was written):**

  | Reader | S1 windows | Phase-matched |
  |---|---|---|
  | G | 0.931 | 0.756 |
  | G6 (box only) | 0.871 | 0.702 |
  | Speed only | 0.889 | 0.823 |
  | R1 | 0.777 | 0.729 |

  The phase artefact sits mainly in the box features, not in ego speed.
- **Run (12 Dec 2026):** 6,048 / 6,048 passes, 0 NaN, 0 non-finite features, hooks exact.
- **Stopped at data check 3 (SC-06).** 2 of 120 anchor passes miss the 2e-2 tolerance, by 0.02008 and 0.02007; every other anchor pass is within 0.018.
  - As the prereg requires, no result has been computed past the check.
  - Whether to proceed is a user decision (compare PR-12b/PR-15, the device-specific two-valued passes).

### 23.5 What the soft-cue route shows

| Pre-registered reading | Status |
|---|---|
| "The soft-cue route beats asking the VLM directly, even with the phase artefact controlled" | **Only partly.** On PIE with 3B, a soft reader on probe scores beats the direct prompt (+0.160 full; +0.222 within position bins) and closes 91% of the gap to true cues. "Phase artefact controlled" is not established (SC-02); the phase-matched run (§23.4) is pending. It does not replicate on 7B |
| "Scale moves the failure to the readout; a soft reader on the model's own scores repairs it" (H3) | **Not supported**, with the 7B evidence limited by the val-only fit (SC-01) |
| "Anchoring preserves transfer" (H4) | **Not supported.** The repair is PIE-specific |

**In plain words:**
- **The cue information that the probe study found (§21) can be used for crossing prediction**, but only by a reader fitted to the continuous scores, not through yes/no sentences into the VLM.
- **That repair is specific to 3B, its probes and PIE.** It does not carry over to 7B's own scores or to JAAD.
- **It does not beat geometry.** On PIE, box tracking alone remains the strongest predictor.

---

## 24. Window-timing audit: a box-only sequence model on standard and phase-matched PIE test (exploratory)

**Tag: exploratory, descriptive. Not pre-registered as a test for this comparison.** The numbers come from the CueGraph pilot (`../cuegraph/`), a CPU-only pilot for a separate method study. That study stopped under its own frozen rule (E1, CG-06). The comparison reported here was a secondary analysis in that pilot (CG-03), and no decision rule used it.
- **Pre-registration of the pilot:** `../cuegraph/prereg_cuegraph_pilot.md` (commit `4594cd2`, before any fit).
- **Results:** `../cuegraph/results_pilot.md`, `../cuegraph/results_pilot.json` (commit `381c68b`).
- **Deviations:** CG-01 to CG-06 in `../cuegraph/deviations_cuegraph.md`.

**Why this matters for the audit.** §16 showed that geometry drops when non-crossers' windows are re-sampled to match the crossers' track phase (G 0.931 → 0.756). This section asks the same question with a stronger box model, and adds Qwen-3B vision features.

**Models (all trained on PIE train only, 5 seeds, clip-grouped cross-fitting; none uses ego speed as an input):**

| Model | Input |
|---|---|
| **Box-only GRU** | the per-frame box sequence (6 numbers per frame: centre, size, frame-to-frame change), GRU with 32 units |
| G6 (logistic) | paper 1's 6 box summary numbers (§23.1), for reference |
| Box + vision | the box sequence plus Qwen2.5-VL-3B vision-encoder features (person and scene crops, PCA to 64 per frame), small transformer |
| Vision + concepts + full frame | as above, plus heads that predict the five annotated cues from the features, plus the full-frame view |

The vision features are the frozen 3B encoder outputs from the probe study (§21). The phase-matched windows and their features come from the SCR follow-up run (§23.4): crossers keep their S1 windows, and the 494 non-crossers get windows re-sampled to the crossers' track phase (694 tracks, 197 crossers).

| Model | Standard PIE test | Phase-matched PIE test |
|---|---|---|
| **Box-only GRU** (no vision, no speed) | **0.935** [0.901, 0.966] | **0.571** [0.515, 0.619] |
| G6 (logistic, box summary) | 0.871 [0.834, 0.903] | 0.702 [0.616, 0.776] |
| Box + vision | 0.815 [0.761, 0.859] | 0.727 [0.655, 0.784] |
| **Vision + concepts + full frame** | 0.888 [0.839, 0.932] | **0.785** [0.714, 0.841] |

| Paired difference (phase-matched) | Estimate [95% CI] |
|---|---|
| Box + vision − box-only GRU | **+0.156 [+0.098, +0.217]** |

On standard test the same difference runs the other way: −0.120 [−0.157, −0.089].

**What it shows:**
- **A model with no vision and no ego speed reaches 0.935 on standard PIE test**, as high as full geometry with speed (G 0.931) and well above the 6-number G6 (0.871). Once window timing is matched, it falls to 0.571, close to chance.
- **So PIE's headline numbers are largely the window-sampling artefact,** not only ego speed. §23.4 already showed that the artefact sits mainly in the box features; a sequence model exploits it more fully than the 6-number G6.
- **Visual and semantic information is what survives the timing control.** Every model with vision features keeps 0.71–0.79 on the phase-matched set, while the box-only GRU loses 0.36. This is the most direct support so far for the premise that perception matters for this task.

**Caveats:**
- **The phase-matched windows come from the SCR follow-up held at SC-06** (§23.4). That hold concerns two prompt-score anchor passes. The vision features themselves reproduce S1 at the 10 anchor tracks (mean abs diff 3.6e-4, max 0.0625 against a feature scale of 0.65; CG-03).
- **Not pre-registered as a primary test for this comparison.** It is reported as exploratory.
- **The box sequence partly encodes ego motion (CG-05).** Frame-to-frame sideways box motion correlates with ego speed (Spearman 0.32–0.50). Within ego-speed terciles of PIE test (post hoc) the box-only GRU still scores 0.81–0.88, so timing explains more of its lead than speed does.
- **Transfer to JAAD is near chance for every model here** (0.54–0.57, all intervals include 0.5), consistent with §17 (G 0.486 on JAAD).
- These are not VLM prompt routes: the models read the 3B vision encoder's features directly and are not comparable to the setups in §5.

---

## 25. Second model family: InternVL3-2B and InternVL3-8B on PIE test and JAAD, step by step

**Tag: frozen replication with a second model family (InternVL3-2B and InternVL3-8B).**
- **Models:**
  - InternVL3-8B, revision `853e3a79`, 2×T4.
  - InternVL3-2B, revision `89915501`, one T4 per worker.
  - Both use 448 px tiles, 256 image tokens per tile, and the `internvl2_5` chat template.
  - The score is s = log P(Yes) − log P(No), with Yes/No token ids 9454/2753, averaged over the YN and NY answer orders.
- **Freeze addenda:** `../internvl/frozen_8B.json`, `../internvl/frozen_2B.json` and `../internvl/freeze_addendum_{8B,2B}.md` (commit `aceac79`). They were written from PIE val only, before any InternVL test score was opened (IV-10).
  - **Views:** chosen on each model's own val. Both models pick person / person / full / full / full, the same as Qwen-7B.
  - **Combiners:** refitted on val, as for Qwen-7B.
  - **Unchanged from Qwen:** prompts, cues, the control rule, the U30 cut-off, the analysis code (`src/analysis.py`, sha `c5abcf19`, last changed in `48b16c8`) and the outcome rules.
- **Sources of every number:**
  - the full write-up `../internvl/results_internvl.md`, which this section reproduces;
  - `../internvl/study_{8b,2b}/analysis_test.{md,json}` (PIE test).
  - `../internvl/jaad_ivl/{8b,2b}/results/results_jaad.json` (JAAD).
  - `../internvl/addons/a1_result_*.json`, `a2_result_*.json` and `cross_model.{md,json}`.
  - All were run on 13 Dec 2026 (IV-12).
  - The frozen script writes the title "(Qwen2.5-VL-3B)" into `analysis_test.md`. That string is hard-coded; the content is InternVL.
- **Test set:** the same 694 tracks, 197 crossers and 19 clips as the Qwen studies.
- **Run health:** every run finished with 0 NaN, 0 retries and determinism 0.0 (§25.14).

In every table, **Q3B** and **Q7B** are the frozen Qwen results (§7, §17, §19 and §20).

### 25.1 Model-free references (unchanged)

G (geometry) = **0.931**, R1 (true cues, logistic) = **0.777** and R1-full = 0.952, as in every study.

### 25.2 Can the model use correct cues? (R2)

| | I8 | I2 | Q7B | Q3B |
|---|---|---|---|---|
| **R2**, VLM + true cues, speed on | **0.768** [0.71, 0.81] | **0.734** [0.68, 0.78] | 0.782 | 0.680 |
| R2, speed off | 0.619 [0.57, 0.67] | 0.672 [0.62, 0.72] | 0.706 | 0.694 |
| **Gap R1 − R2** (speed off) | **+0.158 [+0.08, +0.24]** | **+0.105 [+0.04, +0.17]** | +0.071 [+0.00, +0.14] | +0.083 [+0.02, +0.15] |

**What it shows:**
- **Both InternVL models use the speed sentence, as Qwen-7B does.** Speed lifts R2 by +0.15 for the 8B and +0.06 for the 2B.
- **Without speed, the gap to the supervised model is the largest of the four models.** For the 8B it is about twice Qwen's: the model's own reading of what the five cues mean is further from PIE's than Qwen's is.

### 25.3 Does the model use its own perceived cues? (R4, R3)

| | I8 | I2 | Q7B | Q3B |
|---|---|---|---|---|
| **R4**, VLM + own perceived cues, speed on | **0.775** [0.70, 0.83] | **0.572** [0.49, 0.64] | 0.742 | 0.577 |
| R4, speed off | 0.568 [0.51, 0.63] | 0.544 [0.47, 0.62] | 0.593 | 0.585 |
| **R3**, supervised model on perceived cues | **0.609** [0.54, 0.68] | **0.614** [0.54, 0.68] | 0.686 | 0.614 |

**What it shows:**
- **The 8B's two-step route is as good with its own perceived cues as with the true cues** (R4 0.775 against R2 0.768).
  - Most of that comes from speed: without the speed sentence, R4 falls to 0.568.
- **The 2B's two-step route behaves like Qwen-3B's** (0.572 against 0.577).
- **R3 is about 0.61 for both InternVL models, the same as Qwen-3B.**
  - So a supervised reader on InternVL's perceived cues is no better than on Qwen-3B's, even though the 8B ranks every scene cue better (§25.4).
  - The two R3 score vectors are different (correlation 0.37); the equal AUCs are a coincidence.

### 25.4 How well does the model see each cue?

| Cue | Frozen view | AUC I8 | AUC I2 | AUC Q7B | AUC Q3B | Yes I8 | Yes I2 | Yes Q7B | Yes Q3B | Truly yes |
|---|---|---|---|---|---|---|---|---|---|---|
| walking | person crop | **0.829** [0.79, 0.86] | 0.803 [0.76, 0.84] | 0.800 | 0.771 | 54% | 66% | 38% | 67% | 31% |
| looking | person crop | 0.650 [0.60, 0.69] | 0.704 [0.65, 0.75] | 0.635 | 0.660 | 4% | **0%** | 1% | 4% | 26% |
| crosswalk | full frame | **0.944** [0.90, 0.97] | 0.885 [0.83, 0.94] | 0.907 | 0.882 | 68% | **34%** | 3% | 79% | 76% |
| signal | full frame | **0.943** [0.90, 0.98] | 0.909 [0.87, 0.95] | 0.934 | 0.841 | 73% | 76% | 9% | 50% | 75% |
| intersection | full frame | **0.950** [0.91, 0.98] | 0.928 [0.86, 0.98] | 0.911 | 0.835 | 88% | 84% | 69% | 95% | 75% |

Brier scores against the base-rate Brier, I8 / I2:

| Cue | I8 | I2 | Base rate |
|---|---|---|---|
| walking | 0.222 | 0.317 | 0.215 |
| looking | 0.182 | 0.224 | 0.190 |
| crosswalk | 0.097 | 0.292 | 0.185 |
| signal | 0.090 | 0.087 | 0.188 |
| intersection | 0.101 | 0.090 | 0.187 |

**Ranking vs calibration:**
- **The 8B is the best perceiver of the four models on every cue except looking.** Its scene cues reach AUC 0.94–0.95, and its yes-rates for crosswalk, signal and intersection sit close to the truth.
  - Unlike Qwen-7B, its scene-cue scores are not stuck on "no".
- **Walking is over-called by every model except Qwen-7B.** The 8B says yes 54% of the time and the 2B 66%, against 31% true. Both InternVL Brier scores for walking are no better than the base rate.
- **Looking is close to never "yes"** (8B 4%, 2B 0%), as for Qwen.
- **The 2B under-calls crosswalk** (34% against 76%) but ranks it well (0.885).
- **Apparent scale:** perception is again worse for small pedestrians. Small vs large for the 8B:

| Cue | Small | Large |
|---|---|---|
| walking | 0.744 | 0.884 |
| signal | 0.868 | 0.988 |
| intersection | 0.800 | 0.988 |

### 25.5 The traffic-control cue

Perceived control accuracy is **0.91** for the 8B and **0.90** for the 2B (Q3B and Q7B: see §7.5 and §19.5).

| True control | I8 perceived none / sign / signal | I2 perceived none / sign / signal |
|---|---|---|
| none (168) | 143 / 6 / 19 | 133 / 0 / 35 |
| sign (6) | 3 / 2 / 1 | 5 / 1 / 0 |
| signal (520) | 24 / 9 / **487** | 23 / 5 / **492** |

**What it shows:** both InternVL models find the signal at signal-controlled crossings about 94% of the time. Qwen-7B said "no control" at 86% of them.

### 25.6 The pre-registered estimands

| Estimand | I8 | I2 | Q7B | Q3B |
|---|---|---|---|---|
| **P1 (primary)**: R2 − R4, speed on | **−0.007 [−0.06, +0.05]** | **+0.162 [+0.10, +0.24]** | +0.041 [−0.03, +0.10] | +0.103 [+0.03, +0.18] |
| **S1 (supporting)**: R1 − R3 | **+0.168 [+0.13, +0.20]** | **+0.163 [+0.12, +0.20]** | +0.091 [+0.03, +0.15] | +0.163 [+0.07, +0.25] |
| Gap R1 − R2 (speed off) | +0.158 [+0.08, +0.24] | +0.105 [+0.04, +0.17] | +0.071 [+0.00, +0.14] | +0.083 [+0.02, +0.15] |
| R4 − R0 (cue-mediated gain) | +0.292 [+0.22, +0.35] | +0.202 [+0.14, +0.27] | −0.035 [−0.09, +0.03] | −0.181 [−0.27, −0.06] |
| P1 in U30 | +0.001 [−0.10, +0.09] | +0.182 [+0.10, +0.26] | +0.062 [−0.08, +0.22] | +0.065 [−0.06, +0.21] |

**What it shows:**
- **S1 is large and clear for both InternVL models.** It is the same size as Qwen-3B's and larger than Qwen-7B's. A supervised reader loses about 0.17 AUC when it gets each model's perceived cues instead of the true ones.
- **Whether that perception cost reaches the VLM's own answer (P1) depends on the model.** It does for the 2B (+0.162, the largest of the four), and not for the 8B (−0.007).
  - The 8B's own two-step answer is no worse with its perceived cues than with true cues. Its scores carry enough of the right information for its own reading, even where a supervised reader on the binary cues loses accuracy.

### 25.7 Which perceived cue costs most? (swap ablation, supervised diagnostic)

Each value is the R3 AUC with one perceived cue replaced by its true value.

| Swap | I8 | I2 | Q7B | Q3B |
|---|---|---|---|---|
| all perceived | 0.609 | 0.614 | 0.686 | 0.614 |
| + true walking | **0.777 (+0.168)** | **0.788 (+0.174)** | 0.793 (+0.107) | 0.727 (+0.112) |
| + true looking | 0.608 (−0.001) | 0.615 (+0.001) | 0.688 (+0.002) | 0.617 (+0.003) |
| + true intersection | 0.634 (+0.025) | 0.637 (+0.023) | 0.701 (+0.015) | 0.627 (+0.013) |
| + true control | 0.655 (+0.046) | 0.635 (+0.021) | 0.702 (+0.016) | 0.684 (+0.070) |

**What it shows:**
- **Walking is the costliest cue again, in both InternVL models**, and more costly than in Qwen (+0.17 against +0.11).
- Giving the supervised reader the true walking label alone brings it back to the R1 level (0.777–0.788).
- So the diagnosis "walking perception is where the cost sits" holds across both model families.

**By apparent size** (P1 by tercile):

| Tercile | I8 | I2 | Q7B | Q3B |
|---|---|---|---|---|
| smallest | +0.052 [−0.04, +0.15] | **+0.272 [+0.14, +0.43]** | +0.177 [+0.03, +0.30] | +0.173 [+0.01, +0.31] |
| largest | −0.034 [−0.09, +0.03] | +0.091 [+0.02, +0.16] | −0.032 [−0.11, +0.05] | +0.047 [−0.04, +0.14] |

- **The 2B's P1 concentrates in the smallest pedestrians, as in both Qwen models.** The 8B has no clear P1 in any tercile.

### 25.8 How does the model use each cue? (cue-flip)

Δs is the change in the crossing score when one cue in the R2 prompt is flipped. The data direction is the GBT partial dependence on PIE train.

| Cue | I8, speed on | I2, speed on | Q7B | Q3B | Data direction |
|---|---|---|---|---|---|
| walking | +0.530 | +0.330 | +0.847 | +0.429 | +0.296 |
| **looking** | **+1.771** | **+0.739** | +1.151 | +0.117 | **−0.015** |
| intersection | +0.245 | +0.224 | −0.095 | −0.010 | +0.131 |
| control 1 − 0 | +1.075 | +0.683 | +0.360 | +0.279 | +0.540 |
| control 2 − 1 | +0.029 | +0.036 | −0.271 | +0.007 | −0.333 |

**What it shows:**
- **"Looking means crossing" appears again in both InternVL models.** In the 8B it is the strongest of all four models: flipping "looking" to yes raises the crossing score by 1.77 log-odds, while in PIE looking carries no crossing information.
- **Both InternVL models treat a signal as slightly more "crossing" than a sign.** In PIE the opposite holds (−0.333); Qwen-7B has the data's sign (−0.271).
- **Unlike both Qwen models, InternVL reads intersection in the data's direction** (+0.25 and +0.22 against +0.131).

### 25.9 Two-step route vs asking directly (R0), and what cues add to geometry

| | I8 | I2 | Q7B | Q3B |
|---|---|---|---|---|
| R0 C1 (video + speed) | **0.483** [0.43, 0.55] | **0.369** [0.30, 0.44] | 0.777 | 0.757 |
| R0 C2 (video only) | 0.519 [0.45, 0.59] | 0.409 [0.34, 0.47] | 0.708 | 0.602 |
| R4 − R0 | +0.292 [+0.22, +0.35] | +0.202 [+0.14, +0.27] | −0.035 [−0.09, +0.03] | −0.181 [−0.27, −0.06] |
| VLM R4 over G | +0.004 [+0.00, +0.01] | +0.001 [−0.00, +0.00] | +0.005 [+0.00, +0.01] | +0.005 [+0.00, +0.01] |

**What it shows:**
- **Asked directly, neither InternVL model ranks crossers above non-crossers.** The 8B is at chance and the 2B is below chance, as already seen on val (C1 0.452 and 0.298) and noted in the addenda before test.
- **Going through cues helps a lot for InternVL** (+0.20 to +0.29), the reverse of Qwen, where asking directly was as good (Q7B) or better (Q3B).
- **As for Qwen, no VLM score adds more than about 0.01 AUC on top of geometry** on the full set.

### 25.10 Add-on A1, the walking sentence

C0 is the R0-C2 prompt. T1 adds the sentence "The pedestrian is walking." or "The pedestrian is standing still." from the track's own annotated walking label. TS takes the label from another track in the same clip (seed 0 primary). TF uses the flipped label.

| | I8 | I2 | Q3B (WP-24) |
|---|---|---|---|
| C0 AUC | 0.519 | 0.409 | 0.602 |
| T1 AUC | 0.628 | 0.568 | 0.679 |
| **T1 − C0** | **+0.110 [+0.07, +0.15]**, Holm p 0.001 | **+0.159 [+0.10, +0.23]**, Holm p 0.001 | +0.078 [+0.04, +0.12], Holm p 0.001 |
| **T1 − TS** | **+0.117 [+0.06, +0.19]**, Holm p 0.001 | **+0.127 [+0.06, +0.21]**, Holm p 0.001 | +0.114 [+0.05, +0.19] |
| TF − C0 (diagnostic) | −0.157 [−0.24, −0.07] | −0.136 [−0.20, −0.07] | −0.259 |
| TS − C0 (diagnostic) | −0.008 [−0.05, +0.03] | +0.032 [−0.01, +0.06] | −0.036 |

**What it shows:**
- **The direct answer responds to a correct walking statement in both InternVL models**, and the gain is specific to the track's own label: a same-clip donor label gives nothing, and the flipped label hurts.
- **The walking-statement result holds across model families.**
- The Q3B column is recomputed from the walk-pilot Stage 4c passes with the same script. It is identical to WP-24, which is the check on the script.
- The test label shuffles were made for this add-on by the walk pilot's within-clip rule (IV-12).

### 25.11 Add-on A2, the soft-cue reader on native scores (descriptive)

The SCR-native reader is a logistic regression on the five native cue scores. As for SCR-native-7B it is fitted on PIE val, and SC-01 applies: one val clip has no crossers, so the C choice falls back to the smallest value.

| | I8 | I2 | Q7B (SCR study) |
|---|---|---|---|
| SCR-native AUC | 0.662 [0.58, 0.75] | 0.628 [0.53, 0.72] | 0.712 [0.64, 0.77] |
| SCR-native − R0 C2 | **+0.143 [+0.07, +0.23]** | **+0.219 [+0.13, +0.30]** | +0.004 [−0.06, +0.06] |
| SCR-native − R3(a) | +0.053 [−0.00, +0.11] | +0.013 [−0.03, +0.06] | +0.026 [−0.01, +0.06] |
| Test cross-fitted reader | 0.619 | 0.682 | 0.577 |
| JAAD test: SCR-native AUC | 0.656 [0.54, 0.75] | 0.603 [0.49, 0.71] | 0.571 [0.45, 0.68] |
| JAAD test: SCR-native − R0 C2 | +0.045 [−0.09, +0.16] | +0.074 [−0.05, +0.19] | −0.042 [−0.18, +0.09] |
| JAAD test: SCR-native − R3(a) | −0.041 [−0.14, +0.05] | −0.058 [−0.20, +0.08] | −0.056 [−0.14, +0.03] |

**What it shows:**
- **For InternVL, reading the native cue scores softly is far better than asking directly**, because asking directly fails.
- **It is not clearly better than the frozen binary cues (R3)** for either model, as for Qwen-7B.
- The Q7B column is reproduced by the same script and matches `scr_results.json`.
- **On JAAD the PIE-val reader does not beat asking directly or the binary cues for any model**; all three JAAD differences include 0.

### 25.12 Outcome under the frozen rules

| | I8 | I2 | Q7B | Q3B |
|---|---|---|---|---|
| Perception cost (P1 lower > 0) | no | **yes** | no | yes |
| Cue-use cost (R1 − R2 speed off, lower > 0) | **yes** | **yes** | yes | yes |
| **Outcome row** | **B** | **C** | B | C |

**What it means:**
- **The two families split by size in the same way.**
  - The small models (Q3B, I2) show both costs (row C).
  - The larger models (Q7B, I8) show only the cue-use cost (row B).
- **S1 and walking as the costliest perceived cue repeat in all four models**, so the perception diagnosis is not Qwen-specific.
- Whether that cost also reaches the VLM's own two-step answer depends on the model.
- **Robustness:**
  - Leave-one-clip-out P1 ranges are +0.127 to +0.174 (I2) and −0.025 to +0.009 (I8).
  - Determinism δ = 0 for both models.
  - The frozen D24 line prints "FRAGILE" for the 8B only because its P1 CI already includes 0; the worst-case change is 0.0000.

### 25.13 JAAD (strict transfer)

Same steps as Qwen-7B (S7-27, S7-31):
- calibration fitted on each model's PIE val (`calib.py fit`);
- JAAD-tuned parameters from JAAD val;
- R4 from the test and val perception.

| | I8 | I2 | Q7B | Q3B |
|---|---|---|---|---|
| P1(a) | +0.038 [−0.04, +0.12], Holm p 1.00 | +0.081 [−0.03, +0.19], Holm p 0.99 | +0.046 [−0.06, +0.15], Holm p 1.00 | +0.102 [−0.00, +0.20], Holm p 0.46 |
| S1(a) | +0.048 [−0.05, +0.14], Holm p 1.00 | +0.083 [−0.01, +0.18], Holm p 0.80 | +0.118 [+0.01, +0.22], Holm p 0.17 | +0.080 [−0.03, +0.18], Holm p 0.60 |
| Cue-use gap R1 − R2 (speed off) | +0.120 [+0.02, +0.23] | +0.092 [−0.01, +0.20] | +0.203 [+0.08, +0.34] | +0.036 [−0.06, +0.15] |
| Outcome row | B | none | B | none |

**2B on JAAD (206 test tracks, 132 crossers, 93 clips):**
- R2 0.696, R4(a) 0.615, R1 0.745, R3(a) 0.661.
- G is 0.486 here: geometry does not transfer.
- Walking perception (person crop) has AUC 0.904. Looking stays near "never yes" (1.5%).
- **No estimand clears Holm correction, so the outcome is "none", as for Qwen-3B.**

**8B on JAAD (same 206 tracks):**
- R2 0.697, R4(a) 0.659, R1 0.745, R3(a) 0.697; R0 C1 0.593, C2 0.611.
- Walking perception (person crop) has AUC 0.891. Looking is again near "never yes" (5.8%), and signal/full is weak (AUC 0.617).
- **Row B, as for Qwen-7B.** It comes only from the cue-use gap R1 − R2 (speed off) = +0.120 [+0.02, +0.23], the frozen rule's second input. P1(a) and S1(a) both include 0 (Holm p 1.00).
- The looking cue flip is again large and against the data direction (+1.32 against −0.057 in JAAD train).
- **So the JAAD outcome rows repeat the PIE split by size:** the larger models (Q7B, I8) give B and the smaller ones (Q3B, I2) give none. On JAAD no model shows a perception cost that survives Holm correction.

### 25.14 Technical health of every run

Every run below has exit code 0 and 0 missing jobs.

| Run | Passes | NaN | Retries | Determinism max \|Δs\| | GPU-h | Min answer mass | Time guard |
|---|---|---|---|---|---|---|---|
| I8_VD3 | 4780/4780 | 0 | 0 | 0.0 | 8.38 | 0.989 | no |
| I8_VCR0 | 6692/6692 | 0 | 0 | 0.0 | 2.08 | 0.964 | no |
| I8_VR4 | 956/956 | 0 | 0 | 0.0 | 0.12 | 0.977 | no |
| I8_TD3a / b / c | 4620 / 4620 / 4640 | 0 | 0 | 0.0 | 7.85 / 8.68 / 7.68 | 0.986 | no |
| I8_TC | 16656/16656 | 0 | 0 | 0.0 | 1.01 | 0.964 | no |
| I8_TR0A1 + top | 5434 + 118 = 5552 | 0 | 0 | 0.0 (top) | 10.51 + 0.30 | 1.000 | main run yes (IV-09) |
| I8_TR4 | 2776/2776 | 0 | 0 | 0.0 | 0.20 | 0.964 | no |
| I8_JP / JV / JR4 | 4120 / 7360 / 11184 | 0 | 0 | 0.0 | 7.13 / 3.55 / 0.61 | 0.964 | no |
| I8_JTR | 2230/2230 | 0 | 0 | 0.0 | 3.91 | 0.996 | no |
| I2_VD3 | 4780/4780 | 0 | 0 | 0.0 | 2.00 | 0.497 | no |
| I2_VCR0 | 6692/6692 | 0 | 0 | 0.0 | 0.48 | 0.976 | no |
| I2_VR4 | 956/956 | 0 | 0 | 0.0 | 0.05 | 0.981 | no |
| I2_TD3a / b / c | 4620 / 4620 / 4640 | 0 | 0 | 0.0 | 2.23 / 2.00 / 1.98 | 0.600 | no |
| I2_TC | 16656/16656 | 0 | 0 | 0.0 | 0.20 | 0.976 | no |
| I2_TR0A1 | 5552/5552 | 0 | 0 | 0.0 | 2.45 | 0.999 | no |
| I2_TR4 | 2776/2776 | 0 | 0 | 0.0 | 0.07 | 0.976 | no |
| I2_JP / JV / JTR / JR4 | 4120 / 7360 / 2230 / 11184 | 0 | 0 | 0.0 | 1.88 / 0.87 / 0.95 / 0.15 | 0.726 | no |

The lowest answer masses (2B, about 0.5–0.75) are in signal/full and crosswalk perception passes; the median 2B mass there is above 0.92. This was recorded at freeze and nothing was changed because of it.

### 25.15 Deviations

IV-01 to IV-14 are in `../internvl/deviations_internvl.md` (full list in §25.16). The ones that touch Stage 3:
- **IV-09:** the 8B R0 top-up.
- **IV-11:** the post-freeze runs and the JAAD wrappers.
- **IV-12:**
  - the single R0-only file for `--r0`;
  - the JAAD `final` command;
  - the test label shuffles for A1;
  - the A1 and A2 scripts, each checked against an existing result.
- **IV-13, IV-14:** the queue re-pushes (I8_JTR twice).

None changes a prompt, an estimand or a rule.

### 25.16 Deviation list (IV-01 to IV-14)

| # | Short description |
|---|---|
| IV-01 | Frame input: the frozen InternVL path of `sor_score.py` (protocol D13) is used as is; 448 px tiles, preprocessing logged |
| IV-02 | 8B loaded with an explicit two-GPU device map instead of `device_map="auto"`; the 2B sits on one GPU |
| IV-03 | Stage 0 text-only check used the frozen 3B val R4(a) prompts only to test the text path |
| IV-04 | Kaggle accounts restricted by the user (one account at its weekly GPU cap) |
| IV-05 | User instruction to run PIE and JAAD for both models; only pre-freeze runs were opened before the addenda |
| IV-06 | A1 shares the PIE test R0 run (TR0A1): C0 is the R0-C2 job, PT-walk / PT-stand add the walk-pilot sentence |
| IV-07 | 2B runs two worker processes per kernel (one per T4); 8B one process over both GPUs |
| IV-08 | Accounts used for InternVL runs, per user instruction |
| IV-09 | Three queued runs deleted and re-pushed unchanged; 8B R0 topped up after the time guard (I8_TR0A1_top) |
| IV-10 | Freezes written from PIE val only (commit `aceac79`) |
| IV-11 | Post-freeze runs: PIE test R4(a), JAAD train perception, JAAD R4; JAAD wrapper `analysis_ivl.py` |
| IV-12 | Stage 3 steps: R0-only file for `--r0`, JAAD `final` command, test label shuffles, A1 and A2 scripts checked against existing results |
| IV-13 | Queue re-push of I8_TR4 and I8_JTR (user instruction) |
| IV-14 | Second queue re-push of I8_JTR (user instruction) |

None changes a prompt, an estimand or a rule.

### 25.17 Cross-model table (all four models)

PIE test (694 tracks, 19 clips) unless the row says JAAD; AUC with clip-bootstrap 95% CI. Source: `../internvl/addons/cross_model.md`.

| Row | Qwen2.5-VL-3B | Qwen2.5-VL-7B | InternVL3-2B | InternVL3-8B |
|---|---|---|---|---|
| G (geometry) | 0.931 [0.90, 0.96] | 0.931 [0.90, 0.96] | 0.931 [0.90, 0.96] | 0.931 [0.90, 0.96] |
| R1 oracle cues (supervised) | 0.777 [0.72, 0.83] | 0.777 [0.72, 0.83] | 0.777 [0.72, 0.83] | 0.777 [0.72, 0.83] |
| R0 C1 (video + speed) | 0.757 [0.66, 0.82] | 0.777 [0.68, 0.85] | 0.369 [0.30, 0.44] | 0.483 [0.43, 0.55] |
| R0 C2 (video) | 0.602 [0.52, 0.69] | 0.708 [0.62, 0.78] | 0.409 [0.34, 0.47] | 0.519 [0.45, 0.59] |
| R2 oracle cues to VLM (speed on) | 0.680 [0.60, 0.77] | 0.782 [0.73, 0.83] | 0.734 [0.68, 0.78] | 0.768 [0.71, 0.81] |
| R4 perceived cues to VLM (speed on) | 0.577 [0.50, 0.65] | 0.742 [0.69, 0.79] | 0.572 [0.49, 0.64] | 0.775 [0.70, 0.83] |
| R3 perceived cues (supervised) | 0.614 [0.54, 0.69] | 0.686 [0.60, 0.77] | 0.614 [0.54, 0.68] | 0.609 [0.54, 0.68] |
| P1 = R2 − R4 (speed on) | +0.103 [+0.03, +0.18] | +0.041 [-0.03, +0.10] | +0.162 [+0.10, +0.24] | -0.007 [-0.06, +0.05] |
| S1 = R1 − R3 | +0.163 [+0.07, +0.25] | +0.091 [+0.03, +0.15] | +0.163 [+0.12, +0.20] | +0.168 [+0.13, +0.20] |
| Cue-use gap R1 − R2 (speed off) | +0.083 [+0.02, +0.15] | +0.071 [+0.00, +0.14] | +0.105 [+0.04, +0.17] | +0.158 [+0.08, +0.24] |
| Outcome row (PIE test) | C | B | C | B |
| Walking perception AUC | 0.771 [0.72, 0.82] | 0.800 [0.77, 0.83] | 0.803 [0.76, 0.84] | 0.829 [0.79, 0.86] |
| Walking yes-rate (prevalence 31%) | 67% | 38% | 66% | 54% |
| Signal perception AUC | 0.841 [0.80, 0.89] | 0.934 [0.89, 0.97] | 0.909 [0.87, 0.95] | 0.943 [0.90, 0.98] |
| Signal yes-rate (prevalence 75%) | 50% | 9% | 76% | 73% |
| Looking cue flip Δs, speed on (data direction −0.015) | +0.117 | +1.151 | +0.739 | +1.771 |
| Walking swap gain (perceived→oracle walking) | +0.112 | +0.107 | +0.174 | +0.168 |
| P1, smallest-pedestrian tercile | +0.173 [+0.01, +0.31] | +0.177 [+0.03, +0.30] | +0.272 [+0.14, +0.43] | +0.052 [-0.04, +0.15] |
| P1, largest tercile | +0.047 [-0.04, +0.14] | -0.032 [-0.11, +0.05] | +0.091 [+0.02, +0.16] | -0.034 [-0.09, +0.03] |
| A1: T1 − C0 (walking sentence) | +0.078 [+0.04, +0.12], Holm p 0.001 | not run | +0.159 [+0.10, +0.23], Holm p 0.001 | +0.110 [+0.07, +0.15], Holm p 0.001 |
| A1: T1 − TS (label specificity) | +0.114 [+0.05, +0.19], Holm p 0.001 | not run | +0.127 [+0.06, +0.21], Holm p 0.001 | +0.117 [+0.06, +0.19], Holm p 0.001 |
| A2: SCR-native (val-fit) AUC | — | 0.712 [0.64, 0.77] | 0.628 [0.53, 0.72] | 0.662 [0.58, 0.75] |
| A2: SCR-native − R0 C2 | — | +0.004 [-0.06, +0.06] | +0.219 [+0.13, +0.30] | +0.143 [+0.07, +0.23] |
| A2: SCR-native − R3(a) | — | +0.026 [-0.01, +0.06] | +0.013 [-0.03, +0.06] | +0.053 [-0.00, +0.11] |
| JAAD outcome row | none | B | none | B |
| JAAD P1(a) | +0.102 [-0.00, +0.20], Holm p 0.46 | +0.046 [-0.06, +0.15], Holm p 1.00 | +0.081 [-0.03, +0.19], Holm p 0.99 | +0.038 [-0.04, +0.12], Holm p 1.00 |
| JAAD S1(a) | +0.080 [-0.03, +0.18], Holm p 0.60 | +0.118 [+0.01, +0.22], Holm p 0.17 | +0.083 [-0.01, +0.18], Holm p 0.80 | +0.048 [-0.05, +0.14], Holm p 1.00 |

### 25.18 Summary across the four models

**Holds in both families and at both sizes:**
- **A supervised reader loses clear AUC on each model's perceived cues** (S1 +0.09 to +0.17 on PIE test), and **walking is the costliest perceived cue** every time.
- **Perception is worse for small pedestrians.**
- **Each model's own reading of the true cues differs from PIE's** (gap R1 − R2, speed off, +0.07 to +0.16), and "looking means crossing" appears in three of the four models.
- **A correct walking sentence helps the direct answer** in every model where it was run (Q3B, I2, I8).
- **The outcome rows split by size, not by family:** C for the smaller models and B for the larger ones on PIE; none and B on JAAD.

**Differs between families:**
- **Asking directly:** Qwen ranks crossers well when asked directly (R0 C1 0.76–0.78), InternVL does not (0.37–0.48). So the two-step route helps InternVL a lot and Qwen not at all.
- **Scene-cue calibration:** InternVL's yes-rates for crosswalk and signal are close to the truth; Qwen-7B's are stuck on "no".
- **Intersection:** InternVL uses it in the data's direction; Qwen does not.

**Caveats:**
- The freeze addenda for InternVL were written after the Qwen test results were known; they fix only views and combiners from PIE val, and everything else is the Qwen protocol unchanged.
- The InternVL A1 and A2 add-ons, the test label shuffles and the JAAD `final` wrapper were added after freeze (IV-11, IV-12). Each script was checked against an existing Qwen result before use.
- The frozen analysis script writes the title "(Qwen2.5-VL-3B)" into the InternVL `analysis_test.md`; the string is hard-coded and the content is InternVL.
