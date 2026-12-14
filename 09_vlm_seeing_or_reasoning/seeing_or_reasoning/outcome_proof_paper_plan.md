# Outcome-proof paper plan: a diagnostic evaluation of zero-shot VLMs for pedestrian crossing prediction

**Principle.** Design the paper as a *measurement* paper, not a hypothesis-confirmation paper. Every number it reports answers a question someone in the field has, whatever its value. There are no kill gates on results. The only gates are **data validity** (labels, windows and crops correct), because invalid data is the one thing that cannot be published.

**Honest limit.** No design guarantees *acceptance*. What this design guarantees is that every outcome yields a **complete, reportable, publishable-in-principle** paper. Acceptance then depends on execution quality and venue fit (IEEE IV/ITSC, or an IV/ITSC workshop as the floor).

---

## 1. Title (works for any outcome)

**"Where Do Zero-Shot VLMs Fail at Pedestrian Crossing Prediction? A Ground-Truth-Anchored Diagnosis on PIE"**

## 2. Contributions that do not depend on results

These four exist whatever the numbers say:

| # | Contribution | Status |
|---|---|---|
| C1 | **Reality check of published zero-shot VLM PID results** against majority, always-cross and a 10-feature logistic regression (the constant-predictor identity in PedestrianQA, JAAD-beh prevalence) | Literature work done; numbers need PDF verification |
| C2 | **End-to-end audit on PIE**: blind / speed-only / pedestrian-masked / background-masked conditions, two open VLMs, threshold-free AUC | Val pilot done; one frozen test run needed |
| C3 | **Diagnostic decomposition**: per-cue perception AUC against PIE ground truth (person cues vs scene cues, full frame vs crop, by scale); oracle-cue prediction; cue-mediated prediction | To run |
| C4 | **Released protocol and data artefacts**: cue table, window lists, crop extractor, scorer, prompts. Anyone can drop in a new VLM and get the same diagnosis | Mostly built |

C1 + C2 alone already make a short negative-results paper (the fallback). C3 adds the explanation. C4 makes it reusable, which reviewers value in evaluation papers.

## 3. Every outcome and the paper it produces

Measured quantities (AUC with clip-cluster CIs):
- **P_person:** walking and looking perception.
- **P_scene:** crosswalk, signal, intersection.
- **R2:** oracle-cue prediction by the VLM.
- **R4:** cue-mediated prediction.
- **R0:** end-to-end.
- **R1:** supervised oracle-cue reference, *cues only*.

| Outcome | What the paper says | Why it is still interesting |
|---|---|---|
| **A. Perception-limited** (P low, R2 high) | "Open VLMs can predict crossing from correct cues but cannot see them; resolution (crop gain) is / is not the cause" | Tells builders to invest in perception front-ends, not prompting |
| **B. Prediction-limited** (P high, R2 low) | "VLMs see walking and crosswalks but cannot turn them into crossing judgements" | Tells builders that adding visual capacity will not help; reasoning or fine-tuning is needed |
| **C. Both limited** | "Failure is compound; the losses are quantified separately" | A loss budget, with each stage's contribution |
| **D. Both fine, yet R0 low** | "The parts work but end-to-end does not: integration failure. Cue-mediated prediction recovers X" | A practical, cheap fix (R4) — a positive result |
| **E. Models disagree** (Qwen vs InternVL profiles differ) | "Failure modes are model-specific; evaluation must be per model" | Strongest version: undermines single-number VLM PID benchmarks |
| **F. Cues carry little signal** (R1 cues-only low) | "PIE crossing labels are predicted by geometry and speed, not by the behavioural cues papers prompt for" | A benchmark-validity finding. It strengthens C1/C2: prompting VLMs about gaze and posture cannot help on PIE |
| **G. Everything null / near chance** | "Zero-shot open VLMs are not yet usable for PIE crossing prediction at any stage; here is the measured floor" | C1 + C2 + per-stage floors is the negative-results paper |

There is no cell without a paper. Outcome F replaces the old "NO-GO" with a finding.

## 4. Analysis rules that keep every outcome publishable

1. **Estimation, not significance.** Report every quantity with its 95% clip-cluster CI, and track-bootstrap/DeLong as sensitivity checks. The narrative is chosen from *which CIs separate*, according to a decision table written before test (§3). This avoids "failed hypothesis = no paper".
2. **Freeze on val, report on test once.** Prompts, crops, cue definitions and the outcome table are frozen before test is scored.
3. **R1 is reported twice:** cues only (primary), and cues + speed + geometry (context). Geometry alone (the pilot's B-LR, 0.91) is always shown, so outcome F is detectable.
4. **Operational names only:**
   - oracle-to-VLM gap (not "reasoning loss");
   - perception cost within the language pipeline (R2 − R4);
   - cue-mediated gain (R4 − R0);
   - recognition vs apparent scale (not distance).
5. **Two models minimum** (Qwen2.5-VL-3B, InternVL3-2B). Add Qwen2.5-7B-Instruct as a text-only control for R2/R4. Model disagreement is itself outcome E.

## 5. Minimum runs needed (nothing optional on this list)

| Run | Data | Cost |
|---|---|---|
| Data validity: windows (already 0 mismatches), annotation semantics, crop QA | val + test | 1 day CPU |
| C2 end-to-end conditions (C1–C6) | PIE test, 2 models, fp32 head | ~1–1.5 days on 2 T4s |
| R1 (cues only and + context), R1-GBT, R1-text | train → test | CPU, minutes |
| R2, R4 (text-only, both orders) | PIE test, 2 models + 7B text control | < 3 GPU-h |
| Perception: 5 cues × 2 views × both orders | PIE test, 2 models | ~8–12 GPU-h |
| Scale analysis | from the perception runs | CPU |
| **Total** | | **≈ 1 week of compute (Kaggle in parallel) + 1 week writing** |

JAAD-beh replication of person-cue perception and R2/R4 is the first thing to cut if time is short.

## 6. What could still sink it, and the mitigation

| Risk | Mitigation |
|---|---|
| Invalid data (misaligned labels or crops) | Validation gates already passed for windows; repeat for crops and cues |
| "Only small 3B models" | Two families plus a 7B text control. State the scope. Optional 100-track spot check with a large API model if Gävle has credits |
| "Obvious / known" (DriveBench, Huang 2024, Prism) | Position as the *first ground-truth-anchored, per-stage* measurement on a standard PID benchmark (no "first" in the abstract); release C4 |
| Small positives on val | Claims come from test (19 clips, ~3× tracks). Val is feasibility only |
| Venue rejection | Same draft goes to IV → ITSC → T-IV letter or a workshop. Nothing in the design is venue-specific |

## 7. Timeline

| Week | Work |
|---|---|
| 1 | Annotation semantics, cue table, crops; freeze prompts on val; write C1 |
| 2 | All test runs (in parallel on Kaggle); analysis script fixed before scores arrive |
| 3 | Pick the outcome row from §3; write the paper; release code |
