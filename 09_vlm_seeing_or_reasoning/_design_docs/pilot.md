# Pilot: go / no-go for "Do VLMs use pedestrian visual cues?"

**Purpose.** Decide whether the main study (see `experimental_design.md`) is worth running, using only development data (PIE **validation**) and about 1 GPU-day.

The pilot answers three questions:
1. **Does the pipeline work?** Correct masks, valid scores, acceptable throughput.
2. **Can the VLM do the task at all?** If AUC(full input) ≈ 0.5, there is nothing to attribute.
3. **Is there a finding?** At least one of: speed-only ≈ full; the pedestrian mask hurts more (or no more) than a background mask; the speed gain shrinks under temporal controls; a trivial baseline beats the VLM.

PIE test is **not touched** in the pilot.

---

## 0. What you need

| Item | Source | Notes |
|---|---|---|
| PIE annotations + `pie_data.py` | github.com/aras62/PIE | Annotations only, small |
| PIE videos **set05, set06** (validation) | PIE download page (York) | Several GB per set (check exact size). Only these two sets for the pilot |
| Benchmark window generator | Kotseruba's PedestrianActionBenchmark repo (`action_predict.py`) | Reuse its `obs_length=16`, `time_to_event=[30,60]` code so S1 matches the published protocol |
| PIE **train** annotations (set01, 02, 04) | same repo | For the no-video baseline (B-LR) only. **No train videos needed** |
| GPU | Kaggle T4 (16 GB) | Qwen2.5-VL-3B in fp16. The RTX 3050 is for debugging with 4-bit only |
| Models | `Qwen/Qwen2.5-VL-3B-Instruct`; fallback `OpenGVLab/InternVL3-2B` | Pin exact HF revisions in `config.yaml` |

**Workflow (all on Kaggle; no local download).** Run `fast_setup.py` (v2) in a CPU notebook with Internet on:
1. `--list_only` builds the samples from annotations and runs the **validation checks**:
   - event frames vs PIE's own benchmark sequence generator;
   - the non-crosser "last frame − 3" check;
   - missing-speed count;
   - the number of clips (= bootstrap clusters).
2. The default run downloads only the needed clips, one at a time, extracts the needed frames (0-based sequential decode, as in PIE's own extractor) and deletes each clip.
3. `--qa 30` writes contact sheets: target box in red, other pedestrians in yellow.

Save the output folder as a private Kaggle dataset, then score in a GPU notebook.

## 1. Samples

**PIE val S1 (event-anchored).**
- Run the benchmark generator on set05/06.
- For each pedestrian track, keep **one** window, chosen uniformly from the benchmark's candidate windows with `seed=0`.
- Expected: about 240 tracks, minority-positive.
- Print n, the positive count and the positive rate. These go in every table.
- Label: the benchmark's crossing label (crossing action, not intention).

**PIE val S2 (phase-matched), pilot version.**
- Positive windows: drop any window that contains a crossing-annotated frame. Keep the latest valid one per track.
- Compute r = (window end frame − track start) / track length for every positive.
- Non-crossing tracks: choose the window whose r falls in a bin (10 equal bins) drawn from the positives' r histogram (`seed=0`).
- Tracks with no valid window are dropped. Report how many.
- *This is our approximation of Shekh et al. Align it with their PDF before the main study.*

**S3 (stable-speed subset).** No new windows.
- It is the subset of S1 tracks whose speed **range** max − min over the 30 pre-frames plus the 16 window frames (`v_range_win_pre` in samples.jsonl) is < τ.
- The pilot sets τ: 2 km/h by default, raised in 1 km/h steps only if S3 keeps < 30% of tracks. τ is then frozen for the main study.
- Report n, and the share of tracks with missing speed (excluded).
- S3 removes observable speed change. It does not prove the absence of a driver reaction.

**Smoke subset.** The first 40 S1 tracks after a seeded shuffle, stratified to about 30% positives.

## 2. Conditions in the pilot

All conditions use the same 16 frames, the same canvas (672×378) and the same prompt text. Only the image content and the speed sentence change.

| ID | Image | Speed sentence | Windows |
|---|---|---|---|
| C1 Full+S | original + red box | yes | S1 |
| C2 Full | original + red box | no | S1 |
| C3 Gray+S | gray 128, no box | yes | S1 |
| C4 Gray | gray, no box | no | S1 |
| C5 PedMask+S | target box (expanded 10%) filled with local ring mean; red box kept | yes | S1 |
| C6 AreaMask+S | same-size patch at **3 seeded per-track offsets** (no overlap with the target or any other annotated pedestrian in all 16 frames; stays in frame), filled the same way; red box on the unmasked target. Score = mean over the 3 | yes | S1 |
| C7 Full+S | as C1 | yes | **S2** |
| C8 Full | as C2 | no | **S2** |

Each condition is scored in **both answer orders**, so there are 16 scoring passes per track.

**Not in the pilot** (main study only): PedOnly, BoxOnly, the counterfactual speed, and the second model (unless model 1 fails G1).

## 3. Prompt (fixed; the same in every condition)

```
System: You are the perception module of a car with a front-facing camera.
User:   <16 frames, 30 fps, 0.53 s>
        The pedestrian of interest is marked with a red box.
        {SPEED}
        Will this pedestrian start crossing the road in front of the car
        within the next 2 seconds?
        Options: {A} / {B}. Answer with one word.
Assistant: 
```

- `{SPEED}` = "Over the last 0.5 seconds, the car's speed changed from {v0:.0f} km/h to {v1:.0f} km/h.", or empty.
- `{A}/{B}` = "Yes/No" or "No/Yes".
- The red-box sentence stays in the Gray condition on purpose: the text is held constant, and only the image changes.

## 4. Scoring

- `s = log P("Yes" | prompt) − log P("No" | prompt)` at the first assistant position.
- Check that "Yes" and "No" are single tokens for each tokenizer (print the token ids). If either is multi-token, sum the token log-probs with teacher forcing, which needs 2 passes.
- `s_final = mean(s_YesNo, s_NoYes)`. Also store `order_effect = s_YesNo − s_NoYes`.
- Use greedy decoding nowhere: only logits are read.

```python
# sketch — verify against the model's processor API
inputs = processor(text=[chat_text], videos=[frames], return_tensors="pt").to(dev)
with torch.no_grad():
    logits = model(**inputs).logits[0, -1]          # next-token logits
lp = logits.log_softmax(-1)
s = (lp[YES_ID] - lp[NO_ID]).item()
```

**Determinism check.** Rescore 10 samples. |Δs| < 1e-3 is required (fp16 noise allowed up to 1e-2).

## 5. No-video baseline (B-LR)

- Train logistic regression on **PIE train S1 windows** (annotations only).
- 10 features:
  - speed: v0, v1, v1−v0, mean;
  - box: cx, cy, w, h at the last frame;
  - box motion: Δcx, Δh over the 16 frames.
- Standardise the features. Set C by 5-fold cross-validation on train.
- Evaluate AUC on PIE val S1. This costs seconds on a CPU.

## 6. Metrics

- AUC of `s_final` per condition, with a **paired bootstrap** (2,000 resamples, resampling *videos*, so all tracks of a resampled video come together).
- Reported quantities:
  - AUC(C1) and its 95% CI;
  - **A:** AUC(C3) − AUC(C1);
  - **B:** Δ_target − Δ_bg = [AUC(C1) − AUC(C5)] − [AUC(C1) − AUC(C6)] = AUC(C6) − AUC(C5);
  - **V:** AUC(C2) − AUC(C4), the visual information without speed;
  - **C:** G_S1 = AUC(C1) − AUC(C2); G_S2 = AUC(C7) − AUC(C8); G_S3 = AUC(C1) − AUC(C2) on the S3 subset;
  - **D:** AUC(B-LR) − AUC(C1);
  - SD of s, yes-rate at s > 0, and mean |order_effect|.
- Also logged (descriptive): PR-AUC, Brier score of σ(s), and a reliability diagram for C1 and C3.
- **Clusters.** set05 + set06 contain few clips. Print the count. Report the track-level bootstrap and DeLong next to the clip-cluster bootstrap. These pilot rules are **directional go/no-go thresholds**, separate from the confirmatory tests in `experimental_design.md` §8, and are not revised after seeing pilot data.
- **Power note.** With n ≈ 240 (about 70 positives) the SE of one AUC is about 0.035, and the SE of a paired difference is about 0.02. The pilot is **directional**. Thresholds below use point estimates; CIs are reported, not tested.

## 7. Gates

### G0: the pipeline works (all must pass, on the 40-track smoke subset)

| Check | Pass |
|---|---|
| Data validity | `fast_setup.py --list_only`: **0 event mismatches** vs PIE's benchmark generator; non-crosser events consistent with last − 3 (or every fallback explained); 30 QA sheets show the red box on the right person in all 4 sampled frames |
| Visual QA | 20 random tracks × C1/C3/C5/C6 saved as contact sheets. Masks cover the right person in all 16 frames. The AreaMask patch never touches the target or leaves the frame |
| Tokens | "Yes"/"No" ids printed. Single-token, or the sequence scorer is enabled |
| Determinism | The rescoring check in §4 passes |
| Throughput | ≤ 3 s per scoring pass on a T4 at 672 px. If slower, drop to 448 px **once**, then re-check G1 at 448 |
| Score spread | SD(s) in C1 > 0.3 (the model is not frozen on one answer) |

If any G0 check fails, fix it before going on. This is not a no-go.

### G1: the task is learnable zero-shot (full PIE val S1)

- Pass if **AUC(C1) ≥ 0.60** and the lower 95% CI bound > 0.50, for Qwen2.5-VL-3B.
- If it fails, allow up to **two** remediations, chosen on the smoke subset only:
  - (a) InternVL3-2B;
  - (b) a 896 px canvas.
- Still failing → **NO-GO** (see §9).

### G2: there is a paper (full PIE val; needs ≥ 1 of A–C)

| Signal | Threshold (point estimate) | Story |
|---|---|---|
| **A** speed sufficiency | AUC(C3) − AUC(C1) ≥ −0.03 | "VLM predicts nearly as well without seeing anything" |
| **B+** pedestrian use | AUC(C6) − AUC(C5) ≥ 0.03 | "Pedestrian-region information matters beyond generic corruption" |
| **B−** vision ≠ pedestrian | V ≥ 0.05 **and** AUC(C6) − AUC(C5) ≤ 0.01 | "Vision helps, but not via the pedestrian" |
| **C** speed artefact | G_S1 ≥ 0.03 **and** (G_S2 ≤ G_S1/2 **or** G_S3 ≤ G_S1/2) | "VLM speed gains inherit the benchmark's sampling / reaction leakage" |
| **D** trivial baseline | AUC(B-LR) ≥ AUC(C1) | Supporting only; never counts alone |

## 8. Decision

| Outcome | Rule | Action |
|---|---|---|
| **GO** | G0 + G1 + ≥ 2 of {A, B+ or B−, C} | Run the full design on PIE test with 2 models |
| **CONDITIONAL GO** | G0 + G1 + exactly 1 of {A, B±, C} | Run the main study, but scope the paper to that signal. Drop the conditions not needed for it (PedOnly/BoxOnly only if B±) |
| **NO-GO** | G1 fails after the remediations, **or** none of A–C | Stop compute. Deliver the fallback (§9) |

**Borderline (within 0.01 of a threshold).** Add 300 PIE **train** tracks to the VLM evaluation. This is legitimate: the VLM is zero-shot, so train data is unseen dev data for it. Re-decide once. B-LR stays evaluated on val only.

## 9. Fallback if NO-GO

A 4-page note: **"Reported zero-shot VLM pedestrian-crossing results versus trivial baselines"**. Zero compute:
- re-score the published VLM numbers against majority and always-cross baselines;
- add the PedestrianQA constant-predictor identity and the OmniPredict / BF-PIP JAAD-beh comparison;
- add the pilot's own null (VLM AUC ≈ chance on PIE val).

This is a workshop or short-paper deliverable that still closes the collaboration.

## 10. Cost and timeline

| Step | Time |
|---|---|
| Download set05/06, run the generator, extract frames, upload to Kaggle | 1–2 days (mostly download) |
| Renderer + contact sheets (G0 visual QA) | ½ day |
| Scorer + determinism + throughput (G0) | ½ day |
| Smoke run: 40 tracks × 10 renderings (C6 = 3 offsets) × 2 orders = 800 passes | ~25 min GPU |
| Full val: ~240 × 10 × 2 ≈ 4.8k passes | ~2–4 h GPU per model |
| B-LR + bootstrap analysis + decision memo | ½ day |
| **Total** | **≈ 4 days wall-clock, ≤ 1 GPU-day** |

## 11. Outputs (commit all of these)

- `samples_val_S1.csv` and `samples_val_S2.csv`: track_id, video, window frames, label, v0, v1, S3 flag.
- `scores_pilot.parquet`: track × condition × order → s.
- `contact_sheets/`: the visual QA images.
- `pilot_report.md`: the gate table with numbers, the decision, and any remediation used.
- `config.yaml`: model revisions, canvas size, seeds, prompt text.
