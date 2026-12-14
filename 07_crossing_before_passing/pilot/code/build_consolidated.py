import re, os
ROOT = r"C:\Users\Siddhesh\OneDrive\Desktop\Sweden\Final\pilot"

HEAD = """# Pilot results: Crossing Before Passing (all phases in one file)

Run 2026-11-20 on the local RTX 3050 6GB. This file consolidates every phase report. Per-phase originals are still in this folder (`results_P0.md` ... `results_P10_architecture.md`); this file is the one to read. (The latest request called it `pilot_results_all.md`; the file is `pilot_results.md`.)

## 1. Where things stand (read this first)

### Latest round (plan: S1-S4 with 5 seeds, external models, architecture gate)
Frozen before modelling: `phase2_config.json`, SHA-256 `182a63aa4651a57fb0992603dfd7828e3899b9d7927244c1ec958094bf218466`.

| Item | Status |
|---|---|
| **Human G0** | **Pending.** Blind kit built: `p0b_human_blind.csv` (80 shuffled tracks: 30 fresh PIE + 30 new slow-ego PIE border exits + 20 JAAD "irrelevant"; columns track_id, montage_path, true_end_reason only; images in `p0b_human_blind/`). Scoring script `code/p0b_human_scoring.py` (agreement and kappa vs the `rep` rule and vs the model-rater labels, by stratum). I did not label any of it; the key file `p0b_human_key.csv` must stay unopened by the rater. The model-rater G0 below remains the only G0 result. |
| **GATE A** (5-seed S1-S4 trade-off) | **FAILED under the frozen rule.** B-std half confirmed: S1 minus S3 = 0.448 [0.414, 0.480] at F2. B-lm half not confirmed: S3 minus S1 = 0.015 [-0.010, 0.040]. The reverse profile is present for CR (0.112 [0.085, 0.141]) and B-lm-2s (0.052 [0.025, 0.079]) but those were not the pre-registered test. Section 10. |
| **External published models** | **Blocked, no scores, nothing substituted.** No set03 imagery or keypoints locally (set03 videos about 27 GB at 2.9 MB/s vs 23 GB free disk); the Pedestrian Graph+ Drive sample has only set01/set02 and 3D keypoints from an unreleased pipeline; PIEPredict is Keras 2.2.1 needing VGG16 context features; Yao needs the same VGG16 features. All five checkpoints do load with `weights_only=True`. Needs your decision on the download and porting. Section 11. |
| **GATE C** (architecture) | **Not run**, because Gate A failed (no M0-M6 trained). Section 12. |
| **Decision (pre-registered branch)** | **(iv) stop**, because Gate A fails. Caveats on that line: the window-protocol collapse of B-std is confirmed at 5 seeds and is large; what failed is that the *binary* landmark model does not show the mirror image. Whether published window-trained models collapse on S3 (branch (iii) vs (ii)) is **unanswered** because of the external-model blocker. |

### Earlier status (unchanged by the latest round)
| Item | Status |
|---|---|
| **G0** event typing | Done by a **model rater (Claude), not a human**. The frozen rule **failed** (65% agreement, kappa 0.31); one repair (border exit = pass for every non-crossing track, no PIE speed condition, "irrelevant" typed by the end rule) **passed narrowly** on a fresh PIE sample (90%, kappa 0.80, n = 30). Section 8. |
| **G1** exposure explains binary scores | **Pass.** F0-only AUC 0.871 on benchmark windows; B-std drops by 0.28 (CI 0.25-0.32) when scored on landmarks. Narrower than the headline: see sections 5, 6 and 10. |
| **G2** formulation viable | **Fail** on non-inferiority (CR 0.76 vs B-std 0.88 on windows). Under the repaired typing CR passes its AUC (+0.031) and Brier criteria, but that flip is mostly seed stability. Section 9. |
| **G3** ego speed in lambda_pass | **Fail.** Adding ego features lowered cause-1 concordance (-0.018, CI excludes 0). |
| **G4** censoring in JAAD | **Fail.** +0.81 pp (needs 3 pp). |
| Phase-matched control | First number (0.475) was **invalid**; reconciled with the reference to four decimals; a properly retrained control gives 0.83-0.88. Section 7. |

### Which numbers to trust
- **Sections 2-5 (P0-P3) used the OLD typing rule** (the one that failed G0). Section 9 re-runs P1-P3 under the repaired rule. Section 10 (5 seeds, repaired typing) supersedes the 3-seed S1-S4 numbers in section 6.
- **Any "P-phase" number in sections 4 and 5 (0.475, drop 0.40) is withdrawn.** See section 7.
- Statements in sections 2-4 such as "G0 not run" describe the state when that phase was written; section 8 supersedes them.

### Headline findings so far (observed vs hypothesis)
Observed:
1. On PIE benchmark windows, window-trained B-std reaches 0.87-0.93 and scores 0.89-0.97 on cross-vs-pass landmark subsets (S1/S2), but 0.39-0.50 on cross-vs-nothing (S3), at 5 seeds. Frames-to-end matching does **not** remove the window signal (retrained matched control 0.83-0.88).
2. On S3, B-std's high scores track **slow ego speed** (Spearman -0.68 among controls): 98% of controls in the slow-ego/small-box cell outscore the median positive, as do 80% with slow ego and a larger box (19-23% for fast-ego cells).
3. By feature group, box height and box x/y + velocity carry most of the window AUC; ego speed alone is the weakest window signal.
4. The landmark-trained binary model (B-lm) is flat across S1-S3; CR and B-lm-2s degrade on S1 relative to S3.
5. The pre-registered typing rule was partly wrong (irrelevant = pass; PIE ego > 5 km/h); fixed and re-checked by a model rater.

Hypotheses (not tested): the window protocol teaches "slow ego => about to cross"; box height acts as a time-until-passed proxy; published window-trained models share the pattern.

### Evidence-level caveats
Annotation features only; GRU models; one model rater for G0 (human G0 pending); the typing repair was derived after seeing the first G0 sample; PIE test set is a single official split; external models not scored.

---

"""

ORDER = [
    ("Phase 0: audit reproduction, config freeze, P0b kit (OLD typing)", "results_P0.md"),
    ("Phase 1: landmark and window builds (OLD typing)", "results_P1.md"),
    ("Phase 2: models on the local GPU (OLD typing)", "results_P2.md"),
    ("Phase 3: gates G1-G4 and decision (OLD typing)", "results_P3.md"),
    ("Diagnostic: why benchmark-window AUC collapses on landmarks (3 seeds)", "results_P4_diagnostic.md"),
    ("Phase-matched control, reconciled with the temporal-validity reference", "results_P5_phase_control.md"),
    ("G0: visual verification of event typing (model rater)", "results_P6_G0.md"),
    ("P1-P3 re-run under the repaired typing", "results_P7_repaired_typing.md"),
    ("New plan, phase 1: S1-S4 trade-off with 5 seeds (GATE A)", "results_P8_S1S4_5seeds.md"),
    ("New plan, phase 2: published open-weight models (BLOCKED)", "results_P9_external_models.md"),
    ("New plan, phase 3: architecture gate (NOT RUN)", "results_P10_architecture.md"),
]


def demote(text, by=1):
    out, fence = [], False
    for line in text.splitlines():
        if line.startswith("```"):
            fence = not fence
        if not fence and line.startswith("#"):
            line = "#" * by + line
        out.append(line)
    return "\n".join(out)


def strip_notes(text):
    keep = [l for l in text.splitlines() if not l.startswith("> **Update (repaired typing)") and not l.startswith("> **Correction (added")]
    return "\n".join(keep).lstrip("\n")


body = []
for i, (title, fn) in enumerate(ORDER):
    t = strip_notes(open(os.path.join(ROOT, fn), encoding="utf-8").read())
    t = re.sub(r"^# .*\n", "", t, count=1)
    body.append(f"## {i+2}. {title}\n\n*(source: `{fn}`)*\n\n" + demote(t, 1) + "\n\n---\n")

txt = HEAD + "\n".join(body)
open(os.path.join(ROOT, "pilot_results.md"), "w", encoding="utf-8").write(txt)
print(len(txt), "chars;", len(txt.splitlines()), "lines")
