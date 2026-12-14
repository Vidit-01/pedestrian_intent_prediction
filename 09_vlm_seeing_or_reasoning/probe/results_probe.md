# Probe study: results (Stage 6)

**Study:** layer-wise linear probes on frozen Qwen2.5-VL-3B ("Seeing or Reasoning?" follow-up).
**Pre-registration:** `prereg_probe.md`; frozen selection `frozen_probe.json`. **Deviations:** PR-01 to PR-16 (`deviations_probe.md`).
**Sources:** `outputs/stage5/h1h2.json`, `h3_s1.json`, `h3_p1.json`; `outputs/stage6/stage6_extra.json`, `train_clip_purity.json`.
**Statistics:** paired clip-cluster bootstrap, B = 2,000, seed 0; one-sided p = (1 + #{Δ* ≤ 0}) / (B + 1); Holm within each family. Brackets are 95 % CIs.
**Data:** PIE test 694 tracks, 19 clips; JAAD test 206 tracks, 93 clips (strict transfer, nothing refitted on JAAD).

## 1. Summary

| Hypothesis | PIE test | JAAD test |
|---|---|---|
| **H1** information present (probe − native AUC; walking, signal, crosswalk) | **Holds for all three** (+0.068 to +0.097, Holm p 0.0015) | **No transfer** (walking +0.026, signal +0.021, crosswalk −0.116) |
| **H2** where it is (descriptive) | Present at every location; Q best for walking; loss is at the yes/no readout | ENC much weaker than Q for looking, intersection |
| **H3** downstream payoff (Holm over S1, P1) | **Not supported.** S1 +0.042 (Holm p 0.24); P1 **−0.082 [−0.131, −0.012]** (Holm p 0.99) | **Not supported.** S1 −0.068; P1 −0.082 (Holm p 1.0) |

**One-line reading.** Walking, signal and crosswalk are **encoded but not surfaced**: Qwen-3B's hidden states rank them far better than its yes/no answers. But putting the probe's cues into the frozen crossing pipelines gives **better cue perception without a clear crossing gain**. In the VLM's own text route (R4), the probe cues make crossing prediction worse with the speed sentence on. JAAD: **no transfer**.

## 2. H1: is the information present?

| PIE test | Primary probe | Probe AUC | Native AUC | Probe − native | Holm p | Without mismatched passes |
|---|---|---|---|---|---|---|
| walking | Q, L27 | **0.862** [0.82, 0.90] | 0.771 | **+0.091 [+0.059, +0.124]** | 0.0015 | +0.094, p 0.0015 |
| signal | VIS, L32 | **0.938** [0.91, 0.96] | 0.841 | **+0.097 [+0.056, +0.131]** | 0.0015 | +0.100, p 0.0015 |
| crosswalk | VIS, L36 | **0.949** [0.92, 0.98] | 0.882 | **+0.068 [+0.034, +0.107]** | 0.0015 | +0.067, p 0.0015 |
| looking (secondary) | Q, L36 | 0.731 | 0.660 | +0.071 [+0.029, +0.125] | – | |
| intersection (secondary) | Q, L36 | 0.939 | 0.835 | +0.104 [+0.066, +0.150] | – | |

| JAAD test | Probe AUC | Native AUC | Probe − native | Holm p |
|---|---|---|---|---|
| walking | 0.890 | 0.863 | +0.026 [−0.003, +0.056] | 0.11 |
| signal | 0.528 | 0.507 | +0.021 [−0.193, +0.146] | 0.84 |
| crosswalk | 0.673 | 0.790 | −0.116 [−0.212, −0.024] | 0.99 |

- **Walking is not box motion.** Box-motion model G10 0.752; probe − G10 = +0.110 [+0.029, +0.185]; probe + G10 − G10 = +0.126 [+0.057, +0.196]. G6 (box only): +0.103 and +0.107. JAAD G6 0.659; probe − G6 = +0.231.
- **Gains are largest for small pedestrians** (smallest tercile: walking 0.787 vs 0.684; signal 0.886 vs 0.731; intersection 0.834 vs 0.647).

## 3. H2: where is it? (descriptive)

| PIE test | ENC-best | VIS-best | Q-best | ENC − Q | VIS − Q |
|---|---|---|---|---|---|
| walking | 0.828 | 0.803 | 0.862 | −0.034 [−0.045, −0.020] | −0.059 [−0.082, −0.038] |
| signal | 0.936 | 0.938 | 0.927 | +0.009 [−0.007, +0.022] | +0.011 [−0.008, +0.028] |
| crosswalk | 0.947 | 0.949 | 0.952 | −0.005 [−0.021, +0.008] | −0.003 [−0.023, +0.016] |
| looking | 0.726 | 0.725 | 0.731 | −0.005 | −0.006 |
| intersection | 0.920 | 0.924 | 0.939 | −0.019 [−0.035, −0.002] | −0.015 [−0.030, +0.001] |

The information is present from the encoder to the answer position, and the question position collects it (best for walking and intersection). It is lost at the yes/no readout. On JAAD, ENC is far below Q for looking (−0.168) and intersection (−0.145).

## 4. Controls

| PIE test | walking | signal | crosswalk | looking | intersection |
|---|---|---|---|---|---|
| Primary probe | 0.862 | 0.938 | 0.949 | 0.731 | 0.939 |
| Shuffle within clip, selected on val (pre-registered) | 0.691 | 0.865 | 0.838 | 0.466 | 0.865 |
| Shuffle within clip, at primary | 0.551 | 0.731 | 0.746 | 0.501 | 0.856 |
| Shuffle across train, at primary (PR-14) | 0.523 | 0.503 | 0.490 | 0.467 | 0.520 |

**Which null is valid for which cue (A4.3, A4.4).**
- No PIE test clip is constant in any cue (19 clips of 10–75 tracks). But on PIE train, where the shuffle is applied, the clip-mean label alone ranks signal, crosswalk and intersection at AUC 0.76–0.78 (walking 0.68, looking 0.58). A within-clip shuffle keeps each clip's share of yes labels, so a probe can learn scene type.
- **The within-clip shuffle is not a valid null for signal, crosswalk and intersection, whose labels are concentrated by clip. For them the across-train shuffle (0.49–0.52) is the null to use.** For walking and looking both nulls are near chance (0.55 / 0.52; 0.50 / 0.47).
- On JAAD, 84–98 % of the 93 test clips are constant in each cue (45 clips have one track), so the within-clip shuffle has almost nothing to shuffle there.

## 5. H3: downstream payoff

**S1 = R3-probe − R3(a)** (frozen supervised reader R1; probe walking and probe control, native looking and intersection).
**P1 = R4-probe − R4(a)** (frozen R4 prompt with probe-derived cue sentences; R4(a) = frozen cached TD5 / JR4 scores). P1 run `R4P_qwen`: 14,400 / 14,400 passes, 0 NaN, determinism 0; the native R4(a) prompts scored in the same run reproduce the cached scores to 4e-16, so the same-run pairing equals the cached one.

| | PIE 3-level (primary) | PIE 2-level | JAAD 2-level (primary) | JAAD 3-level |
|---|---|---|---|---|
| R3(a) → R3-probe | 0.614 → 0.656 | 0.668 → 0.697 | 0.665 → 0.597 | 0.677 → 0.629 |
| **S1** | **+0.042 [−0.033, +0.107]**, p 0.12 | +0.028 [−0.002, +0.057] | **−0.068 [−0.140, −0.002]**, p 0.98 | −0.048 [−0.142, +0.035] |
| R4(a) → R4-probe, speed on | 0.577 → 0.495 | 0.597 → 0.491 | 0.632 → 0.550 | 0.616 → 0.546 |
| **P1, speed on** | **−0.082 [−0.131, −0.012]**, p 0.99; closure −0.79 | −0.106 [−0.157, −0.036] | **−0.082 [−0.169, +0.001]**, p 0.97 | −0.069 [−0.159, +0.012] |
| P1, speed off | +0.009 [−0.047, +0.078] | +0.020 [−0.031, +0.079] | −0.112 [−0.228, −0.007] | −0.110 [−0.218, −0.009] |
| **Holm (S1, P1)** | **S1 0.24, P1 0.99** | – | **S1 1.0, P1 1.0** | – |
| Without mismatched passes | S1 +0.031; P1 −0.094 [−0.143, −0.025] | | S1 −0.064; P1 −0.077 | |

**H3 is not supported on either dataset.** On PIE, S1 recovers about a quarter of the R1 − R3(a) gap (closure 0.26 [−0.39, 0.50]) without being clear; P1 goes the wrong way.

## 6. Why better cues didn't improve crossing

### 6.1 Walking-only vs control-only (A2, frozen reader, change vs R3(a))

| | PIE 3L | PIE 2L | JAAD 2L | JAAD 3L |
|---|---|---|---|---|
| Probe walking only | +0.013 [−0.008, +0.036] | +0.030 [−0.001, +0.063] | +0.011 [−0.009, +0.034] | +0.010 |
| Probe control only | +0.019 [−0.055, +0.075] | −0.000 [−0.023, +0.017] | −0.058 [−0.116, −0.005] | −0.036 |
| True walking only (reference) | +0.112 [+0.060, +0.164] | +0.114 | +0.021 | +0.020 |
| True control only (reference) | +0.070 [−0.009, +0.131] | +0.014 | +0.077 [+0.004, +0.151] | +0.073 |

- **Walking:** better ranking (0.862 vs 0.771) buys about a tenth of what true walking gives in the frozen reader. AUC 0.86 is still far from the 0/1 labels the reader was fitted on.
- **Control:** on PIE the probe's control is far more accurate (86 % vs 62 %; it finds 486 of 520 signals, native 327), but what it fixes is signal vs marked, which carries little weight in R1 (none-vs-any accuracy 89 % vs 87 %). On JAAD it calls 78 of 111 marked-only crossings "none" (accuracy 38 % vs 70 %): the whole JAAD loss.

### 6.2 Soft vs binary cues (A3, secondary)

Reader fitted on PIE train with the R1 procedure, on probabilities: cross-fitted probe probabilities (walking, signal, crosswalk) plus native looking and intersection, against the same reader on the five native probabilities.

| | PIE test | JAAD test (PIE reader) |
|---|---|---|
| R3-learned-probe | **0.737** [0.66, 0.80] | 0.540 |
| R3-learned-native | 0.676 [0.59, 0.75] | 0.653 |
| Learned-probe − learned-native | **+0.061 [+0.025, +0.106]** | −0.113 [−0.186, −0.047] |
| R1 − learned-probe | +0.040 [−0.003, +0.091] | +0.204 [+0.087, +0.328] |

On PIE the probe information does carry crossing-relevant signal: a reader fitted to the probe probabilities gains +0.061 and closes most of the gap to true cues. The frozen readers (R1 on binary true cues; the VLM on binary cue sentences) cannot use it.

### 6.3 Thresholds (A4.1, A4.2)

- The probes are calibrated on PIE (ECE 0.02–0.05 vs native 0.13–0.28; yes-rates within 5 points of prevalence: walking 26 % vs 31 %, signal 76 % vs 75 %, crosswalk 77 % vs 76 %).
- Val-prevalence-matched thresholds (walking 0.47, signal 0.40, crosswalk 0.28; post hoc) change nothing material: PIE R3-probe +0.036 instead of +0.042; JAAD −0.083 instead of −0.068.
- On JAAD the probe yes-rates collapse for scene cues (crosswalk 12 % vs 63 % true; intersection 36 % vs 80 %).

### 6.4 Why P1 goes the wrong way (descriptive)

- The binary probe walking cue says "walking" for only **37 % of crossers** (native 74 %, true 58 %), and its association with crossing is weak (binary AUC 0.572; native 0.548; true 0.689).
- With the speed sentence on, the VLM leans heavily on the stated walking cue (cue-flip +0.43). The R4-probe prompt therefore tells it that most crossers are standing still. With speed off, P1 is +0.009 (PIE).
- So the probe's better *ranking* of walking does not survive the 0.5 binarisation into a sentence: it trades native's over-calling (false "walking" for non-crossers) for under-calling on crossers, which costs the VLM more.

### 6.5 JAAD crosswalk (A4.5)

Both a threshold and a ranking failure: probe yes-rate 12 % vs prevalence 63 % (native 62 %); AUC 0.673 vs native 0.790, worse in every scale tercile (small 0.49 vs 0.59; mid 0.76 vs 0.79; large 0.78 vs 0.92). Accuracy 42 % at 0.5 vs 71 % at the best threshold. No resolution split is possible (all 1920×1080). A linear readout fitted to PIE scenes does not carry over to JAAD scenes; native perception transfers better.

## 7. Interpretation table (pre-registered)

| Observation | Reading | Observed |
|---|---|---|
| ENC high, VIS stays high, Q high, native low | Information present through the network; the yes/no readout loses it | **Yes on PIE** (all five cues). Walking: **encoded but not surfaced** |
| ENC high, VIS falls, Q low | Lost inside the language model | No |
| ENC high, VIS high, Q low | Visual tokens carry it; question position doesn't collect it | No |
| All locations ≈ native | Not in the states at this input | No on PIE. JAAD signal: both at chance |
| Walking probe ≈ box-motion baseline, probe + G ≈ G | Walking probe reads box motion | **No** (+0.110; +0.126) |
| H1 holds, H3 doesn't | Better cue perception without a clear crossing gain | **Yes on PIE.** S1 +0.042 (not clear); P1 −0.082 (wrong direction) |
| JAAD | – | **No transfer** |

## 8. Run health

| Run | Passes | NaN | Notes |
|---|---|---|---|
| Probe extraction (train, val, test, JAAD) | as Stage 3 | 0 | Mismatched passes (stored vs cached > 0.02): 43 test, 8 JAAD; every test rerun without them (PR-15) |
| R4P_qwen (P1) | 14,400 / 14,400 | 0 | determinism 0; same-run native = cached to 4e-16 |
