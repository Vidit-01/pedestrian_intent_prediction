# ICE-PRISM computational pilot: results

*Run 9 Nov 2026 on Kaggle CPU (`ice-prism-pilot`, 2.13 h). Config SHA-256 `3b105b6b5752628609ab7ec213d7c6a09563d940f693afdf6d03fe9fe5f5b3f2`, frozen before any test result. Decision: [`decision_pilot.md`](decision_pilot.md). Detail tables are in this folder.*

This run covers **Gates 0, 1 and 1b only**. Gate 2 (human VR study) and Gate 3 on human data need ethics approval, participants and human annotators, and have not been done.

---

## Summary

| Gate | Result | Key finding |
|---|---|---|
| **0** Data, ethics audit | **Not passed (blocked)** | Variables exist; no event labels, no participant IDs, no confirmed controlled dataset, no ethics status |
| **1** Observational feasibility | **Not passed** | Agreement not evaluable; proxy events do not beat a Markov baseline on either dataset |
| **1b** Synthetic ground truth | **Passed as a pipeline check** | Known contrasts recovered. **But the response objective (M4) and signature (M3) added nothing** over M2-all |
| **2** Controlled intervention | **Not run** | Requires a human study |
| **3** Signature contribution, human data | **Not run** | Needs Gate 2 |
| **JEPA test** | **Deferred** | The protocol places it after Gate 3 |

---

## Gate 0: audit

| Item | PIE | JAAD |
|---|---|---|
| Pedestrian tracks with labels | 1,842 tracks; 1,374 with behaviour attributes used | 648 tracks; 551 used |
| Frames used | 538,405 | 105,628 |
| Ego signal | GPS speed + derived acceleration | Categorical only: accelerating, decelerating, moving_fast, moving_slow, stopped |
| Participant identifiers | **None** across videos | **None** |
| Event-state labels | **None.** Only action, look, cross per frame | **None** |
| Frame rate | 30 fps | 30 fps |
| Other | Per-pedestrian `intention_prob` averaged across annotators | Behaviour attributes |

Windows and base rates (target: crossing onset within 1.5 s):

| Split | PIE windows (positive rate) | Pedestrians, videos | JAAD windows (positive rate) | Pedestrians, videos |
|---|---|---|---|---|
| Train | 27,399 (6.0%) | 569, 23 | 2,425 (36.4%) | 179, 109 |
| Val | 5,857 (5.0%) | 158, 11 | 338 (43.5%) | 28, 16 |
| Test | 24,932 (5.3%) | 536, 19 | 1,728 (38.7%) | 141, 73 |

Controlled-yielding public data: none confirmed open at trial level. See [`GATE0_AUDIT.md`](GATE0_AUDIT.md).

---

## Gate 1: observational feasibility

**Event labels are rule-derived proxies** from existing annotations, not independently annotated events ([`EVENT_HANDBOOK.md`](EVENT_HANDBOOK.md)). The agreement target (about 0.70) **cannot be evaluated** without human double annotation, so this gate cannot formally pass.

### Crossing prediction (test set, mean of 3 seeds, video-level splits)

| Dataset | Model | AUROC | AUPRC | Brier | Log loss | ECE | F1 |
|---|---|---|---|---|---|---|---|
| PIE | B0 direct classifier | 0.762 | 0.230 | 0.150 | 0.482 | 0.288 | 0.272 |
| | B1 + ego and context | 0.744 | 0.227 | 0.145 | 0.450 | 0.240 | 0.261 |
| | B2 event-transition (5 classes) | 0.760 | 0.254 | 0.152 | 0.472 | 0.254 | 0.281 |
| | B2c coarse (2 classes) | 0.745 | 0.241 | 0.138 | 0.442 | 0.246 | 0.276 |
| | B3 + future ego (conditional only) | 0.765 | 0.264 | 0.147 | 0.464 | 0.246 | 0.280 |
| JAAD | B0 | 0.676 | 0.603 | 0.229 | 0.653 | 0.123 | 0.565 |
| | B1 | 0.643 | 0.559 | 0.242 | 0.684 | 0.133 | 0.567 |
| | B2 | 0.629 | 0.539 | 0.241 | 0.680 | 0.122 | 0.565 |
| | B2c | 0.651 | 0.572 | 0.234 | 0.663 | 0.109 | 0.564 |
| | B3 | 0.585 | 0.482 | 0.251 | 0.697 | 0.135 | 0.558 |

ECE is high on PIE because training used a class-balancing weight (positive rate about 5%), which inflates predicted probabilities. Probabilities here were not recalibrated.

**Paired differences in AUROC** (video-clustered bootstrap, 2,000 resamples):

| Comparison | PIE | JAAD |
|---|---|---|
| B1 − B0 (add ego/context) | −0.029 (−0.079, +0.013) | −0.003 (−0.063, +0.057) |
| B2 − B0 (add events) | −0.012 (−0.067, +0.030) | −0.003 (−0.061, +0.052) |
| **B2 − B1** (pre-registered event signal) | **+0.017 (+0.005, +0.029)** | −0.000 (−0.015, +0.016) |
| B2 − B2c (5 vs 2 event classes) | +0.015 (+0.005, +0.026) | +0.007 (−0.013, +0.029) |
| B3 − B2 (future ego) | +0.005 (−0.002, +0.013) | −0.067 (−0.113, −0.019) |

### Event prediction

| Dataset | Model | Transition NLL | Markov baseline NLL | Marginal baseline NLL |
|---|---|---|---|---|
| PIE | B2 | 0.490 | **0.469** | 1.053 |
| | B3 | 0.492 | | |
| JAAD | B2 | 1.148 | **1.013** | 1.304 |
| | B3 | 1.311 | | |

**B2 does not beat the Markov baseline on either dataset,** failing that pre-set criterion. Macro-F1 is 0.49 (PIE) and 0.32 (JAAD). PIE recall for the "initiating" and "crossing" classes is 0.00: rare transition states are never predicted. Onset detection: 0.05% (PIE, B2), 2.7% (PIE, B3), 15.7% (JAAD, B2).

Physical error (mean displacement, px): PIE B2 ADE 37.5 / FDE 72.2; JAAD B2 ADE 73.7 / FDE 144.8. A constant-velocity baseline was not run.

### Gate 1 reading

| Pre-set criterion | Status |
|---|---|
| Agreement ≥ about 0.70 | **Not evaluable** |
| Event transitions beat persistence/majority | **Failed** on both datasets (beats marginal, not Markov) |
| Event distinction adds signal beyond B1 | PIE passes (+0.017). JAAD fails. **B2 does not beat the plain direct classifier B0** on either dataset |

---

## Gate 1b: synthetic ground truth

A known gap-acceptance / evidence-accumulation pedestrian population. Vehicle profiles span 6 parameter levels: held-out interpolation (gradual d = 2) and extrapolation (yield d = 4). Prediction time is at divergence, and history is pre-treatment.

### Contrast recovery (M2-all, N = 30 participants, mean of 6 replicates)

| Levels | Pearson r vs simulator contrasts | Threshold |
|---|---|---|
| Training levels | **0.721** | ≥ 0.70 |
| Interpolation hold-out | **0.689** | ≥ 0.50 |
| Extrapolation hold-out | **0.797** | ≥ 0.50 |

Pipeline check passes.

### Models at N = 30 (held-out participants, mean of 6 replicates)

| Model | Parameters | Held-out profile NLL | Held-out crossing AUROC | Brier | Held-out contrast r |
|---|---|---|---|---|---|
| M0 direct classifier | 40.5k | n/a | 0.728 | 0.295 | n/a |
| M1 no vehicle conditioning | 43.1k | 1.156 | 0.742 | 0.278 | n/a |
| M2-factual | 43.1k | 0.909 | 0.866 | 0.171 | 0.758 |
| **M2-all** | 53.3k | **0.911** | 0.861 | 0.172 | 0.762 |
| M3 signature | 53.3k | 0.903 | 0.862 | 0.167 | 0.761 |
| M3 shuffled control | 53.3k | 0.906 | 0.864 | 0.168 | 0.761 |
| **M4** signature + response loss | 53.3k | **0.905** | 0.860 | 0.169 | 0.763 |
| M5 gap-acceptance GLM | small | n/a | **0.871** | 0.167 | n/a |

- Action conditioning matters a great deal (M1 NLL 1.156 vs 0.911).
- M2-all, M3, M3-shuffled and M4 are effectively the same.
- A simple gap-acceptance model has the best held-out crossing AUROC, on data generated by a gap-acceptance mechanism.

### Primary endpoint: relative NLL reduction vs M2-all

Held-out profiles, held-out participants. A positive value means better than M2-all. "Detected" = reduction ≥ 5% and 95% participant-bootstrap CI excluding 0. Six replicates per N.

| N participants | M3: mean (SD) | M3 detected | M4: mean (SD) | M4 detected |
|---|---|---|---|---|
| 20 | +1.5% (3.5%) | 1 of 6 | +2.1% (4.8%) | 1 of 6 |
| 30 | +0.9% (2.0%) | 0 of 6 | +0.6% (1.3%) | 0 of 6 |
| 60 | +0.0% (0.4%) | 0 of 6 | −0.2% (0.6%) | 0 of 6 |
| 120 | +0.0% (0.3%) | 0 of 6 | −0.0% (0.2%) | 0 of 6 |

At N = 60 and 120, CIs fall within the ±2% equivalence margin in 5/6 to 6/6 replicates. Shuffled control at N = 30: +0.6% (SD 0.6%), no different from the structured signature.

**Check:** I verified the response loss is active (it falls from 0.109 to 0.007 in a test run, with gradients flowing), so the null isn't a wiring fault.

**Reading:** the signature and response objective added nothing, and with more participants the estimate moves toward zero. This matches `idea.md` §6.4, which predicted that the signature carries no new information. The response objective, which `idea.md` identified as the part that could add real value, also added nothing here. It is one implementation (λ = 1, stratum-level contrasts), on a simple synthetic world.

---

## Limits of this run

- No human data. **Synthetic success is a sanity check only,** as pilot.md states.
- Gate 1's event labels are proxies, which limits every event result.
- PIE and JAAD lack participant identity, so participant generalisation can't be tested.
- JAAD's ego signal is categorical, so its B3 result is not comparable with PIE's.
- Six replicates per sample size give coarse detection rates.
- Hyperparameters weren't tuned; every model used the same fixed training budget.
