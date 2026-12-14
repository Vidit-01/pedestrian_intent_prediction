# Results: Phase 0 (audit reproduction, config freeze, P0b preparation)

Run date: 2026-11-20. Hardware: local (CPU only in this phase). Code: `code/parse_ann.py`, `code/common.py`, `code/p0_audit.py`.

## What was done
- Parsed raw PIE annotations (downloaded from the public `aras62/PIE` GitHub repo; only the XML was used, none of its code was executed) and local JAAD annotations with my own XML parsers (`code/parse_ann.py`). Result: 1,842 PIE tracks, 2,703 JAAD tracks (686 behaviour + 2,017 extra), matching `idea.md` section 3.
- Re-ran the end-reason audit and typed every track under the main rule and the sensitivity variants (2b no speed condition, 2c corridor exit, margins 2/3/5%).
- Froze `pilot_config.json` (SHA-256 in `pilot_config.sha256`: `eb77b182...`) **before any model was trained**.
- Built the P0b labelling kit: `p0b_sample.csv` (60 PIE + 60 JAAD tracks stratified by heuristic end reason) and `p0b_jaad_strips/` (60 three-frame strips at end-60/-20/-0 with the box drawn).

## Reproduction check
The PIE audit table reproduces `idea.md` section 3 exactly where the rules are unambiguous: border exits 474 / 841 / 449, 98.4% of non-crossers at the border, 94.5% with ego > 5 km/h, median ego speed at track end 22.9 vs 2.0 km/h. Minor differences: occluded/interior counts for crossers (24/17 here vs 31/10 in the idea) and JAAD occlusion (69 full-occlusion here vs 14.1% "occluded" in the idea, which appears to use any occlusion tag, not full occlusion over the last 3 frames). I followed the rule written in `experimental_setup.md` 2.1 (full occlusion over the last 3 frames). This is logged in `deviations.md`.

### PIE end-reason audit (reproduced from raw annotations)
| group | n | border | border_pct | occluded | clip_end | interior | ego_end_median | ego_end_q25 | ego_end_q75 | ego_gt5_pct |
|---|---|---|---|---|---|---|---|---|---|---|
| crossers | 519 | 474 | 91.3 | 24 | 4 | 17 | 2.03 | 0.177 | 8.55 | 35.5 |
| non-crossers | 855 | 841 | 98.4 | 5 | 0 | 9 | 22.9 | 13.7 | 30.6 | 94.5 |
| irrelevant | 468 | 449 | 95.9 | 14 | 1 | 4 | 13.7 | 7.33 | 22 | 83.1 |

Crossers: ego speed at crossing onset median 1.35 km/h (IQR 0.19-8.16).

### PIE typed outcomes, main rule (K: 1 cross, 2 pass, 0 censored)
| crossing | K_main | n |
|---|---|---|
| -1 | 2 | 468 |
| 0 | 0 | 60 |
| 0 | 2 | 795 |
| 1 | 1 | 519 |

### JAAD end-reason audit and typed outcomes
| group | n | border | clip_end | occluded | interior | clip_end_pct | K_pass | K_cens | K_cross |
|---|---|---|---|---|---|---|---|---|---|
| JAAD_beh crossers | 495 | 299 | 187 | 6 | 3 | 37.8 | 0 | 0 | 495 |
| JAAD_beh non-crossers | 91 | 82 | 9 | 0 | 0 | 9.89 | 82 | 9 | 0 |
| JAAD_beh irrelevant | 100 | 69 | 27 | 4 | 0 | 27 | 100 | 0 | 0 |
| JAAD_all extras | 2017 | 921 | 766 | 69 | 261 | 38 | 921 | 1096 | 0 |

### Sensitivity of event typing (agreement of pass-vs-censored label on non-crossing tracks)
| dataset | comparison | agreement_pass_vs_cens_pct | n |
|---|---|---|---|
| PIE | K_main vs K_2b | 96.5 | 1323 |
| PIE | K_main vs K_2c | 96.9 | 1323 |
| PIE | K_main vs K_m0.02 | 99.6 | 1323 |
| PIE | K_main vs K_m0.05 | 99.8 | 1323 |
| JAAD | K_main vs K_2b | 100 | 2208 |
| JAAD | K_main vs K_2c | 84.6 | 2208 |
| JAAD | K_main vs K_m0.02 | 97.6 | 2208 |
| JAAD | K_main vs K_m0.05 | 96.6 | 2208 |

JAAD beh crossers: crossing_point minus first per-frame crossing frame: 0 -> 215, -1 -> 182, other -> 98 (n=495).
JAAD beh non-crossers/irrelevant that still carry per-frame cross==1 labels: 29 of 191 (kept as non-crossers in the main typing).

## Findings
- **PIE**: non-crossers are typed pass (795) or censored (60); all 468 irrelevant are typed pass by rule. Genuine censoring is rare (60 of 1,323 non-crossing tracks, 4.5%), so PIE is a competing-risks dataset, as the idea says.
- **JAAD_all extras**: 921 pass (border exit, 45.7%) and 1,096 censored (54.3%): clip end 766 (38.0%), interior disappearance 261, full occlusion 69. Censoring dominates, as the idea says.
- **Typing is stable on PIE**: 96.5-99.8% agreement on pass-vs-censored across variants and margins. On JAAD the corridor variant 2c disagrees with the main rule on 15.4% of non-crossing tracks, so JAAD results must be reported under both.
- JAAD label quirk: `crossing_point` equals the first per-frame crossing frame in 215/495 crossers and is one frame earlier in 182; 98 differ by more. 29 of 191 JAAD behaviour non-crossers/irrelevant tracks carry per-frame `cross == 1` labels (kept as non-crossers, matching the benchmark).

## Gate G0 status: NOT RUN
G0 needs the author's own manual labels (agreement >= 90% and kappa >= 0.8, intra-rater kappa from 30 repeats). I cannot supply that: it is a human-rater requirement, and the PIE videos (about 30 videos for this sample) are not on this machine. What I provide instead is the kit above. Fill the `true_end_reason` column in `p0b_sample.csv` (JAAD strips are ready to use; PIE needs the 30 listed videos).

**Consequence for the rest of the pilot:** phases 1-3 were run with the typing treated as provisional. Every downstream claim is conditional on G0, and the final decision table in `results_P3.md` says so.

## Evidence-level reminder
The audit shows that on these annotations negative PIE labels coincide with border exits while the ego is moving. It does not show that these are "car passed" events (that is G0).

