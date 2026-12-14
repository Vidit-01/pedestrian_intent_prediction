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
