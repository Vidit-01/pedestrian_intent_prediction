# E0 gate failure memo

Config sha256: `60e3543174bc12bd914c029c17a5f692050718c7e2db9036d68ed99d5f2ae744`

Failing gates: **G1, G2, G3**. Pending: none.

| Gate | Status | Key values |
|---|---|---|
| G0 | PASS | rho (crossing, default) = 0.165 |
| G1 | FAIL | coverage ped_hi = None, ped_any = 0.178 |
| G2 | FAIL | {"n_windows": 1149, "n_tracks": 222, "auc_base": 1.0, "auc_full": 0.9986312706900943, "delta_auc": -0.0013687293099057252, "delta_auc_ci": [-0.004651033775043889, 0.0], "delta_auc_boot_se": 0.0012804358738137233, "ll_improvement_per_window": -0.020904394719786324, "ll_improvement_ci": [-0.0491741459801245, -0.002404233177218879]} |
| G3 | FAIL | MDE = nan, G2 effect = -0.0013687293099057252 |
| G4 | FAIL | compare step at pedestrian vs placebo onsets: speed_only: ped 0.135 vs placebo -0.091; box_only: ped -0.048 vs placebo -0.109; box_speed: ped 0.009 vs placebo -0.115 |

Per pilot.md N1.5 the leakage thesis stops here (or pivots). See gates.json for every value.