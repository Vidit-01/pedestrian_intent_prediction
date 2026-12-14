# Deviations

Departures from the original RF-JEPA protocol and from the Prompt 1 brief, with reasons. Written before the diagnostic ran, and extended if anything changes.

1. **Extended simulator (`src/rs_env.py`, "ReactGrid-RS").** The pilot's ReactGrid has no predictable exogenous walker and no deterministic or stochastic pairs of the same policy, so it cannot produce the required categories. `reactgrid.py` is unchanged; `rs_env.py` imports it. This is the smallest modification that gives a 2×3 design of behaviour and stochasticity.
2. **Avoiders are not included.** They add a fourth behaviour without adding a cell to the required 2×2 table.
3. **Look-alike rendering in the main dataset.** Every entity looks the same, so behaviour can't be read from appearance. This differs from the pilot's `mixed` setting and differs by construction from any pilot number.
4. **Yielder parameters are recalibrated** (score = −1.9 + 0.03·gap − 2.0·closing; threshold −2.0 for the deterministic variant). This was done using simulator ground truth only, before any model trained on the new dataset, to give yielders meaningful responsiveness. Yielders remain only moderately responsive (R ≈ 1.4–1.7 px vs 12–13 px for followers) because they respond only while waiting at the curb. They are treated as "moderate" responsiveness.
5. **Exogenous noise is raised** (momentum 0.85, scale 0.4) so that random walkers have clearly high intrinsic stochasticity (U ≈ 4.7 px at h = 8), matching this phase's purpose. The pilot had reduced it for a different reason.
6. **New counterfactual set:** 9 plans (logged + the 8 pilot plans) × 16 common-random-number noise draws, because the pilot's set used CRN for only one sample and had no logged-action rollout.
7. **Models are retrained.** The behaviours differ from the pilot's, and only RF-JEPA has checkpoints for all 3 seeds. Pilot checkpoints are preserved and untouched.
8. **Training budget matches the pilot's token models** (2,400 steps, batch 64, lr 3e-4) so results relate to it. This is short, and the results below may partly reflect it.
9. **Uncertainty tests apply only to RF-family models.** CF-JEPA, CF-JEPA+a and LeWM are deterministic and emit no uncertainty. Ensemble disagreement across seeds is not used as a substitute, since it measures something different.
10. **The downstream question is addressed only through a plan-selection proxy,** because ReactGrid has no planning benchmark. It is labelled exploratory.
11. **One environment only.** The brief asks not to claim a general phenomenon from one environment, and no second reactive environment exists in this project.
12. **The ground-truth-state MLP is a capacity control, not a world model.** It uses true positions and category labels and is deterministic.

## Added after the run

13. **T1's statistic broke down.** I_U divides by the predicted-spread difference between E1 and E0, which is approximately zero, because RF-JEPA's spread does not vary with intrinsic stochasticity. The test was left in its pre-registered form and reported as not interpretable; no replacement statistic was substituted. The component values are reported in `RESULTS.md` §4.
14. **The AUC and recovered-response components in `RESULTS.md` §5** were recomputed locally from the kernel's saved rollouts and the same simulator seeds (category counts matched the kernel's validation output). They add detail only and don't change any confirmatory result.
