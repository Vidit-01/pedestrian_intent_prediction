# Asset audit: responsiveness vs stochasticity diagnostic

*Audited 9 Nov 2026, before any diagnostic experiment ran. Paths are relative to `Sukuna/`.*

## 1. Simulator and interventions

| Asset | Location | Status |
|---|---|---|
| ReactGrid simulator | `pilot_kaggle/src/reactgrid.py` | Usable, batched, unchanged by this work |
| Unit tests | `reactgrid.py` (`test_reset`, `test_reactivity_mi`, `test_yielder_logistic`) | All passed in the pilot |
| Intervention mechanism | `counterfactual_set`: reset to a stored state, then apply a plan | Exact |
| Common random numbers | Pre-drawn `eps`/`uni` noise per entity | Exact replay exists, but the pilot's counterfactual set uses CRN for **one** noise sample only (sample 0); samples 1-15 use different noise per plan |
| Intervened plans | approach, retreat, stop, circle, 4 random | Usable |

## 2. Behaviour coverage against the required table

| Required behaviour | In the pilot? | Notes |
|---|---|---|
| Deterministic follower | No | Pilot followers have κ = 0.8, so some noise (spread about 0.2 px at h = 8) |
| Stochastic yielder | Yes | |
| Random exogenous walker | Yes | |
| Predictable exogenous walker | **No** | Exo-patrol was dropped from the pilot |
| Deterministic and stochastic versions of the same policy | **No** | Needed for the stochasticity ablation |

**Conclusion:** the pilot's simulator cannot produce the required categories, so a minimal extension is required. It is in `diagnostic/src/rs_env.py`, imports the original simulator without changing it, and is documented in `DEVIATIONS.md`.

## 3. Models and checkpoints

Kaggle outputs: kernels `sukuna-pilot-reactgrid` (ReactGrid) and `sukuna-pilot-pusht` (PushT). Saved locally in this session's scratch directory.

| Model | Checkpoints | Saved predictions | Uncertainty output |
|---|---|---|---|
| RF-JEPA | **3 seeds** (mixed, look-alike, σ-sweep, all-exo, all-reactive) | 3 seeds | Yes: samples from the response policy |
| RF-shared | Seed 0 only | 3 seeds | Yes, via its single pooled latent action |
| RF-exoOnly, Oracle | Seed 0 only | 3 seeds | Yes |
| CF-JEPA+a | **Seed 0 only** | 3 seeds | **None**: deterministic |
| CF-JEPA (token) | **Seed 0 only** | 3 seeds | **None** |
| LeWM (token) | Seed 0 only | 3 seeds | **None** |
| Global-latent LeWM, CF-JEPA | Seed 0 only | 3 seeds | None; they never encoded position (probe about 19 px) |

Saved predictions (`runs/*.npz`) hold counterfactual rollout means (300 states × 8 plans × 8 horizons × 7 entities) and h = 8 samples, for all 3 seeds and every model.

**Limitations of reusing them:**
- No logged-action (factual) rollouts were saved, so factual predictability can't be computed from them for models lacking checkpoints.
- Only RF-JEPA has checkpoints for every seed, so seed-level factual analysis of CF-JEPA+a isn't possible.
- Saved rollouts cover only the pilot's four behaviours.

## 4. Metrics that already exist

| Metric | Where | Limitation for this question |
|---|---|---|
| Counterfactual position error per class | `gates_rg.py` | Mixes factual noise with response quality; yielders use a different metric |
| Energy distance (yielders) | `gates_rg.py` | Penalises deterministic models on stochastic entities by construction |
| r_i, γ_i (RF-JEPA) | `models.py` | Model-specific and unstable across seeds in the pilot |
| Action-gradient norm | `train.py` | Local sensitivity of predicted tokens, not an intervention response |

No existing metric separates responsiveness, stochasticity and factual predictability.

## 5. Pilot findings relevant here

| Finding | Number | Interpretation limit |
|---|---|---|
| RF-JEPA far better on yielders | Energy distance 2.78 vs 6.29 | Could reflect sampling alone |
| RF-JEPA worse on followers | 2.55 vs 1.65 px | Unexplained |
| r_i AUROC | 0.64 (per seed 0.34, 0.77, 0.80) | Pooled entities, seed instability |
| Recovery best at σ = 0 (0.81) | Sweep used 1,000 episodes at σ = 0.3 and 500 otherwise | Confounded by episode count and a bad seed |

## 6. What this phase needs

| Need | How |
|---|---|
| Four behaviour categories plus deterministic and stochastic variants | `rs_env.py`, a 2×3 design |
| CRN across all plans | New counterfactual set: 9 plans × 16 CRN noise draws |
| Factual rollouts | Plan 0 = logged actions, in the new evaluation |
| All seeds for all models | Retrain on the new dataset (necessary: the behaviours differ, and 2 of 3 seeds lack checkpoints) |

## 7. Other assets

- Published LeWM weights and dataset (Hugging Face `quentinll/lewm-pusht`), PushT harness (`pusht_g6.py`). Out of scope here: PushT has no entities that respond to the agent as an independent agent.
- The G1 re-test on global-latent baselines is still running separately and does not feed this analysis.

## 8. Limits this audit sets

- **One environment.** A finding here cannot be generalised beyond ReactGrid-RS.
- **Only RF-family models emit uncertainty.** Tests of uncertainty cannot be run across model families; only the response-based tests can.
- **No planning benchmark exists for ReactGrid.** Downstream effects can only be tested through a limited plan-selection proxy.
