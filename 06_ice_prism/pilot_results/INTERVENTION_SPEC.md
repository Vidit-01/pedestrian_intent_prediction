# Vehicle-intervention specification

**Status: implemented in the Gate 1b simulator only.** This is a starting specification for a Gate 2 VR study, not a validated protocol.

## Profiles

All profiles share an identical pre-divergence phase (constant speed). Divergence is at the prediction time, and the vehicle is non-adaptive. Candidate inputs include speed, acceleration and distance over the horizon.

| Level | Family | Deceleration | Speed floor | Role in Gate 1b |
|---|---|---|---|---|
| 0 | Maintain speed | 0 | Initial speed | Training; **reference a₀** |
| 1 | Gradual | 1.0 m/s² | 50% of initial | Training |
| 2 | Gradual | 2.0 m/s² | 50% of initial | **Interpolation hold-out** |
| 3 | Gradual | 3.0 m/s² | 50% of initial | Training |
| 4 | Yield and stop | 2.5 m/s² | 0 | Training |
| 5 | Yield and stop | 4.0 m/s² | 0 | **Extrapolation hold-out** |

Simulation settings: 0.25 s steps, 2 s pre-divergence history, 2 s horizon, initial distance 35–70 m, initial speed 9–13 m/s. Check physical feasibility before any human use: at these settings the stopping distance fits within the initial distance, but this needs re-verifying for a real study's geometry.

## Required for a Gate 2 study (from `pilot.md`)

- Randomise and counterbalance order; exclude practice trials; record trial number.
- Identical initial pedestrian and vehicle states; prediction time at or before divergence.
- Log the *assigned* profile, not only the realised trajectory.
- Same instructions in all conditions; physically feasible braking.
- Ethics approval, consent, VR motion-sickness screening, rest intervals and withdrawal.
- Feasibility sample of about 20 to 30 participants with repeated trials per condition.

Gate 1b suggests that sample size wouldn't detect a response-signature benefit. See [`RESULTS.md`](RESULTS.md) before committing to it.
