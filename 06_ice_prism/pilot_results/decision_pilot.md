# decision_pilot.md: ICE-PRISM

**Status: not a full pilot.** Gates 0, 1 and 1b were run computationally. Gates 2 and 3 on human data have not been run, so the central hypothesis (P-H4) is **untested on people**.

## Decision on the computational gates

| Gate | Outcome | pilot.md consequence |
|---|---|---|
| **Gate 0** | Not passed: observational variables are available, but event labels, participant IDs, a confirmed controlled dataset and ethics approval are all missing | "GO if … ethics approval is realistically obtainable, and a controlled manipulation is feasible." I can't establish either from here |
| **Gate 1** | Not passed: agreement not evaluable; proxy events do not beat a Markov baseline on PIE or JAAD | Do not build the factorised event model on these labels. Needs real double annotation before any further decision |
| **Gate 1b** | Pipeline check passed (contrast recovery r = 0.72 / 0.69 / 0.80) | Pipeline is sound as a sanity check |
| **Gate 1b, M3/M4 vs M2-all** | **No benefit** at any sample size tested (N = 20–120); effect shrinks to zero | Strong signal that the same comparison on human data is likely null |
| **Gate 2, Gate 3** | **Not run** | Blocked on a human study |
| **JEPA test** | Deferred | Protocol places it after Gate 3 |

## Recommendation

**Do not build the full ICE-PRISM architecture.** Do not start a human study on the response-signature claim as currently specified.

The relevant rule in pilot.md §9 is: *"Conditional predictor works, signature and response loss add nothing → Stop central claim. Keep action-conditioned prediction only if independently valuable."* That row applies formally to Gate 3 on human data, which wasn't run. But the synthetic world was the most favourable case the pipeline will ever see: known ground truth, plentiful randomised data, no annotation noise. If the response objective adds nothing there, a 20–30 participant human study is very unlikely to show it.

Action conditioning itself did matter strongly in simulation (held-out NLL 0.91 vs 1.16 without it). The evidence points toward keeping an action-conditioned predictor, rather than the response signature.

## What would change this

1. A different response objective or a richer simulated pedestrian (individual heterogeneity that a signature can exploit) showing a real gain over M2-all, on synthetic data first.
2. A real controlled dataset, for which the leads are listed in `GATE0_AUDIT.md`.
3. Human double annotation for Gate 1, if event states remain of interest.

## Items only you can do

- Decide whether a VR or simulator study is realistic, and obtain ethics approval.
- Arrange double annotation of an event subset, using `EVENT_HANDBOOK.md`.
- Contact the authors of the controlled datasets in `GATE0_AUDIT.md`.

Details: [`RESULTS.md`](RESULTS.md). Departures from the plan: [`deviations.md`](deviations.md).
