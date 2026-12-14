# Decision: are responsiveness and stochasticity conflated in existing world models?

**Evidence classification under the frozen rule: INCONCLUSIVE.** No confirmatory test showed conflation in any model family. The rule cannot return NOT SUPPORTED because some confidence intervals were too wide to exclude the thresholds (mostly T1, whose statistic broke down; see [`RESULTS.md`](RESULTS.md) §4).

**In plain terms: this diagnostic gives no support for a standalone "responsiveness–stochasticity conflation" paper.** The hypothesised conflation was not observed on the response-based tests, and on the only models where uncertainty could be tested, uncertainty carried no information about stochasticity at all.

---

## Answers to the six questions

**1. Do existing world models systematically confuse causal responsiveness with intrinsic stochasticity?**
Not demonstrated. T2, T3F, T3Y and T4R found no effect meeting the threshold in any family. On response tests, the CIs rule out a threshold-sized effect in most cells (exceptions: RF-JEPA T3Y, RF-shared T2).

**2. Is the confusion present across multiple model families or only RF-JEPA?**
No family showed it. Uncertainty-based tests could only be attempted for RF-JEPA and RF-shared, since the others are deterministic.

**3. Does it persist after controlling for factual prediction quality, capacity, coverage and simulator noise?**
Not applicable: there is no effect to control. Simulator noise is ruled out as a confound (precondition V passed, exact CRN). The capacity control is only reliable for followers and walkers.

**4. Can responsiveness and intrinsic stochasticity be independently measured from the available interventions?**
**Yes, in simulation.** Ground-truth R and U vary independently across the six categories, with exact zeros where expected. This is the clearest positive result here, and it applies to the simulator only.

**5. Does the confusion materially affect counterfactual planning or downstream behaviour?**
**Not established.** There is no planning benchmark. The plan-selection proxy shows every model within about 0.02 of a random plan (regret 0.111–0.132 vs 0.124), which is exploratory and shows no meaningful effect.

**6. Is the effect large and consistent enough to justify a standalone paper?**
**No.** No effect was established. The findings below might contribute to a short diagnostic note, not a paper on conflation.

---

## What the data do show

| Finding | Status | Caveat |
|---|---|---|
| RF-JEPA's predicted spread does not track true stochasticity (AUROC 0.50; about 3.6 px in both E0 and E1) | Robust across seeds | Tested only on this implementation at 2,400 steps |
| Stochasticity reduces recovered follower response by 4–6% | Consistent, but small | Well below the 25% threshold |
| Exploration improves CF-JEPA+a's response error by 42% (σ 0 → 1) with factual error nearly flat | Strong, but T5 formally fails (P change 6.1% against a 5% limit) | Confounded with action distribution; σ = 0 has fixed action speed |
| RF-JEPA is no better than baselines on paired response error; pilot G2's yielder advantage was on a distribution metric | Consistent across seeds | One environment |
| RF-JEPA has the lowest spurious response on exo entities | Consistent across seeds | It also recovers less real follower response |

---

## Failure attribution (decided in advance in the plan)

| Candidate | Assessment |
|---|---|
| Insufficient counterfactual coverage | Contributes for CF-JEPA+a (σ = 0 is much worse); does not explain the RF-JEPA results |
| Stochasticity absorbed into uncertainty | **Not observed.** Uncertainty does not vary with stochasticity or follow responsiveness in the hypothesised direction |
| Factual objective ignoring intervention sensitivity | Weakly supported: P and e_R are nearly uncorrelated. Correlation only |
| Representation or capacity | Likely contributes: models are weak even on predictable entities |
| Simulator noise or intervention controls | Ruled out |
| Metric or evaluation artefact | T1's statistic broke down (denominator ≈ 0). Response error avoids the energy-distance issue |

---

## Recommendation

Do not pursue this as a standalone paper in its current form. Two questions would be worth a cheap follow-up only if you want to continue with this line:

1. **Is RF-JEPA's flat uncertainty a training-length problem, or structural?** A longer run or a stochastic policy-readout check would answer this.
2. **Does the exploration effect hold with matched action distributions?** That needs a design with fixed action speed across σ.

Neither should be read as evidence for the conflation hypothesis until tested. These runs used the last of the current Kaggle GPU quota.
