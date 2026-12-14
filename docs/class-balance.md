# Does training on JAAD_all solve the imbalance?

[Overview](../README.md) · [Crossing models](crossing-models.md) · [Intent and timing](intent-and-timing.md)

**It helps distinguish the extra tracks, but the annotated cases remain difficult.** Equal class weighting on All correctly rejected 387 more default negatives and four more annotated negatives than weighted BEH training. It also missed 21 more positives. That trade-off explains why the overall score improved while the behavioral score fell.

## What changes when we add data?

These are eligible people under the fixed first-16-frame protocol, one example per track. BEH consists of the first two label columns. All adds the third.

| Split | Positive intent | Annotated negative | Default negative | BEH total | All total | All videos |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Training | 158 | 26 | 839 | 184 | 1,023 | 168 |
| Validation | 23 | 5 | 118 | 28 | 146 | 28 |
| Test | 123 | 49 | 618 | 172 | 790 | 113 |

The 158 training positives include 124 people with crossing code 1 and 34 with code 0. The 26 annotated negatives come from 21 videos. BEH is 85.9% positive in training. All is 15.4% positive. **Adding 839 people reverses the imbalance.** The parser assigns them zero without a behavioral intent observation. They receive intent loss only.

The test mix creates a useful sanity check. A hypothetical classifier that knew only whether a track had behavioral annotations and called every such track positive would get all 123 positives and 618 of 667 negatives right. Its balanced accuracy would be 96.3% on All and 50% on BEH. The model does not receive this indicator. Visible characteristics may still correlate with annotation status.

## Controlled comparison

Keep the [full forecaster](intent-and-timing.md) fixed. Use JAAD alone with the same frozen visual features, seeds 17, 42 and 97, and annotated minibatch membership per seed across conditions. Two T4s ran nine independent fits each. Every model trained for 20 epochs and 10 optimizer updates per epoch. Batch sizes differ because the number of default negatives varies.

| Training condition | Positive draws | Annotated negative draws | Default negative draws | Intent loss shares in column order |
| --- | ---: | ---: | ---: | --- |
| `beh_natural` | 158 | 26 | 0 | Proportional to counts |
| `beh_balanced`, reference | 158 | 26 | 0 | 50%, 50%, 0% |
| `all_natural` | 158 | 26 | 839 | Proportional to counts |
| `all_balanced` | 158 | 26 | 839 | 50%, 1.50%, 48.50% |
| `all_rotating` | 158 | 26 | 132 | Proportional to counts, exactly 1:1 by class |
| `all_source`, primary candidate | 158 | 26 | 839 | 50%, 25%, 25% |

Draws count unique people per epoch. The intent objective sums the mean binary cross-entropy within each source multiplied by its share. For ordinary class weighting, all 865 negatives have equal individual weight. Only 26/865 of the negative loss then comes from annotated people. The source-weighted version allocates half the negative loss to that small group.

The rotating sampler walks through a seeded permutation of all 839 default negatives, wrapping at the end. Every default negative appears three or four times over 20 epochs. Selected checkpoints came from epochs 2–3 and therefore saw only 264–396 distinct default negatives.

**Selection and scoring.** Use AdamW, gradient clipping and auxiliary supervision as in the full model. Select each checkpoint by minimum class-balanced binary cross-entropy on All validation. This gives equal weight to mean positive and mean negative losses. Keep the logits free of the earlier prior adjustment. Average sigmoid scores across seeds. The primary decision threshold is 0.5. A secondary threshold maximizes All validation balanced accuracy on a 0.01–0.99 grid, favoring proximity to 0.5 in ties. Freeze it before testing. These scores may need calibration.

## Results at the fixed 0.5 threshold

Balanced accuracy (BA) gives positive and negative recall equal weight. Correct rejections are split by label source. Every test condition sees the same positives.

| Training | All AUROC | All BA | BEH AUROC | BEH BA | Positives caught / 123 | Annotated rejected / 49 | Default rejected / 618 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BEH natural | 0.565 | 50.00% | 0.593 | 50.00% | 123 | 0 | 0 |
| BEH balanced | 0.587 | 53.02% | 0.623 | 53.70% | 107 | 10 | 117 |
| All natural | 0.784 | 53.32% | 0.529 | 49.98% | 10 | 45 | 612 |
| All balanced | 0.806 | 73.79% | 0.542 | 49.25% | 86 | 14 | 504 |
| All rotating | 0.798 | 72.59% | 0.618 | 52.31% | 86 | 17 | 485 |
| All source-weighted | 0.736 | 66.66% | 0.586 | 52.90% | 100 | 12 | 335 |

The unweighted extremes show the effect of the training prior. BEH natural predicted everyone positive. All natural missed 113 positives. Its validation-selected cutoff of 0.17 recovered 91/123 positives and raised All BA to 71.92%, while BEH BA stayed at 50.26%. Changing the cutoff alone did little to separate the annotated classes.

### How much improvement is supported?

Differences below are percentage points of balanced accuracy relative to BEH balanced. The 95% intervals use 4,000 paired resamples of entire test videos, conditional on the fitted models.

| Training | All difference and interval | BEH difference and interval |
| --- | ---: | ---: |
| Source-weighted, planned comparison | +13.65 [10.16, 17.12] | −0.80 [−11.10, 7.67] |
| Class-balanced | +20.77 [15.18, 26.22] | −4.45 [−16.84, 6.00] |
| Rotating | +19.57 [14.71, 24.19] | −1.39 [−12.39, 8.10] |

All three improve All BA. Every BEH interval includes zero. The planned source-weighted comparison and the best observed All score belong to different models. There were only five annotated validation negatives. The intervals exclude training variability and have no adjustment for multiple comparisons or prior use of the test videos.

[Validation and test results](results/class-balance.csv) include average precision and confusion counts. `decisions` denotes 0.5. `at_validation_threshold` uses the frozen cutoff. [Paired intervals](results/balance-intervals.csv) store proportions, so multiply differences by 100 for points.

## Exploratory matched sampling

Training positives had median box height 98.5 pixels, annotated negatives 84.5 and default negatives 67. Default negatives tended to be farther from the image center. A classifier might infer the annotation source from geometry. To test this possibility we changed the sampling rule while retaining a small motion model.

1. Split the **training videos only** into five stratified group folds. Keep the official validation and test people outside the experiment.
2. Represent each track with four samples of normalized box size, position and motion, giving 36 inputs. Standardize using annotated training-fold examples. Train an MLP with 32 and 16 hidden units, GELU activations, AdamW at 0.002 and weight decay 0.01. Use three seeds and 20 epochs.
3. In each training fold draw enough default negatives to equalize classes after retaining all annotated people. For the matched variant, take random positive anchors and sample one of the ten nearest remaining default negatives per anchor. Use standardized last-observed foot coordinates and log height. Sampling is without replacement inside an epoch.
4. Average the three predictions for each held-out track and pool across folds. Compare against rotating negatives on identical folds.

| Sampling | All BA | BEH BA | BEH AUROC | Annotated rejected / 26 | Positives missed / 158 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Random rotation | 78.21% | 59.79% | 0.706 | 12 | 42 |
| Geometry matched | 76.77% | 66.85% | 0.722 | 16 | 44 |

The BEH change was +7.06 points with a 95% video interval of −1.80 to +17.31. This [training-only pilot](results/sampling-pilot.csv) used a box-motion MLP. Matched sampling has yet to be tested in the full transformer.

## Evaluation safeguards and next decision

The full run checked disjoint videos and identities, plus 4,423 unique observed frame hashes across 309 videos for exact cross-split duplication. Test manifests entered after selection and scoring labels after forecasting. Verification covered saved forecast hashes, ensemble metrics, counts, weights and validation cutoffs. Frame hashes cannot exclude near-duplicate driving scenes or dependence introduced by previous research on these videos.

The next controlled comparison should keep the representation fixed and evaluate matched versus rotating negatives on video-disjoint development folds. Report positive recall at a fixed annotated false-alarm rate and report default-negative errors separately. Any subsequent hard-negative mining should use training-fold predictions only. A fresh evaluation set would be needed for a confirmatory claim.
