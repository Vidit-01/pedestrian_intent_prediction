# Pedestrian intent prediction from an ego vehicle

Given 16 observed frames and a tracked pedestrian, can we predict **whether the person intends to cross** and **when they will first enter a crossing state**? This repository studies those questions on JAAD, with PIE used for a transfer experiment.

**Finding as of 14 December 2026.** Training on all eligible JAAD tracks with equal weight per class raised balanced accuracy on JAAD_all from 53.02% to 73.79% compared with class-balanced behavioral training. On the same 172 behaviorally annotated test pedestrians, balanced accuracy went from 53.70% to 49.25%. Most of the gain came from rejecting pedestrians assigned negative labels by default. The experiments have yet to establish a reliable gain on annotated non-crossers.

## Experiment guide

| Research question | Where to start |
| --- | --- |
| Which input cues and architectures helped? | [Crossing models and visual experiments](docs/crossing-models.md) covers recurrent networks, ACIT, visual transformers, pose graphs, vision-language models, foveation, ego motion and fusion. |
| How do head direction, gait, neighbors and road context enter the model? | [Intent and timing](docs/intent-and-timing.md) gives the architecture diagram, loss, inference equations, residual gates, ablations and PIE training procedure. |
| Does training on All fix the class imbalance? | [Class balance](docs/class-balance.md) compares six full-model training strategies, the matched sampling pilot, error counts and uncertainty. |
| Where are the numbers? | [Aggregate results](docs/results/) includes validation and test metrics. Each guide links the relevant tables and explains the populations. |

## What a prediction means

The [JAAD parser](https://github.com/ykotseruba/JAAD/blob/d2feeac998366e47ecc54e5533c8a3fa61141dda/jaad_data.py) distinguishes the track attribute from the frame-by-frame crossing state. A positive intent label is a dataset proxy. The target's private intentions are unobserved.

| Behavioral track attribute | Historical crossing target | Intent target |
| --- | ---: | ---: |
| −1 | 0 | 0 |
| 0 | 0 | 1 |
| 1 | 1 | 1 |

**BEH** contains behaviorally annotated tracks. **All** includes BEH and additional tracks with parser-default negative labels. The latter have no annotated onset target. Pedestrian boxes and identities are supplied. The scores exclude detector and tracker errors.

## Which evaluations can be compared?

| Evaluation | Test sample | What determines the cutoff? |
| --- | --- | --- |
| Historical crossing benchmark | BEH 1,881 windows from 171 people, All 6,732 from 612 | Eleven overlapping windows per track, ending 30–60 frames before an annotated endpoint or fallback. |
| Foveation and pose | 242 windows from 121 people in 59 videos | Two windows per person, excluding initial pilot videos. |
| Cue study | 215 windows from 108 people in 54 videos | Retrospective filtering for first onset 30–60 frames ahead or sufficient negative follow-up. |
| Fixed observation | BEH 172 people, All 790 | One prediction after the first 16 consecutive frames. Observed crossing at or before cutoff excludes a behavioral track. |

The fixed observation protocol is the current reference. Changing the cutoff rule changes who is eligible and what the model can see. In particular, **0.921 crossing AUROC on historical All windows and 0.806 intent AUROC on fixed All observations measure different tasks**.

AUROC uses continuous scores. Balanced accuracy averages sensitivity and specificity at a stated threshold. Computing ROC AUC after converting scores to binary decisions gives that same single-threshold balanced accuracy. Repeated windows from one video are correlated. The official test videos have also informed multiple research iterations, so these comparisons remain exploratory.

## Code and scope

The public baseline path includes the [sample builder](build_jaad_samples.py), [feature extraction](extract_jaad_visual.py), [training](train.py), [evaluation](evaluate.py), [GRU notebook](kaggle/baseline_a_gru/baseline_a_gru.ipynb) and [ACIT notebook](kaggle/baseline_b_acit/baseline_b_acit.ipynb). The guides also cover experiments from collaborator branches and separate research runs. This documentation release contains aggregate results only. Later training code, private notebook exports, images, individual predictions and checkpoints are outside this release.
