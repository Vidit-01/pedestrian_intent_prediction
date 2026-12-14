# Crossing models and visual experiments

[Overview](../README.md) · [Intent and timing](intent-and-timing.md) · [Class balance](class-balance.md)

These experiments ask how much the camera view, target appearance, motion and context help predict the track's crossing label. Results below are test AUROC unless stated. A change of cohort, supervision or checkpoint rule can move the score independently of architecture.

## 1. Full crossing benchmark

The [builder](../build_jaad_samples.py) takes 16 frames at a stride of three between windows, with nominal times to event of 30 through 60 frames. A track needs at least 76 frames. Every eligible pedestrian contributes eleven windows with the same track label.

| Population | Train windows | Validation windows | Test windows | Positive share, train → test |
| --- | ---: | ---: | ---: | ---: |
| BEH | 2,134 | 242 | 1,881 | 82.5% → 62.6% |
| All | 8,613 | 1,265 | 6,732 | 20.4% → 17.5% |

Always predicting crossing on BEH gives 62.6% accuracy. Always predicting no crossing on All gives 82.5% accuracy and zero recall. Both score 0.500 AUROC.

### Recurrent and multimodal baselines

| Inputs | BEH | All |
| --- | ---: | ---: |
| Last-frame logistic regression | 0.475 | 0.839 |
| GRU with boxes | 0.464 | 0.866 |
| GRU with boxes and vehicle action | 0.515 | 0.872 |
| GRU with boxes, vehicle action and box velocity | 0.603 | 0.906 |
| ACIT with appearance, flow, segmentation and kinematics | 0.700 | Unrun |

Each column uses matching training and test populations. Neural results average individual AUROCs over seeds 0, 1 and 2.

- **[GRU](../models/gru.py).** Each stream projects to 128 dimensions, applies ReLU and runs its own GRU. Concatenate final states and classify through a 64-unit hidden layer. AdamW used learning rate 0.001, weight decay 0.01, batch size 64, unweighted loss, up to 100 epochs and patience 10. The field called `speed` is a categorical vehicle action. With all three streams, BEH sensitivity reached 96% but specificity was only 10.4%.
- **[ACIT](../models/acit.py).** Frozen Swin-V2-B features represent local RGB and flow, global segmentation and flow. RAFT supplies flow and SegFormer supplies segmentation. RGB self-attention and flow-guided attention feed multimodal fusion with box and vehicle streams. A temporal transformer reads the sequence. Training used class weighting, Adam at 0.00002, dropout 0.3 and two-GPU distributed training. Each seed selected the first completed epoch. The 22-person validation set and changed loss weights limit attribution to pixels. All feature extraction was too large for the original run.

### Image transformers and pose graphs

The [collaborator report](https://github.com/Vidit-01/pedestrian_intent_prediction/blob/68bafc47df4408bcbf2028cfd09d12a505195af4/Siddhesh/docs/RESULTS.md) records two rounds. The first used the official validation split and early stopping. The second pooled training and validation, used five video-grouped folds, fixed epoch budgets, exponential moving averages and out-of-fold model selection. Fold models predicted the same official test videos.

| Family | Architecture and training | Grouped test result |
| --- | --- | --- |
| Dense ViT | ViT-S/16 on eight 224 × 224 crops, temporal transformer over frame summaries and a second transformer over box changes. Freeze six initial blocks, train ten epochs with warm-up, cosine decay and clip-consistent jitter. | BEH 0.674, up from 0.656 in round one. |
| Routed ViT | A clip summary after block six gates heads in blocks 7–12. Compare soft gates, sparse top-three selection and feature-wise scaling and shifting (FiLM). | BEH 0.694, 0.634 and 0.644 respectively. Routing varied little by input. The paired mean seed gain for soft gating was 0.003, 95% interval −0.022 to 0.028. |
| Pedestrian Graph+ | ViTPose skeleton, adaptive graph and temporal convolutions, with image and vehicle gates. Compare the released recipe, regularization and hyperparameter search. | BEH 0.693, 0.720 and 0.671. Tuning raised out-of-fold AUROC to 0.779 but transferred poorly. All training remained incomplete. |
| GTransPDM | Twenty pose nodes, four graph convolutions, position, velocity, relative depth and ego encoders, then a four-layer transformer. The paper-style run used 32 epochs of AdamW at 0.00005. | Grouped BEH 0.721 and All 0.910. Paper-style BEH 0.713 and All 0.899. |

**Hold the test people fixed.** On the same 1,881 BEH windows, changing the training pool from BEH to All raised the complete GRU from 0.603 to 0.724 and grouped GTransPDM from 0.721 to 0.762. The latter used probability ensembles and reconstructed row order, checked against the label sequence. The training population, validation distribution and negative mix all changed. This prompted the [controlled sampling experiment](class-balance.md).

## 2. Where should the model look?

The foveation study compared dense frames with lower-cost layouts using frozen CLIP ViT-B/16 and temporal classifiers. Two observations per pedestrian ended 54 and 36 frames before the endpoint. The main comparison excluded early pilot clips and retained **242 windows from 59 test videos**. These are different from the 242 BEH validation windows above.

| Experiment | Finding on this subset |
| --- | --- |
| Uniform grid, pedestrian-centered detail, mixed detail and dense input | Mean seed AUROC was 0.742, 0.714, 0.741 and 0.763 respectively. The uniform score of 0.882 came from an earlier 50-window pilot. A recurrent canvas helped image reconstruction more than crossing prediction. |
| Temporal heads and region selection | Attention, decision tokens and lightweight fine-tuning showed no consistent advantage over a GRU. Irregular native regions scored 0.606 versus 0.723 for matched rectangles. Motion residual training scored 0.744, while constant velocity still gave lower displacement error. |
| Combining appearance and pose | Standardize classifier logits, combine CLIP, Graph+ and GTransPDM with weights 0.50, 0.25 and 0.25, then calibrate on validation. Hybrid CLIP rose from 0.740 to 0.792. The pose models also bring ego and motion information. A distilled box-motion student with CLIP reached 0.703. |
| Fixed body detail | Matched ensembles scored 0.770 for dense CLIP, 0.769 for six body-detail tokens and 0.810 for body detail plus pose. The last model caught 136/150 positives and falsely flagged 53/92 negatives. Its gain over body detail alone had a 95% interval of −0.014 to 0.109. |
| Auxiliary experts and routing | Six-frame, class-balanced walking and looking experts with pose scored 0.811 versus 0.810 for matched crossing heads. Routing among body, feet/road and split views scored 0.807 with pose. Road-based routing reached 0.806, with valid geometry on 126/242 windows. |
| Shared scene features | Reusing scene tokens across two pedestrians reduced median CPU time from 971 to 523 ms on seven validation clips, excluding decoding and tracking. The accuracy comparison had only 14 validation observations. |

The 98-token layout was a compute experiment. Larger views remained eligible. Only nine of the 59 videos contained both outcomes. Repeated experimentation on these clips and few simultaneous opposite-label pairs make it difficult to establish whether the model distinguishes people in the same scene.

### Vision-language alternatives

The [CLIP](https://github.com/Vidit-01/pedestrian_intent_prediction/blob/d9948973f7bdaee7e73da56c89cd3907ba485f9a/PIP_CLIP%20%281%29.ipynb) and [Qwen](https://github.com/Vidit-01/pedestrian_intent_prediction/blob/d9948973f7bdaee7e73da56c89cd3907ba485f9a/PIP_Qwen.ipynb) notebook tests sampled a random eligible horizon per person. CLIP ViT-L/14 zero-shot and probe scores were 0.522 and 0.582 on 40 examples. Handwritten Qwen2.5-VL prompts reached 0.766 on 39 valid examples. Optimized prompts ranked examples at 0.663–0.675 but labeled every valid example positive at the operating threshold. No completed Qwen LoRA test was available.

On the separate 242-window comparison, SmolVLM2 fusion scored 0.617 in the CPU run and 0.572 in the GPU-selected run. Binary visual heads scored 0.513–0.551. Gemma vision features scored 0.629 frozen, 0.602 with low-rank adaptation and 0.626 after alignment. Matched CLIP reached 0.688.

## 3. What can we infer about a particular person?

A timing audit found that 56 of 107 positive BEH test tracks lacked a recorded onset and already had a crossing flag by the first sampled cutoff. The parser can fall back to the track end. Restricting the body-detail plus pose model to the 137 qualifying windows changed AUROC from 0.810 to 0.720. Both the timing and the people included changed.

The subsequent cue study used **215 windows from 108 people** with 99 positives and 116 negatives. A regularized logistic classifier combined two 768-dimensional CLIP vectors for scene and person with location. Three repeats of five video-grouped development folds selected extras by log loss.

| Feature comparison | AUROC |
| --- | ---: |
| Scene alone / person alone | 0.796 / 0.668 |
| Scene + person + location | 0.795 |
| Base + box motion / annotated vehicle action | 0.830 / 0.833 |
| Base + annotated body direction / walking / looking | 0.853 / 0.799 / 0.793 |
| Base + estimated head / torso / neighbor features | 0.786 / 0.786 / 0.754 |
| Selected motion + head model / all automatic cues | 0.837 / 0.783 |

[All 69 cue comparisons](results/cue-study.csv) include reference models and paired intervals. The selected model retained 96/99 positives and cut false alarms from 87 to 59. The AUROC gain had a 95% interval of −0.044 to 0.124. Log loss fell from 0.687 to 0.591. Adding head cues to motion alone gained just 0.007 AUROC. A follow-up with human body and vehicle labels reached 0.902. That requires annotation at inference.

**Social context.** A stationary pair facing one another triggered false alarms for both people at both cutoffs. Only nine test windows met the persistent mutual-facing criterion. Five involved walkers who later crossed. Mutual-facing features scored 0.879 versus 0.886 with proximity controls. A rule suppressing every facing pair would miss crossings.

**Sidewalk direction and camera motion.** Usable curb geometry existed on 118/215 windows. Direction relative to the edge scored 0.822 versus 0.824 with speed and edge controls. On 70 standing-target windows with ego motion possible, stabilization reduced median apparent displacement from 0.358 to 0.106 box heights. It changed the direction category in 39/118 valid windows. An approximate range measure marked 195/215 people as approaching, including 103 negatives. An approaching vehicle can close distance to a stationary pedestrian. We therefore keep relative range, stabilized movement and curb-normal movement separate.

## 4. Dual-view training and resolution

**Fine-tuned pilot.** A shared ImageNet ResNet-18 encoded 96 × 96 scene and person crops. One GRU encoded the 16 boxes, differences and vehicle actions. A second GRU used background-compensated displacement, approximate lateral and depth changes, reliability and validity. The control zeroed this branch. A local similarity warp and a focal length assumption of 0.8 image widths provided a rough world-motion proxy.

Train each cohort independently for eight epochs with fixed batch-normalization statistics, inverse-frequency positive weighting and train-only normalization. Learning rates were 0.00002 for the CNN and 0.001 for other parameters. Select by validation AUROC and average probabilities for seeds 17, 42 and 97. Recovered interactive predictions gave BEH 0.7000 → 0.7037 and All 0.8987 → 0.8976 when adding stabilized motion. Both All-trained models scored about 0.719 on BEH.

**Frozen-feature screen.** A separate two-GPU run split video extraction and training jobs across T4s. It tested ResNet-18/50, ConvNeXt-Tiny and DINOv2-S with linear, nonlinear, gated, self-attention and pedestrian-query cross-attention fusion. Cross-attention exposed 12 spatial scene tokens. Self-attention used modality tokens. The comparison changes spatial information and parameter count.

Train for ten epochs with positive weighting, AdamW at 0.0007 and weight decay 0.01. For each of 32 configurations and two populations, run three seeds. Mean validation AUROC selected a winner per population. Only the winners and two fixed controls received test evaluation. The 96-pixel model won All validation and was already a control.

| Training pool and configuration | Crossing AUROC on matching test | Crossing AUROC on BEH | Rescored intent AUROC on BEH |
| --- | ---: | ---: | ---: |
| BEH, ResNet-18, 96 × 96 both | 0.661 | 0.661 | 0.638 |
| BEH, ResNet-18, 384 × 216 scene, 224 × 224 person | 0.730 | 0.730 | 0.726 |
| BEH, ResNet-50, 640-wide cross-attention | 0.737 | 0.737 | 0.744 |
| All, ResNet-18, 96 × 96 both | 0.899 | 0.711 | 0.666 |
| All, ResNet-18, 384 × 216 scene, 224 × 224 person | 0.921 | 0.763 | 0.730 |

The larger linear model improved All AUROC with a paired 95% interval of +0.003 to +0.044. BEH's interval was −0.008 to +0.157. Aspect ratio also changed. Cross-attention generated 73 more BEH false alarms than the 384-wide linear model at 0.5. On the stricter behavioral slice it scored 0.738 versus 0.801.

**Why rescore?** Of 704 negative BEH crossing windows, 242 have track code 0, meaning positive intent. They explain 198 of the cross-attention model's 559 crossing false alarms. Only 837 of 1,991 behavioral decision-point windows matched stored forecasts. Replacing labels on old windows gives a retrospective comparison. The [fixed-observation model](intent-and-timing.md) produces new forecasts.

[Validation screen](results/visual-validation.csv) gives mean and standard deviation across seeds. [Ensemble results](results/crossing-rescored.csv) use `crossing_auc` for the original task and `auc` for intent. `strict` denotes the secondary timing audit.
