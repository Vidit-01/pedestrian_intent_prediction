# Predicting intent and the time to first crossing

[Overview](../README.md) · [Earlier architectures](crossing-models.md) · [Class balance](class-balance.md)

A pedestrian may intend to cross and still wait for the vehicle. We model the track-level intent label and the time until the first observed crossing separately. The model can therefore predict high intent alongside low short-term crossing risk.

## Observation and supervision

Use the official JAAD video splits. For each person, observe the first 16 contiguous annotated boxes, require a visible or partly visible target at frame 16, and exclude behavioral tracks with an unknown or positive crossing state during observation. The cutoff is independent of the future crossing time. This yields 184 BEH training tracks, 28 validation tracks and 172 test tracks. [All counts by source](class-balance.md) include additional pedestrians without behavior annotations.

For BEH, follow the track from the next frame until first crossing, a gap, an unknown state, track end or 60 frames. A track that disappears while waiting supplies evidence through the last known frame. Later outcomes are **right-censored**. At 60 frames, 45 test pedestrians had crossed, 111 had known negative outcomes and 16 were censored. Shorter horizons have their own eligible sets. Frame rates can vary.

### What the annotation probes established

Before training the image model, regularized classifiers used human cues to estimate which information might help. Compare independent and intent-conditioned onset models. Select regularization by joint loss on five video-grouped folds of training plus validation. [Twenty probe results](results/annotation-probes.csv) include known-outcome scores and bounds on Brier loss for unknown outcomes.

| Conditional probe | Intent AUROC | 60-frame onset AUROC, known outcomes |
| --- | ---: | ---: |
| Motion | 0.624 | 0.598 |
| Vehicle context | 0.664 | 0.613 |
| Annotated pose and behavior | 0.759 | 0.756 |
| Combined | 0.752 | 0.726 |
| Combined without body direction | 0.666 | 0.699 |
| Combined without walking | 0.754 | 0.701 |

Removing body orientation hurt intent ranking more than removing walking. The comparison motivates separate cue and timing paths. It does not establish how accurately these cues can be estimated from pixels.

## Full model

```mermaid
flowchart TB
  A["16 observed frames and tracked boxes"] --> P["Four person observations"]
  A --> C["Scene grid, local crop, road, ego and traffic"]
  P --> V["Appearance and torso"]
  P --> K["Head, body and gait"]
  P --> S["Neighbor relations and motion"]
  V --> E["Person transformer encoder × 2"]
  K --> E
  S --> E
  E --> I["Summary token → intent score p"]
  E --> D["Timing transformer decoder × 2"]
  C --> D
  Q["Four learned horizon queries"] --> D
  D --> H["Four base hazard logits"]
  H --> F0["Onset curve for intent 0"]
  H --> G["Add learned logit shift"]
  G --> F1["Onset curve for intent 1"]
  I --> M["Weight the two curves by 1 − p and p"]
  F0 --> M
  F1 --> M
  M --> O["Crossing risk by frames 15, 30, 45 and 60"]
```

### Feature extraction

The fixed front end samples image offsets 0, 5, 10 and 15. It uses annotated tracks, frozen ResNet-50, RTMPose-S and a Cityscapes SegFormer-B0. Box motion uses the observed sequence. The model receives neither pedestrian identifiers nor future frames.

| Input | Construction | Limitation |
| --- | --- | --- |
| Appearance history | A 224 × 224 crop per sampled time. Average pooled ResNet features across three vertical regions and retain the middle region for the torso. | Small pedestrians still have limited native detail. |
| Head and body | Nose, eye and ear coordinates, asymmetry, shoulders, hips, lean and confidence. A learned head estimates front, back, left and right orientation. | Head asymmetry only approximates facing. It cannot resolve eye gaze. |
| Gait and posture | Hip, knee and ankle positions, leg separation, knee geometry and lean over time. | Occlusion and poor keypoints reduce coverage. |
| Social context | Up to four visible neighbors within three target heights. Encode relative location, motion, persistence, orientation distributions and mutual facing. Attention pools neighbor features. | Proximity does not identify conversation or group membership. |
| Movement | Normalized box position and changes, plus local background compensation and its reliability. | Camera rotation, parallax and box jitter remain. |
| Scene and local context | Final 640 × 360 frame pooled to 3 × 4 tokens with offsets from the target. A 384 × 384 local view spanning roughly 3.3 target heights gives 2 × 2 tokens. | Different targets may share nearly the same context. |
| Road, ego and traffic | Segmented road boundary and relative motion, five vehicle action categories and four sign/light features. | Road estimates can be missing. Vehicle action and traffic annotations are required inputs in this version. |

Each cue projects to 128 dimensions with modality and time embeddings. The full person encoder takes one summary token and six streams over four times. Missing evidence is masked. Each encoder and decoder has two layers, four heads, a 256-unit feed-forward block and dropout 0.1. The intent head reads the summary token. Four future queries attend to person memory and environment tokens in the decoder. The intent head has no direct scene-token input.

### Objective and inference

Let $p=\sigma(a)$ be the model's intent score. For intent $i\in\{0,1\}$ and 15-frame bin $k$, the per-frame hazard is the conditional chance of starting to cross given that crossing has not started yet.

$$
h_{ik}=\sigma(b_k+i\gamma),\qquad
F_i(15j)=1-\prod_{k=1}^{j}(1-h_{ik})^{15}.
$$

A single learned $\gamma$ shifts the log odds in every bin. The independent control fixes it to zero. At inference the model averages both possible intent states.

$$
P(T\leq 15j\mid x)=(1-p)F_0(15j)+pF_1(15j).
$$

For example, if $p=0.8$, $F_0(30)=0.05$ and $F_1(30)=0.30$, the predicted risk by frame 30 is 0.25. Each seed forms its own mixture before the ensemble averages the curves. Class weighting may distort calibration.

With observed intent $y$, let $r_k$ count observed at-risk frames in bin $k$ including the event frame, and let $d_k$ indicate an onset there. The default training objective is

$$
\mathcal{L}=\operatorname{BCE}(y,p)
-\sum_k\left[d_k\log h_{yk}+(r_k-d_k)\log(1-h_{yk})\right]
+0.1\,\mathcal{L}_{\mathrm{aux}}.
$$

Auxiliary orientation, walking and looking losses use available training labels with corresponding pose confidence above 0.25. At scoring time the observed label is used to evaluate joint likelihood. Forecasts use predicted intent. Censoring must be conditionally independent for a population interpretation of the likelihood. The [balance experiment](class-balance.md) changes the intent term and masks timing and auxiliary losses for unannotated tracks.

## Timing experiment v2

Train six variants at seeds 17, 42 and 97 for 20 epochs each, with shuffled BEH batches of up to 32. AdamW uses learning rate 0.0002 and weight decay 0.02. The scalar shift uses 0.02 without weight decay. Clip gradient norm to 1. Select each seed's minimum BEH validation joint negative log likelihood (NLL). Lower NLL is better. Average seed probabilities, using 0.5 for binary decisions.

| Variant | BEH intent AUROC | Onset AUROC at 15 frames | At 60 frames | Joint NLL |
| --- | ---: | ---: | ---: | ---: |
| Full, primary | 0.611 | 0.758 | 0.567 | 2.363 |
| Independent | 0.612 | 0.753 | 0.570 | 2.391 |
| Remove explicit social stream | 0.647 | 0.742 | 0.555 | 2.296 |
| Remove stabilized and road-relative motion | 0.609 | 0.785 | 0.566 | 2.360 |
| Mask pose streams and auxiliary losses | 0.602 | 0.735 | 0.581 | 2.442 |
| Mask environment tokens | 0.601 | 0.749 | 0.578 | 2.323 |

The full model labeled 167/172 people intent-positive, correctly rejecting 3/49 negatives. At 60 frames it detected 7/45 known events. The social ablation lowered test NLL by 0.068 (paired video interval 0.017–0.122) while validation favored the full model. Indirect social evidence remains in image crops. These repeated comparisons warrant independent replication.

## Residual connections and PIE transfer

**Residual design.** Retain appearance and raw motion as direct paths. Add optional corrections for head, body, gait, social context and stabilized movement. Each correction has an independent sigmoid gate conditioned on the base state and that cue. Missing cues contribute zero. The decoder first attends to person memory and then applies separate gated corrections for scene, local view, road, ego and traffic per horizon. These gates can suppress influence, but feature extraction still runs.

The fixed control uses identical routing and freezes all gates at $\sigma(-2)\approx0.119$. The learned version starts with bias −2 and small random weights. Comparing these two isolates learning the gates more closely than comparing either with the full model.

**Motion-only pilot.** On five video-disjoint JAAD training folds, an MLP over box histories scored 0.583 AUROC from scratch, 0.656 weighted, 0.632 after PIE initialization and 0.622 with both. Paired intervals for the effect of pretraining included zero.

**Visual transfer procedure.**

1. From [PIE training sets 01, 02 and 04](https://github.com/aras62/PIE/tree/7ffa27bcc9743ae242429bc37bdd886fcdf4ee45/annotations), retain 782 people in 23 clips. Use the first 16 eligible frames of curated rating segments. Of these, 229 have a human rating at or below 0.5. Fit continuous ratings and a single onset curve, with walking and looking supervision. Mask unavailable JAAD metadata.
2. Pretrain each architecture and seed for 20 epochs. Reuse its final state for both transfer conditions. Reset intent, hazard, walking, looking, the conditional shift and ego/traffic projections. Train all JAAD conditions for 20 epochs. Three architectures × four conditions × three seeds gives 36 target fits.
3. Shuffle the two strata separately and distribute them across batches without replacement. Threshold PIE ratings only for sampling. Six JAAD batches contain 30 or 31 people and four or five negatives each. Weighted runs scale intent loss by $184/(2n_y)$ for class count $n_y$.
4. Add $\log(158/26)$ to weighted logits before likelihood evaluation and probability mixing. Select by minimum unweighted BEH validation joint NLL. This prior adjustment strongly affected decisions and was omitted in the subsequent balance study.

| BEH intent AUROC | Scratch | Scratch weighted | PIE | PIE weighted |
| --- | ---: | ---: | ---: | ---: |
| Full | 0.619 | 0.640 | 0.634 | 0.602 |
| Fixed residual | 0.615 | 0.627 | 0.624 | 0.592 |
| Learned residual | 0.611 | 0.627 | 0.623 | 0.614 |

The prespecified learned residual + PIE + weighting model scored 0.451 for onset at 60 frames versus 0.587 for full scratch. No consistent gain emerged. In the weighted full model, prior adjustment changed the count of correctly rejected negatives at 0.5 from 17 to zero. Soft PIE judgments, JAAD track codes and observation anchors differ across datasets.

[All forecast metrics](results/forecasting.csv) record validation and test ensembles, selected epochs, average precision, horizon-specific denominators and joint NLL. The run IDs `timing-v2`, `transfer-v1` and `balance-v1` identify different optimization and checkpoint rules. Even identically named architectures can produce different scores across those runs.
