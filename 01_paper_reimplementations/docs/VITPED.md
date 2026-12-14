# VIT-Ped reimplementation (`vitped/`)

Paper: **VIT-Ped: Visionary Intention Transformer for Pedestrian Behavior Analysis**, Aly R. Elkammar, Karim M. Gamaleldin, Catherine M. Elias (German University in Cairo), arXiv 2601.01989, 5 Jan 2026. https://arxiv.org/abs/2601.01989
The full text (8 pages, Figure 1, Tables 1-2) was read from the arXiv PDF. **No code is released** and the paper gives no layer widths, depths or tubelet size except where noted, so every such choice below is a guess and is marked as one.

The earlier "Model A" (`routed_vit/`, dense variant) is **not** this model: it was a PedViViT-*style* network (per-frame ImageNet-pretrained ViT-S/16 on a local-context crop + a box-only transformer). It is kept because the routed-ViT study (Model B) is built on it.

## What the paper specifies, and where it is in the code

| Paper | Implementation |
|---|---|
| Task: predict crossing C in {0,1} from the last n frames, 1-2 s before the event; JAAD_all and JAAD_beh; PCPA benchmark repository (train/val/test, 16 frames, TTE 30-60) | `samples_ctx/jaad_{all,beh}.pkl` from `build_jaad_samples.py` (same protocol) |
| Features: bounding box, centre, 18 pose keypoints (36-D), ego speed (5 JAAD categories), local context, global context, local surround | `vitped/data.py`, `vitped/cache.py` |
| Bbox and centre **delta encoded**: first frame subtracted from the last n-1 frames, first frame removed | `build_features` (15 frames from 16) |
| Local surround: crop around the pedestrian with enlargement ratio > 1 and **the pedestrian's bounding box greyed out**; /255 | `cache.surround_crop` |
| Global context: the **entire frame resized** (112 or 224), /255 | `cache.py` (112) |
| Non-visual data: concatenate along the last dimension, **sinusoidal positional encoding (Vaswani)**, **vanilla transformer encoder with N layers**; Figure 1: MH Attention -> Add & Norm -> FNN -> Add & Norm | `NonVisualTransformer`, `PostLNEncoderLayer` (post-norm) |
| Visual data: **tubelet embedding**, positional encoding, **a separate ViViT per visual input type**; Figure 1: Layer Norm -> MH Attention -> add -> Layer Norm -> FNN -> add | `ViViT`, `PreLNBlock` (pre-norm) |
| Fusion: concatenate the branch outputs, FNN (or GAP / transformer / LSTM were tried), **sigmoid** | `VITPed.head` (concat -> FNN -> logit; sigmoid inside the BCE-with-logits loss) |
| **Ours 6**: vanilla transformer encoder, **2 layers, 4 heads**, bounding boxes only | `variant='ours6'` (the only fully specified model) |
| **Ours 4**: **Factorised Encoder** ViViT for local surround and global context + vanilla transformer for (bbox, pose, centre), fused with **Global Average Pooling** | `variant='ours4'` |
| **Ours 2 (non-visual)**: bbox, pose, centre, speed through the transformer | `variant='ours2'` |
| Loss: binary cross-entropy with class weights (eq. 3) | `train.py` (inverse-frequency weights) |
| Small model: Adam, lr 3e-4, batch 32, 100 epochs, ReduceLROnPlateau patience 5 factor 0.2, early stopping patience 15 | `RECIPES['small']` |
| Large model ("Ours 3"): Adam, lr 5e-5, batch 8, 20 epochs, class weights; JAAD_beh model fine-tuned 20 more epochs **without** class weights, ReduceLROnPlateau patience 5 factor 0.1 | `RECIPES['large']` + `--finetune` |
| Metrics: accuracy, AUC, F1, precision, recall | `train.py` (threshold 0.5; `auc` and `bench_auc`) |

## Not specified in the paper (our guesses)

* **Non-visual transformer:** the paper applies positional encoding to the concatenated raw features and feeds them straight to the encoder, so the model dimension is the feature count (4 / 42 / 43). Heads 4 (from Ours 6), per-head size `key_dim` 32 (Keras-style attention, because 43 is not divisible by 4), FNN width 128, dropout 0.1, N = 2 layers for every variant. If the real model used a larger key size it is much bigger than ours (ours: Ours 6 = 7.6 k, Ours 2 = 70 k parameters).
* **ViViT:** tubelet (2, 16, 16) on 112x112 frames (16 frames -> 8 time slices x 49 patches), width 128, 4 heads, 4 spatial + 2 temporal layers, FFN 4x, learned positional embeddings, class tokens, GAP over the temporal tokens. The paper says only "of different sizes" and that the small model is 6x smaller than PCPA; our Ours 4 has 2.87 M parameters.
* **Image details:** crop ratio 1.5 x max(w, h), grey value 128, image size 112 for both streams (the smaller of the paper's sizes).
* **Coordinates:** divided by the image size before delta encoding; pose is x/W, y/H and is **not** delta encoded (the paper delta-encodes bbox and centre only), first frame dropped to align lengths. The 18 keypoints are the 17 COCO ViTPose joints + neck (same joints as OpenPose-18) from our ViTPose cache, not the benchmark repository's OpenPose files.
* **Selection:** the monitored quantity is the validation BCE loss; the best-validation-loss weights are restored for testing (the benchmark repository checkpoints on `val_loss`). Threshold 0.5. fp16 autocast. Validation = the official validation split.
* **"Ours 1" and "Ours 3"** are not described (only that Ours 3 is the larger model with the large recipe, trained on both datasets); **Ours 3 is approximated by Ours 4 with the large recipe**. Ours 5 (pretraining on the entire dataset, up to 500 frames ahead), 7-12 (ensembles, FT-Transformer tokenizer, attention masking, balanced resampling) are not reproduced.
* **AUC convention:** the paper says it compares with the benchmark repository; that repository computes AUC on **rounded** predictions. We therefore report both `auc` (probabilities) and `bench_auc` (rounded) and compare the paper's AUC column with `bench_auc` (inference, not stated in the paper).

## The paper's results (for comparison; test split)

| Model | JAAD_all Acc / AUC / F1 / Prec / Rec | JAAD_beh Acc / AUC / F1 / Prec / Rec |
|---|---|---|
| Ours 1 | .81 / .74 / .51 / .47 / .55 | .62 / .61 / .77 / .63 / .99 |
| Ours 2 (non-visual) | .84 / .81 / .51 / .52 / .50 | .64 / .58 / .77 / .65 / .93 |
| Ours 3 | .86 / .77 / .61 / .58 / .64 | .62 / .55 / .73 / .66 / .83 |
| Ours 4 (factorised encoder) | .82 / .79 / .59 / .49 / .75 | .60 / .53 / .71 / .64 / .81 |
| Ours 6 (bboxes only) | .78 / .73 / .51 / .42 / .65 | .63 / .56 / .74 / .66 / .83 |

JAAD_beh AUCs of 0.53-0.64 and accuracies near the 0.63 majority rate show that this benchmark is close to chance for every model, including the paper's.

## Run

```bash
# image caches (masked local surround + global frames, 112x112, all 16 frames of each window)
python -m vitped.cache --samples data/samples_ctx/jaad_beh.pkl --clips data/JAAD/JAAD_clips --out data/vitped_beh
python -m vitped.cache --samples data/samples_ctx/jaad_all.pkl --clips data/JAAD/JAAD_clips --out data/vitped_all
# one model
python -m vitped.train --variant ours4 --recipe small --samples data/samples_ctx/jaad_beh.pkl --pose_cache data/pose_beh --vis_cache data/vitped_beh --out results/round2/vitped/beh_ours4_small_s42
```
Kaggle (2 x T4): `kaggle/D/jaad_vitped_D.ipynb` (dataset with samples, pose caches and image caches; see `kaggle_commands.md`).
