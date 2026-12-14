#!/bin/bash
# GTransPDM sensitivity to the choices the paper leaves open: JAAD_beh then JAAD_all, paper protocol, 3 seeds (see pedgraph/gtrans_ablation.py).
cd "$(dirname "$0")/.."
mkdir -p logs results/round2/gtranspdm
python -m pedgraph.gtrans_ablation --samples data/samples_ctx/jaad_beh.pkl --cache data/pose_beh --out results/round2/gtranspdm/ablation_beh.csv > logs/gtrans_abl_beh.log 2>&1
python -m pedgraph.gtrans_ablation --samples data/samples_ctx/jaad_all.pkl --cache data/pose_all --out results/round2/gtranspdm/ablation_all.csv > logs/gtrans_abl_all.log 2>&1
echo finished > logs/gtrans_abl.done
