"""Reload a saved VIT-Ped run (model.pt written by vitped.train) and re-evaluate it on the test split.

    from vitped.load import load_run, evaluate_run
    model, ck = load_run('results/round2/vitped/weights/beh_ours4_small_s42')
"""
import json
import os

import numpy as np
import torch
from torch.utils.data import DataLoader

from routed_vit.metrics import compute_metrics

from .data import VitPedData, VitPedDataset
from .model import VARIANTS, VITPed
from .train import predict


def load_run(run_dir, device='cpu'):
    ck = torch.load(os.path.join(run_dir, 'model.pt'), map_location=device)
    model = VITPed(ck['variant'])
    model.load_state_dict(ck['model'])
    return model.to(device).eval(), ck


def evaluate_run(run_dir, data, device='cuda', workers=0):
    """Test metrics (threshold 0.5) of a saved run on a prepared VitPedData; should equal the metrics.json written at training time."""
    model, ck = load_run(run_dir, device)
    spec = VARIANTS[ck['variant']]
    ds = VitPedDataset(data, data.rows['test'], spec['nonvis'], spec['visual'])
    out = predict(model, DataLoader(ds, 64, shuffle=False, num_workers=workers), torch.device(device), device == 'cuda')
    return compute_metrics(out['y'], out['p']), ck
