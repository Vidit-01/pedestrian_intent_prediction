"""Sensitivity of the GTransPDM reimplementation to the choices the paper leaves open (paper protocol: official split, 32 epochs, last epoch).

    python -m pedgraph.gtrans_ablation --samples data/samples_ctx/jaad_all.pkl --cache data/pose_all --out results/round2/gtranspdm/ablation_all.csv

Each row changes ONE thing relative to `corrected default` (the paper's stated values: feed-forward width 64, 2-class softmax head without extra dropout):
  ff=256 (earlier guess), perpendicular reference point, no BatchNorm on the position/ego inputs, one-hot ego state, learned positional encoding,
  head dropout 0.1.  Paper reference (JAAD_all, Table I): Acc 0.8743, AUC 0.7816, F1 0.6400, P 0.6411, R 0.6389; 0.23 M parameters.
Reports test accuracy / F1 / precision / recall at 0.5, `auc` (probabilities) and `bench_auc` (rounded predictions), mean +- std over seeds.
"""
import argparse
import os

import numpy as np
import pandas as pd
import torch

from routed_vit.metrics import compute_metrics

from . import cvfit
from .cvfit import GTRANS_CFG, run_cv
from .fastdata import PoseData
from .net import build_model

VARIANTS = {
    'corrected default (ff=64, 2-class head)': {},
    'ff=256 (earlier guess)': dict(g_ff=256),
    'reference point: perpendicular foot': dict(ref_mode='perp'),
    'no BatchNorm on position/ego inputs': dict(g_bn_side=False),
    'ego state one-hot (5)': dict(ego_onehot=True),
    'learned positional encoding': dict(g_pe='learned'),
    'head dropout 0.1': dict(g_head_dropout=0.1),
}
PAPER = {'all': dict(acc=0.8743, auc=0.7816, f1=0.6400, precision=0.6411, recall=0.6389),
         'beh': None}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--samples', required=True)
    ap.add_argument('--cache', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--seeds', type=int, default=3)
    ap.add_argument('--only', default='', help='comma-separated variant indices to run (to split the work over GPUs); default = all')
    ap.add_argument('--max_epochs', type=int, default=0, help='debug only')
    a = ap.parse_args(argv)
    cvfit.MAX_EPOCHS = a.max_epochs or None
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    D = PoseData(a.samples, a.cache, dev, with_images=False)
    official = [(np.arange(D.n_train), np.arange(D.n_train, D.n_pool))]
    y_te = D.y_np[D.test_rows]
    seeds = [5000 + i for i in range(a.seeds)]
    rows = []
    keep = {int(i) for i in a.only.split(',') if i.strip() != ''} if a.only else None
    for vi, (name, over) in enumerate(VARIANTS.items()):
        if keep is not None and vi not in keep:
            continue
        cfg = dict(GTRANS_CFG, **over)
        n_par = sum(p.numel() for p in build_model(cfg, 3, 13 if cfg.get('ego_onehot') else 9).parameters())
        res = run_cv(cfg, D, official, seeds)
        ms = [compute_metrics(y_te, res['test'][i], 0.5) for i in range(len(seeds))]
        row = {'variant': name, 'params': n_par}
        for k, src in [('acc', 'bench_acc'), ('f1', 'bench_f1'), ('precision', 'bench_precision'), ('recall', 'bench_recall'), ('auc', 'auc'),
                       ('bench_auc', 'bench_auc')]:
            v = np.array([m[src] for m in ms])
            row[k], row[k + '_std'] = v.mean(), v.std()
        rows.append(row)
        print(f"{name:42s} params={n_par:,}  acc={row['acc']:.4f} f1={row['f1']:.4f} P={row['precision']:.4f} R={row['recall']:.4f} "
              f"auc={row['auc']:.4f} bench_auc={row['bench_auc']:.4f}  ({res['minutes']:.1f} min)", flush=True)
        os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
        pd.DataFrame(rows).to_csv(a.out, index=False)
    print('paper reference:', PAPER.get('all') if 'all' in a.samples else 'JAAD_beh not reported by the paper')


if __name__ == '__main__':
    main()
