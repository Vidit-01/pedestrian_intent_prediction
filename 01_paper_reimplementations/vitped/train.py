"""Train / evaluate one VIT-Ped model with the training recipes of the paper ("Training" section).

    python -m vitped.train --variant ours4 --samples data/samples_ctx/jaad_beh.pkl --pose_cache data/pose_beh --vis_cache data/vitped_beh \
                           --recipe small --seed 42 --out results/round2/vitped/beh_ours4_small_s42

Recipes (paper):
  small : "initial learning rate of 3e-4, a batch size of 32 using Adam optimizer for 100 epochs. With a patience of 5 epochs, the learning rate was reduced
          by a factor of 0.2 ... Also with a patience of 15 epochs, we used an early stopping callback ... class weights ... binary crossentropy".
  large : "initial learning rate of 5e-5, a batch size of 8 using Adam optimizer for 20 epochs ... class weights". With --finetune (the paper does it for the model
          trained on JAAD_beh): "fine-tuned ... for 20 more epochs, but with no class weights ... ReduceLROnPlateau ... patience of 5 epochs ... factor of 0.1
          if validation loss did not improve".
Saves model.pt (the evaluated, best-validation-loss weights) next to the metrics.
Not in the paper (assumptions): the monitored quantity is the validation BCE loss, the best-validation-loss weights are restored for testing
(the benchmark repo checkpoints on val_loss), threshold 0.5 for accuracy / F1 / precision / recall, fp16 autocast on GPU, the validation split is the official one.
Reported: accuracy, F1, precision, recall at 0.5 and two AUCs: `auc` (probabilities) and `bench_auc` (rounded predictions, the benchmark convention which the paper most
likely used for its AUC column).
"""
import argparse
import csv
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from routed_vit.metrics import compute_metrics

from .data import VitPedData, VitPedDataset
from .model import BLOCKS, VARIANTS, VITPed, count_params

RECIPES = {
    'small': dict(lr=3e-4, bs=32, epochs=100, plateau_patience=5, plateau_factor=0.2, early_stop=15),
    'large': dict(lr=5e-5, bs=8, epochs=20, plateau_patience=0, plateau_factor=0.0, early_stop=0),
}


def set_seed(s):
    random.seed(s), np.random.seed(s), torch.manual_seed(s), torch.cuda.manual_seed_all(s)


def to_device(b, dev):
    nv = b['nonvis'].to(dev, non_blocking=True)
    sur = b['surround'].to(dev, non_blocking=True).float() / 255.0 if 'surround' in b else None
    glo = b['global'].to(dev, non_blocking=True).float() / 255.0 if 'global' in b else None
    return nv, sur, glo


@torch.no_grad()
def predict(model, loader, dev, amp):
    model.eval()
    lo, ys, ix = [], [], []
    for b in loader:
        nv, sur, glo = to_device(b, dev)
        with torch.autocast('cuda', dtype=torch.float16, enabled=amp):
            lo.append(model(nv, sur, glo).float().cpu())
        ys.append(b['y']), ix.append(b['idx'])
    lo = torch.cat(lo)
    y = torch.cat(ys)
    return {'logit': lo.numpy(), 'p': torch.sigmoid(lo).numpy(), 'y': y.numpy(), 'idx': torch.cat(ix).numpy(),
            'loss': float(F.binary_cross_entropy_with_logits(lo, y))}


def fit_stage(model, loaders, dev, amp, lr, epochs, cw, plateau, early_stop, tag, log):
    """One training stage; returns the history. Restores the best-validation-loss weights at the end."""
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode='min', factor=plateau[1], patience=plateau[0]) if plateau[0] else None
    scaler = torch.amp.GradScaler('cuda', enabled=amp)
    best, best_sd, bad, hist = float('inf'), None, 0, []
    for ep in range(epochs):
        model.train()
        t0, tot, n = time.time(), 0.0, 0
        for b in loaders['train']:
            nv, sur, glo = to_device(b, dev)
            y = b['y'].to(dev)
            with torch.autocast('cuda', dtype=torch.float16, enabled=amp):
                lo = model(nv, sur, glo)
            w = torch.where(y > 0.5, cw[1], cw[0]) if cw else None
            loss = F.binary_cross_entropy_with_logits(lo.float(), y, weight=w)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tot += float(loss.detach()) * len(y)
            n += len(y)
        vo = predict(model, loaders['val'], dev, amp)
        if sched:
            sched.step(vo['loss'])
        row = {'stage': tag, 'epoch': ep + 1, 'train_loss': tot / n, 'val_loss': vo['loss'],
               'val_auc': compute_metrics(vo['y'], vo['p'])['auc'], 'lr': opt.param_groups[0]['lr'], 'min': (time.time() - t0) / 60}
        hist.append(row)
        log(' '.join(f'{k}={v:.4f}' if isinstance(v, float) else f'{k}={v}' for k, v in row.items()))
        if vo['loss'] < best:
            best, bad = vo['loss'], 0
            best_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if early_stop and bad >= early_stop:
                log('early stop')
                break
    model.load_state_dict(best_sd)
    return hist


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--variant', required=True, choices=list(VARIANTS))
    ap.add_argument('--samples', required=True)
    ap.add_argument('--pose_cache', required=True)
    ap.add_argument('--vis_cache', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--recipe', default='small', choices=list(RECIPES))
    ap.add_argument('--finetune', action='store_true', help='large recipe: 20 more epochs without class weights (the paper does this for JAAD_beh)')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--max_epochs', type=int, default=0, help='debug only')
    ap.add_argument('--max_train', type=int, default=0, help='debug only')
    ap.add_argument('--no_amp', action='store_true')
    ap.add_argument('--preload', action='store_true', help='load the image caches into RAM before training (Linux/Kaggle: workers fork and share it)')
    a = ap.parse_args(argv)
    if os.path.exists(os.path.join(a.out, 'metrics.json')):
        print('[skip] finished:', a.out)
        return
    os.makedirs(a.out, exist_ok=True)
    set_seed(a.seed)
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    amp = dev.type == 'cuda' and not a.no_amp
    logf = open(os.path.join(a.out, 'train.log'), 'w')

    def log(s):
        print(s, flush=True)
        logf.write(s + '\n'), logf.flush()

    data = VitPedData(a.samples, a.pose_cache, a.vis_cache)
    spec = VARIANTS[a.variant]
    if a.preload and spec['visual']:
        t_pre = time.time()
        data.preload(spec['visual'])
        log(f'image caches preloaded into RAM in {time.time() - t_pre:.0f} s')
    rec = RECIPES[a.recipe]
    rows = {k: (v[:a.max_train] if (a.max_train and k == 'train') else v) for k, v in data.rows.items()}
    sets = {k: VitPedDataset(data, rows[k], spec['nonvis'], spec['visual']) for k in rows}

    def loaders(bs):
        return {'train': DataLoader(sets['train'], bs, shuffle=True, drop_last=True, num_workers=a.workers, pin_memory=True,
                                    persistent_workers=a.workers > 0),
                **{k: DataLoader(sets[k], 64, shuffle=False, num_workers=a.workers, pin_memory=True) for k in ('val', 'test')}}

    model = VITPed(a.variant).to(dev)
    cw = {k: torch.tensor(v, device=dev, dtype=torch.float32) for k, v in data.class_weights(rows['train']).items()}
    log(f'{a.variant} recipe={a.recipe} seed={a.seed} params={count_params(model):,} train={len(sets["train"])} val={len(sets["val"])} '
        f'test={len(sets["test"])} class weights {{0: {float(cw[0]):.3f}, 1: {float(cw[1]):.3f}}}')
    t0 = time.time()
    epochs = min(rec['epochs'], a.max_epochs) if a.max_epochs else rec['epochs']
    hist = fit_stage(model, loaders(rec['bs']), dev, amp, rec['lr'], epochs, cw, (rec['plateau_patience'], rec['plateau_factor']),
                     rec['early_stop'], 'train', log)
    if a.finetune:
        ft_epochs = min(20, a.max_epochs) if a.max_epochs else 20
        hist += fit_stage(model, loaders(rec['bs']), dev, amp, rec['lr'], ft_epochs, None, (5, 0.1), 0, 'finetune', log)
    ld = loaders(rec['bs'])
    vo, to = predict(model, ld['val'], dev, amp), predict(model, ld['test'], dev, amp)
    metrics = {'val': compute_metrics(vo['y'], vo['p']), 'test': compute_metrics(to['y'], to['p']), 'n_params': count_params(model),
               'epochs_run': len(hist), 'minutes': (time.time() - t0) / 60, 'variant': a.variant, 'recipe': a.recipe, 'seed': a.seed,
               'finetune': a.finetune}
    torch.save({'model': model.state_dict(), 'variant': a.variant, 'recipe': a.recipe, 'seed': a.seed, 'finetune': a.finetune,
                'n_params': count_params(model), 'test': metrics['test']}, os.path.join(a.out, 'model.pt'))   # best-validation-loss weights (the evaluated model)
    np.savez_compressed(os.path.join(a.out, 'test_outputs.npz'), **{k: v for k, v in to.items() if k != 'loss'})
    with open(os.path.join(a.out, 'history.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(hist[0]))
        w.writeheader(), w.writerows(hist)
    json.dump(vars(a), open(os.path.join(a.out, 'config.json'), 'w'), indent=1)
    json.dump(metrics, open(os.path.join(a.out, 'metrics.json'), 'w'), indent=1)       # written last: marks the run as finished
    m = metrics['test']
    log(f"TEST auc={m['auc']:.4f} bench_auc={m['bench_auc']:.4f} acc={m['bench_acc']:.4f} f1={m['bench_f1']:.4f} "
        f"precision={m['bench_precision']:.4f} recall={m['bench_recall']:.4f}")


if __name__ == '__main__':
    main()
