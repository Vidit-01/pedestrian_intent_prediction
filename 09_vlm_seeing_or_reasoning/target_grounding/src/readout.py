"""Crossing head, baseline vs walking-augmented (prereg section 4). Same code path for every arm."""
import copy
import numpy as np, torch, torch.nn as nn
from sklearn.metrics import roc_auc_score
torch.set_num_threads(1)
GRID = [dict(wd=w, p=p) for w in (1e-3, 1e-2, 1e-1) for p in (0.2, 0.5)]
LR, BATCH, MAX_EP, PATIENCE, HID = 1e-3, 64, 100, 15, 64


class Head(nn.Module):
    def __init__(self, d, p):
        super().__init__(); self.net = nn.Sequential(nn.Linear(d, HID), nn.ReLU(), nn.Dropout(p), nn.Linear(HID, 1))
    def forward(self, x): return self.net(x).squeeze(-1)


def n_params(d): return d * HID + HID + HID + 1


@torch.no_grad()
def predict(m, X):
    m.eval(); return torch.sigmoid(m(X)).numpy()


def train(Xtr, ytr, Xva, yva, cfg, seed):
    g = torch.Generator().manual_seed(seed); torch.manual_seed(seed)
    m = Head(Xtr.shape[1], cfg["p"]); opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=cfg["wd"]); lf = nn.BCEWithLogitsLoss()
    yt = torch.as_tensor(ytr, dtype=torch.float32); best, bep, bst, bad = -1.0, -1, None, 0
    for ep in range(MAX_EP):
        m.train(); order = torch.randperm(len(Xtr), generator=g)
        for i in range(0, len(Xtr), BATCH):
            b = order[i:i + BATCH]; opt.zero_grad(); lf(m(Xtr[b]), yt[b]).backward(); opt.step()
        a = roc_auc_score(yva, predict(m, Xva))
        if a > best: best, bep, bst, bad = a, ep, copy.deepcopy(m.state_dict()), 0
        else:
            bad += 1
            if bad >= PATIENCE: break
    m.load_state_dict(bst); return m, float(best), bep
