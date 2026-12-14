"""The three readouts (pooled / ordered / shuffled) with one head, one loss, one optimiser, one stopping rule
(prereg_temporal_order.md section 4). CPU, float32."""
import copy
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

torch.set_num_threads(1)
GRID = [dict(wd=wd, p=p) for wd in (1e-3, 1e-2, 1e-1) for p in (0.2, 0.5)]
LR, BATCH, MAX_EP, PATIENCE, HID = 1e-3, 64, 100, 15, 64
ARMS = ("pooled", "ordered", "shuffled")


class Head(nn.Module):
    def __init__(self, d_in, p):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, HID), nn.ReLU(), nn.Dropout(p), nn.Linear(HID, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


def n_params(d_in):
    return d_in * HID + HID + HID + 1


def build_input(Z, arm, box=None):
    """Z [N,8,64] group vectors in chronological order (or any order already applied). -> [N, 512 (+96)]"""
    if arm == "pooled":
        X = Z.mean(1, keepdim=True).expand(-1, Z.shape[1], -1)
    else:
        X = Z
    X = X.reshape(len(Z), -1)
    return X if box is None else torch.cat([X, box], 1)


@torch.no_grad()
def predict(model, Z, arm, perms=None, box=None):
    """Probability of crossing. perms: [K,8] permutations of the group axis (shuffled arm: the 32 fixed ones; averaged)."""
    model.eval()
    if perms is None:
        return torch.sigmoid(model(build_input(Z, arm, box))).numpy()
    ps = [torch.sigmoid(model(build_input(Z[:, torch.as_tensor(pm)], arm, box))).numpy() for pm in perms]
    return np.mean(ps, 0)


def train(arm, Ztr, ytr, Zva, yva, cfg, seed, perms, boxtr=None, boxva=None):
    """Returns (model at the best val-AUC epoch, best val AUC, epoch). Same code path for every arm."""
    g = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    d_in = Ztr.shape[1] * Ztr.shape[2] + (0 if boxtr is None else boxtr.shape[1])
    model = Head(d_in, cfg["p"])
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=cfg["wd"])
    lossf = nn.BCEWithLogitsLoss()
    ytr_t = torch.as_tensor(ytr, dtype=torch.float32)
    best, best_ep, best_state, bad = -1.0, -1, None, 0
    N = len(Ztr)
    for ep in range(MAX_EP):
        model.train()
        order = torch.randperm(N, generator=g)
        for i in range(0, N, BATCH):
            b = order[i:i + BATCH]
            Zb = Ztr[b]
            if arm == "shuffled":      # fresh permutation per example on every presentation
                pi = torch.argsort(torch.rand(len(b), Zb.shape[1], generator=g), dim=1)
                Zb = torch.gather(Zb, 1, pi.unsqueeze(-1).expand(-1, -1, Zb.shape[2]))
            opt.zero_grad()
            loss = lossf(model(build_input(Zb, arm, None if boxtr is None else boxtr[b])), ytr_t[b])
            loss.backward(); opt.step()
        pv = predict(model, Zva, arm, perms if arm == "shuffled" else None, boxva)
        a = roc_auc_score(yva, pv)
        if a > best:
            best, best_ep, best_state, bad = a, ep, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    model.load_state_dict(best_state)
    return model, float(best), best_ep
