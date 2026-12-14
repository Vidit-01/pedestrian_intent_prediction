"""Shared temporal head (CueGraph transformer) and training. Input [B,8,6+128]; box-only = visual slots zeroed."""
import copy
import numpy as np, torch, torch.nn as nn
from sklearn.metrics import roc_auc_score
torch.set_num_threads(1)
GRID = [dict(wd=w, p=p) for w in (1e-3, 1e-2, 1e-1) for p in (0.1, 0.3)]
LR, BATCH, MAX_EP, PATIENCE = 1e-3, 64, 100, 15


class TF(nn.Module):
    def __init__(self, din=134, d=128, ff=256, p=0.2):
        super().__init__()
        self.inp = nn.Linear(din, d); self.pos = nn.Parameter(torch.zeros(1, 8, d))
        self.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 4, ff, p, batch_first=True), 2); self.out = nn.Linear(d, 1)
    def forward(self, x): return self.out(self.enc(self.inp(x) + self.pos).mean(1)).squeeze(-1)


def n_params(): return sum(p.numel() for p in TF().parameters())


def make_input(seq, mu, sd, Zp=None, Zs=None):
    """seq [N,16,6] raw -> standardised with TRAIN frame stats, mean over frame pairs -> [N,8,6]; visual slots zeros if Zp is None."""
    b = ((seq - mu) / sd).reshape(len(seq), 8, 2, 6).mean(2)
    v = np.zeros((len(seq), 8, 128), np.float32) if Zp is None else np.concatenate([Zp, Zs], 2)
    return torch.as_tensor(np.concatenate([b, v], 2).astype(np.float32))


@torch.no_grad()
def predict(m, X): m.eval(); return torch.sigmoid(m(X)).numpy()


def train(Xtr, ytr, Xva, yva, cfg, seed):
    g = torch.Generator().manual_seed(seed); torch.manual_seed(seed)
    m = TF(p=cfg["p"]); opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=cfg["wd"]); lf = nn.BCEWithLogitsLoss()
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
