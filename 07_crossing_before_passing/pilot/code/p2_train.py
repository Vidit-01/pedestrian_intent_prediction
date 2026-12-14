"""P2: train B-std, B-lm, B-lm-2s, S-cens, CR (PIE) and CR, Naive-cens, B-lm (JAAD) with E-LR / E-GRU on the local GPU."""
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as Fn, os, time, sys, json
from sklearn.metrics import roc_auc_score
from common import *

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
PRED = os.path.join(WORK, "preds"); os.makedirs(PRED, exist_ok=True)
FSETS = {"F0": [7, 8, 3, 6], "F1": [0, 1, 2, 3, 4, 5, 6], "F2": [0, 1, 2, 3, 4, 5, 6, 7, 8]}
SEEDS = [0, 1, 2]
LOG = open(os.path.join(WORK, "p2_log.txt"), "a")


def log(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.write(s + "\n"); LOG.flush()


class Net(nn.Module):
    def __init__(self, enc, d, out):
        super().__init__(); self.enc = enc
        if enc == "LR":
            self.head = nn.Linear(OBS * d, out)
        else:
            self.gru = nn.GRU(d, 128, batch_first=True); self.head = nn.Linear(128, out)

    def forward(self, x):
        if self.enc == "LR":
            return self.head(x.flatten(1))
        _, h = self.gru(x); return self.head(h[-1])


def targets(m, head):
    """returns dict of tensors for hazard losses from a landmark meta frame."""
    T = m["T"].values; delta = m.delta.values.copy(); nobs = m.nobs.values.copy()
    if head == "naive":   # censored-by-track-end relabelled as pass in the next bin
        sel = (delta == 0) & (nobs < H)
        delta[sel] = 2; T = np.where(sel, nobs + 1, T)
    N = len(m); none = np.zeros((N, H), np.float32); ev = np.zeros((N, H, 2), np.float32)
    ar = np.arange(1, H + 1)[None]
    none[:] = (ar <= nobs[:, None])
    for k in (1, 2):
        i = np.where(delta == k)[0]; ev[i, T[i] - 1, k - 1] = 1
        none[i] = (ar <= (T[i] - 1)[:, None])
    return torch.tensor(none), torch.tensor(ev)


def loss_fn(head, out, none, ev):
    if head in ("cr", "naive"):
        lp = Fn.log_softmax(out.view(-1, H, 3), -1)
        return -((none * lp[..., 2]).sum(1) + (ev[..., 0] * lp[..., 0]).sum(1) + (ev[..., 1] * lp[..., 1]).sum(1)).mean()
    if head == "scens":   # single-risk hazard for crossing; pass is censoring
        ls, l1 = Fn.logsigmoid(out), Fn.logsigmoid(-out)
        return -((none * l1).sum(1) + (ev[..., 0] * ls).sum(1)).mean()


def cif(head, out):
    if head in ("cr", "naive"):
        p = Fn.softmax(out.view(-1, H, 3), -1); l1, l2 = p[..., 0], p[..., 1]
        S = torch.cumprod(1 - l1 - l2, 1); Sprev = torch.cat([torch.ones_like(S[:, :1]), S[:, :-1]], 1)
        return torch.cumsum(Sprev * l1, 1), torch.cumsum(Sprev * l2, 1)
    if head == "scens":
        l1 = torch.sigmoid(out); S = torch.cumprod(1 - l1, 1); Sprev = torch.cat([torch.ones_like(S[:, :1]), S[:, :-1]], 1)
        return torch.cumsum(Sprev * l1, 1), torch.zeros_like(l1)


def standardize(Xtr, others, idx):
    mu = Xtr[..., idx].reshape(-1, len(idx)).mean(0); sd = Xtr[..., idx].reshape(-1, len(idx)).std(0) + 1e-6
    f = lambda X: torch.tensor((X[..., idx] - mu) / sd, dtype=torch.float32)
    return f(Xtr), [f(o) for o in others]


def predict(net, X, bs=8192):
    net.eval(); o = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            o.append(net(X[i:i + bs].to(dev)))
    return torch.cat(o)


def fit(enc, head, d, Xtr, ytr, Xva, yva, seed, extra_tr=None, extra_va=None):
    torch.manual_seed(seed); np.random.seed(seed)
    out = 1 if head in ("bstd", "blm", "blm2") else (3 * H if head in ("cr", "naive") else H)
    net = Net(enc, d, out).to(dev); opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-3)
    Xtr_d = Xtr.to(dev); N = len(Xtr_d); best, best_state, bad = (-1e9), None, 0
    if head in ("bstd", "blm", "blm2"):
        ytr_d = torch.tensor(ytr, dtype=torch.float32, device=dev)
    else:
        none_d, ev_d = extra_tr[0].to(dev), extra_tr[1].to(dev)
    for ep in range(80):
        net.train(); perm = torch.randperm(N, device=dev)
        for i in range(0, N, 512):
            b = perm[i:i + 512]; o = net(Xtr_d[b])
            loss = Fn.binary_cross_entropy_with_logits(o[:, 0], ytr_d[b]) if head in ("bstd", "blm", "blm2") else loss_fn(head, o, none_d[b], ev_d[b])
            opt.zero_grad(); loss.backward(); opt.step()
        ov = predict(net, Xva)
        if head in ("bstd", "blm", "blm2"):
            score = roc_auc_score(yva, ov[:, 0].cpu().numpy())
        else:
            score = -loss_fn(head, ov, extra_va[0].to(dev), extra_va[1].to(dev)).item()
        if score > best + 1e-5:
            best, bad = score, 0; best_state = {k: v.clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= 8:
                break
    net.load_state_dict(best_state)
    return net, best, ep + 1


def save_pred(name, head, net, sets):
    d = {}
    for k, X in sets.items():
        o = predict(net, X)
        if head in ("bstd", "blm", "blm2"):
            d[k + "_p"] = torch.sigmoid(o[:, 0]).cpu().numpy()
        else:
            f1, f2 = cif(head, o); d[k + "_F1"] = f1.cpu().numpy().astype(np.float32); d[k + "_F2"] = f2.cpu().numpy().astype(np.float32)
    np.savez_compressed(os.path.join(PRED, name + ".npz"), **d)


def run_pie():
    X = np.load(os.path.join(WORK, "pp_pie_X.npy")); m = pd.read_parquet(os.path.join(ROOT, "pp_pie.parquet"))
    Xw = np.load(os.path.join(WORK, "win_pie_X.npy")); mw = pd.read_parquet(os.path.join(ROOT, "windows_pie.parquet"))
    tr, va, te = [(m.split == s).values for s in ("train", "val", "test")]
    wstd = mw.kind == "std"
    wtr = ((mw.split == "train") & wstd).values; wva = ((mw.split == "val") & wstd).values
    wte_std = ((mw.split == "test") & wstd).values; wte_pool = ((mw.split == "test") & (mw.kind == "pool")).values
    y_lm = (m.delta == 1).values.astype(np.float32); y_lm2 = ((m.delta == 1) & (m["T"] <= 10)).values.astype(np.float32)
    t0 = time.time()
    for fs, idx in FSETS.items():
        Xtr, (Xva, Xte) = standardize(X[tr], [X[va], X[te]], idx)
        mu_sd = (X[tr][..., idx].reshape(-1, len(idx)).mean(0), X[tr][..., idx].reshape(-1, len(idx)).std(0) + 1e-6)
        g = lambda A: torch.tensor((A[..., idx] - mu_sd[0]) / mu_sd[1], dtype=torch.float32)
        W_tr, W_va, W_te, W_pool = g(Xw[wtr]), g(Xw[wva]), g(Xw[wte_std]), g(Xw[wte_pool])
        sets = {"lm": Xte, "std": W_te, "pool": W_pool}
        tg = {h: (targets(m[tr], h), targets(m[va], h)) for h in ("cr", "naive")}
        for enc in ("LR", "GRU"):
            for seed in SEEDS:
                for head in ("bstd", "blm", "blm2", "scens", "cr"):
                    name = f"pie_{head}_{enc}_{fs}_s{seed}"
                    if os.path.exists(os.path.join(PRED, name + ".npz")):
                        continue
                    if head == "bstd":
                        net, best, ep = fit(enc, head, len(idx), W_tr, mw.y[wtr].values, W_va, mw.y[wva].values, seed)
                    elif head in ("blm", "blm2"):
                        yy = y_lm if head == "blm" else y_lm2
                        net, best, ep = fit(enc, head, len(idx), Xtr, yy[tr], Xva, yy[va], seed)
                    else:
                        h2 = "scens" if head == "scens" else "cr"
                        t_ = tg["cr"]
                        net, best, ep = fit(enc, h2, len(idx), Xtr, None, Xva, None, seed, t_[0], t_[1])
                    save_pred(name, "cr" if head == "cr" else head, net, sets)
                    log(f"{name} best={best:.4f} epochs={ep} elapsed={time.time()-t0:.0f}s")


def run_jaad():
    X = np.load(os.path.join(WORK, "pp_jaad_X.npy")); m = pd.read_parquet(os.path.join(ROOT, "pp_jaad.parquet"))
    tr, va, te = [(m.split == s).values for s in ("train", "val", "test")]
    idx = FSETS["F1"]; Xtr, (Xva, Xte) = standardize(X[tr], [X[va], X[te]], idx)
    y_lm = (m.delta == 1).values.astype(np.float32)
    t0 = time.time()
    tg = {h: (targets(m[tr], h), targets(m[va], h)) for h in ("cr", "naive")}
    for enc in ("LR", "GRU"):
        for seed in SEEDS:
            for head in ("cr", "naive", "blm"):
                name = f"jaad_{head}_{enc}_F1_s{seed}"
                if os.path.exists(os.path.join(PRED, name + ".npz")):
                    continue
                if head == "blm":
                    net, best, ep = fit(enc, head, len(idx), Xtr, y_lm[tr], Xva, y_lm[va], seed)
                else:
                    net, best, ep = fit(enc, head, len(idx), Xtr, None, Xva, None, seed, tg[head][0], tg[head][1])
                save_pred(name, "cr" if head != "blm" else "blm", net, {"lm": Xte})
                log(f"{name} best={best:.4f} epochs={ep} elapsed={time.time()-t0:.0f}s")


if __name__ == "__main__":
    log("device", dev, torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which in ("pie", "all"): run_pie()
    if which in ("jaad", "all"): run_jaad()
    log("DONE")
