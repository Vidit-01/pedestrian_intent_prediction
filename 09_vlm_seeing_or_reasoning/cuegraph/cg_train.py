"""CueGraph pilot training (prereg_cuegraph_pilot.md §2). CPU. Writes cuegraph/cache/preds.npz (+ train_log.txt).
For each model x seed x outer fold: train on 3 folds, early-stop on the inner fold, predict the outer fold (OOF) and
val / test / pm / jaad. CG models also store concept logits and the two concept controls (permutation, walking intervention)."""
import json, os, sys, time
import numpy as np, torch, torch.nn as nn
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

H = os.path.dirname(os.path.abspath(__file__)); C = os.path.join(H, "cache")
torch.set_num_threads(8)
Dz = np.load(os.path.join(C, "cg_data.npz"))
SPL = ["train", "val", "test", "pm", "jaad"]
D = {sp: {k.split("__")[1]: Dz[k] for k in Dz.files if k.startswith(sp + "__")} for sp in SPL}
mu = D["train"]["seq"].reshape(-1, 6).mean(0); sd = D["train"]["seq"].reshape(-1, 6).std(0) + 1e-8
T = {}
for sp in SPL:
    s = (D[sp]["seq"] - mu) / sd
    T[sp] = dict(seq=torch.tensor(s, dtype=torch.float32), g6g=torch.tensor(s.reshape(-1, 8, 2, 6).mean(2), dtype=torch.float32),
                 Z=torch.tensor(D[sp]["Z"], dtype=torch.float32), y=torch.tensor(D[sp]["y"], dtype=torch.float32),
                 C=torch.tensor(D[sp]["C"], dtype=torch.float32))
NPERM = 20; PERMS = [np.random.default_rng(1000 + i).permutation(len(D["test"]["y"])) for i in range(NPERM)]
LOG = open(os.path.join(H, "train_log.txt"), "a")


def say(*a):
    s = time.strftime("%H:%M:%S ") + " ".join(map(str, a)); print(s, flush=True); LOG.write(s + "\n"); LOG.flush()


class TF(nn.Module):
    def __init__(self, din, d, ff):
        super().__init__()
        self.inp = nn.Linear(din, d); self.pos = nn.Parameter(torch.zeros(1, 8, d))
        self.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 4, ff, 0.2, batch_first=True), 2)
        self.out = nn.Linear(d, 1)

    def forward(self, x):
        return self.out(self.enc(self.inp(x) + self.pos).mean(1)).squeeze(-1)


class Net(nn.Module):
    """kind: gru | mlp | enc_tf | g6enc_tf | cg.  cg flags: conc, resid, binar, full."""
    def __init__(self, kind, conc=True, resid=True, binar=False, full=False):
        super().__init__()
        self.kind, self.conc, self.resid, self.binar, self.full = kind, conc, resid, binar, full
        nv = 3 if full else 2
        if kind == "gru":
            self.gru = nn.GRU(6, 32, batch_first=True); self.out = nn.Linear(32, 1)
        elif kind == "mlp":
            self.mlp = nn.Sequential(nn.Linear(128, 64), nn.ReLU(), nn.Dropout(0.3), nn.Linear(64, 1))
        elif kind == "enc_tf":
            self.tf = TF(128, 64, 128)
        elif kind == "g6enc_tf":
            self.tf = TF(6 + 128, 128, 256)
        else:
            din = 6
            if conc:
                self.hp = nn.Linear(64, 2); self.hs = nn.Linear(64, 3); din += 5
            if resid:
                self.r = nn.Sequential(nn.Linear(64 * nv, 16), nn.Dropout(0.5)); din += 16
            self.tf = TF(din, 128, 256)

    def concepts(self, b):
        return torch.cat([self.hp(b["Z"][:, 0]), self.hs(b["Z"][:, 1])], -1)      # [B,8,5] walking,looking,signal,crosswalk,intersection

    def forward(self, b, c_override=None):
        if self.kind == "gru":
            return self.out(self.gru(b["seq"])[0][:, -1]).squeeze(-1), None
        pz = torch.cat([b["Z"][:, 0], b["Z"][:, 1]], -1)
        if self.kind == "mlp":
            return self.mlp(pz.mean(1)).squeeze(-1), None
        if self.kind == "enc_tf":
            return self.tf(pz), None
        if self.kind == "g6enc_tf":
            return self.tf(torch.cat([b["g6g"], pz], -1)), None
        parts = [b["g6g"]]; c = None
        if self.conc:
            c = self.concepts(b) if c_override is None else c_override
            if self.binar:
                s = torch.sigmoid(c); parts.append((c > 0).float() + s - s.detach())
            else:
                parts.append(c)
        if self.resid:
            rz = torch.cat([b["Z"][:, 0], b["Z"][:, 1]] + ([b["Z"][:, 2]] if self.full else []), -1)
            parts.append(self.r(rz))
        return self.tf(torch.cat(parts, -1)), c


def sub(sp, idx=None):
    t = T[sp]
    return t if idx is None else {k: v[idx] for k, v in t.items()}


def predict(m, b, **kw):
    m.eval()
    with torch.no_grad():
        lo, c = m(b, **kw)
    return lo.numpy(), (None if c is None else c.mean(1).numpy())


def fit(spec, seed, tr_idx, es_idx):
    torch.manual_seed(seed)
    m = Net(spec["kind"], **spec.get("flags", {})); lam = spec.get("lam", 0.0)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-2); bce = nn.BCEWithLogitsLoss()
    tr, es = sub("train", tr_idx), sub("train", es_idx); yes = es["y"].numpy()
    best, best_state, bad, ep_best = -1, None, 0, 0
    g = torch.Generator().manual_seed(seed)
    for ep in range(60):
        m.train(); perm = torch.randperm(len(tr_idx), generator=g)
        for i in range(0, len(perm), 64):
            bi = perm[i:i + 64]; b = {k: v[bi] for k, v in tr.items()}
            lo, c = m(b); loss = bce(lo, b["y"])
            if lam > 0 and c is not None:
                loss = loss + lam * bce(c.mean(1), b["C"])
            opt.zero_grad(); loss.backward(); opt.step()
        a = roc_auc_score(yes, predict(m, es)[0])
        if a > best:
            best, bad, ep_best = a, 0, ep; best_state = {k: v.clone() for k, v in m.state_dict().items()}
        else:
            bad += 1
            if bad >= 10:
                break
    m.load_state_dict(best_state)
    return m, best, ep_best


SPECS = {
    "G6_temporal": dict(kind="gru"),
    "ENC_MLP": dict(kind="mlp"),
    "ENC_temporal": dict(kind="enc_tf"),
    "G6ENC_temporal": dict(kind="g6enc_tf"),
    **{f"CG_lam{l}": dict(kind="cg", lam=l) for l in (0.0, 0.1, 0.3, 1.0, 3.0)},
}
# variants that need lambda use the val-selected lambda -> run after the sweep (second invocation with --variants LAM)
if len(sys.argv) > 2 and sys.argv[1] == "--variants":
    L = float(sys.argv[2])
    SPECS = {f"CGconc_lam{L}": dict(kind="cg", lam=L, flags=dict(resid=False)),
             "CGresid": dict(kind="cg", lam=0.0, flags=dict(conc=False)),
             f"CGbin_lam{L}": dict(kind="cg", lam=L, flags=dict(binar=True)),
             f"CGfull_lam{L}": dict(kind="cg", lam=L, flags=dict(full=True))}
OUTF = os.path.join(C, "preds.npz" if len(sys.argv) < 2 else "preds_variants.npz")

gtr = D["train"]["clip"]; folds = list(GroupKFold(5).split(np.zeros(len(gtr)), groups=gtr))
fold_of = np.empty(len(gtr), int)
for k, (_, te) in enumerate(folds):
    fold_of[te] = k
R = dict(np.load(OUTF)) if os.path.exists(OUTF) else {}
say("start", list(SPECS), "folds", [len(f[1]) for f in folds])
for name, spec in SPECS.items():
    for seed in range(5):
        tag = f"{name}|s{seed}"
        if f"{tag}|test" in R:
            continue
        t0 = time.time(); oof = np.zeros(len(gtr)); acc = {sp: [] for sp in SPL[1:]}; cacc = {sp: [] for sp in SPL}
        perm_l, int_d, es_auc, eps = [], [], [], []
        for k in range(5):
            inner = (k + 1) % 5
            tr_idx = np.flatnonzero((fold_of != k) & (fold_of != inner)); es_idx = np.flatnonzero(fold_of == inner)
            m, a, ep = fit(spec, seed * 100 + k, tr_idx, es_idx); es_auc.append(a); eps.append(ep)
            ok = np.flatnonzero(fold_of == k)
            lo, c = predict(m, sub("train", ok)); oof[ok] = lo
            if c is not None:
                cacc["train"].append((ok, c))
            for sp in SPL[1:]:
                lo, c = predict(m, sub(sp)); acc[sp].append(lo)
                if c is not None:
                    cacc[sp].append(c)
            if spec["kind"] == "cg" and m.conc:
                bt = sub("test"); _, cfull = None, None
                m.eval()
                with torch.no_grad():
                    cg = m.concepts(bt)
                    perm_l.append([m(bt, c_override=cg[torch.as_tensor(pi)])[0].numpy() for pi in PERMS])
                    hi, lo_ = cg.clone(), cg.clone(); hi[..., 0] = 4.0; lo_[..., 0] = -4.0
                    int_d.append(float((m(bt, c_override=hi)[0] - m(bt, c_override=lo_)[0]).mean()))
        R[f"{tag}|oof"] = oof
        for sp in SPL[1:]:
            R[f"{tag}|{sp}"] = np.mean(acc[sp], 0)          # mean logit over fold models
            if cacc[sp]:
                R[f"{tag}|{sp}|conc"] = np.mean(cacc[sp], 0)
        if perm_l:
            R[f"{tag}|test_perm"] = np.mean(np.array(perm_l), 0)    # [NPERM, Ntest]
            R[f"{tag}|walk_int"] = np.array(int_d)
        R[f"{tag}|es_auc"] = np.array(es_auc); R[f"{tag}|ep"] = np.array(eps)
        sg = lambda z: 1 / (1 + np.exp(-z))
        say(f"{tag}: inner-ES AUC {np.mean(es_auc):.3f} ep {np.mean(eps):.1f} | OOF {roc_auc_score(D['train']['y'], oof):.3f} "
            f"| val {roc_auc_score(D['val']['y'], R[f'{tag}|val']):.3f} | {time.time() - t0:.0f}s")
        np.savez(OUTF, **R)
say("done")
