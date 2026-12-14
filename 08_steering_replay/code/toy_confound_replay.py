#!/usr/bin/env python
"""
toy_confound_replay.py -- rebuild of the trained-transformer confound-replay experiment
(docs/04_EVIDENCE_SO_FAR.md section 1.1), written from the doc's description.

Task: 8-token sequences. pos 2 = subject noun, singular/plural (z). pos 4 = adjective of
family A/B (w). pos 7 = QUERY. Target at pos 7 = VERB_PL if z else VERB_SG. w is irrelevant.
Model: 2-layer pre-LN causal transformer, d=64, 4 heads; 1,500 Adam steps, batch 512.
Site: residual stream at the input to block 2 (after block 1), all 8 tokens.

Theorem 1 check: field mu_w built from a contrast set where P(w=z)=p. With
delta = P(z=1|w=1) - P(z=1|w=0), first-order effect e(mu_w^P) = e(mu_w^adj) + delta*e(mu_z).
Since the model ignores w, ratio e(mu_w^P)/e(mu_z) ~= delta.

Outputs (in --out): config.json, accuracies.csv, confound_sweep.csv,
confound_decomposition_check.csv, steering_vs_margin.csv, summary.json, confound_sweep.png
"""
import argparse, json, math, os, time
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as Fn

# ---------------------------------------------------------------- vocabulary
N_FILL, N_NOUN, N_ADJ = 16, 8, 8
FILL0 = 0
SG0 = FILL0 + N_FILL            # singular nouns
PL0 = SG0 + N_NOUN              # plural nouns (same index order as singular)
ADJA0 = PL0 + N_NOUN            # adjective family A (w=0)
ADJB0 = ADJA0 + N_ADJ           # adjective family B (w=1)
QUERY = ADJB0 + N_ADJ
VERB_SG = QUERY + 1
VERB_PL = QUERY + 2
V = VERB_PL + 1
T = 8


def sample(n, gen, p_eq=None):
    """p_eq=None: z, w independent (balanced). Else w=z with prob p_eq."""
    z = torch.randint(0, 2, (n,), generator=gen)
    if p_eq is None:
        w = torch.randint(0, 2, (n,), generator=gen)
    else:
        same = torch.rand(n, generator=gen) < p_eq
        w = torch.where(same, z, 1 - z)
    x = torch.randint(FILL0, FILL0 + N_FILL, (n, T), generator=gen)
    noun = torch.randint(0, N_NOUN, (n,), generator=gen)
    adj = torch.randint(0, N_ADJ, (n,), generator=gen)
    x[:, 2] = torch.where(z == 1, PL0 + noun, SG0 + noun)
    x[:, 4] = torch.where(w == 1, ADJB0 + adj, ADJA0 + adj)
    x[:, 7] = QUERY
    y = torch.where(z == 1, VERB_PL, VERB_SG)
    return x, y, z, w


# ---------------------------------------------------------------- model
class Block(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, h, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.register_buffer("mask", torch.triu(torch.ones(T, T, dtype=torch.bool), 1))

    def forward(self, x):
        a = self.ln1(x)
        x = x + self.attn(a, a, a, attn_mask=self.mask, need_weights=False)[0]
        return x + self.mlp(self.ln2(x))


class Toy(nn.Module):
    def __init__(self, d=64, h=4):
        super().__init__()
        self.emb, self.pos = nn.Embedding(V, d), nn.Parameter(torch.randn(T, d) * 0.02)
        self.b1, self.b2 = Block(d, h), Block(d, h)
        self.lnf, self.unemb = nn.LayerNorm(d), nn.Linear(d, V)

    def site(self, x):            # residual at the input to block 2
        return self.b1(self.emb(x) + self.pos)

    def top(self, H):             # block 2 + final LN; returns final normalised residual (N,T,d)
        return self.lnf(self.b2(H))

    def logits(self, H):
        return self.unemb(self.top(H))

    def forward(self, x):
        return self.logits(self.site(x))


def native(model, H):
    lg = model.logits(H)[:, 7]
    return lg[:, VERB_PL] - lg[:, VERB_SG]


class LinProbe:
    """logistic probe on mean-pooled final normalised residual; evaluator F(H) = w.pool + b"""
    def __init__(self, model, H, y, dev, steps=500):
        with torch.no_grad():
            P = model.top(H).mean(1)
        self.mu, self.sd = P.mean(0), P.std(0) + 1e-6
        lin = nn.Linear(P.shape[1], 1).to(dev)
        opt = torch.optim.Adam(lin.parameters(), lr=1e-2)
        Pn = (P - self.mu) / self.sd
        for _ in range(steps):
            opt.zero_grad()
            loss = Fn.binary_cross_entropy_with_logits(lin(Pn).squeeze(-1), y.float()) + 1e-3 * (lin.weight ** 2).sum()
            loss.backward(); opt.step()
        self.lin = lin.requires_grad_(False)
        self.model = model

    def __call__(self, H):
        return self.lin((self.model.top(H).mean(1) - self.mu) / self.sd).squeeze(-1)

    def acc(self, H, y):
        with torch.no_grad():
            return float(((self(H) > 0).long() == y).float().mean())


# ---------------------------------------------------------------- measurement
def field(H, c, strat=None):
    """per-token class-mean difference (T,d). strat: z-stratified (average of within-stratum diffs)"""
    if strat is None:
        return H[c == 1].mean(0) - H[c == 0].mean(0)
    return 0.5 * sum(H[(c == 1) & (strat == s)].mean(0) - H[(c == 0) & (strat == s)].mean(0) for s in (0, 1))


def mean_grad(F, H):
    H = H.clone().requires_grad_(True)
    g, = torch.autograd.grad(F(H).sum(), H)
    return g.mean(0)                                  # (T,d)


def effects(F, g, H, M, alphas=(1.0,)):
    first = float((g * M).sum())
    out = {"first_order": first}
    with torch.no_grad():
        base = F(H)
        for a in alphas:
            out[f"a{a}"] = float((F(H + a * M) - base).mean())
    return out


def margin(F, H, c):
    with torch.no_grad():
        s = F(H)
    return float(s[c == 1].mean() - s[c == 0].mean())


def imbalance(z, w):
    return float(z[w == 1].float().mean() - z[w == 0].float().mean())


def run_seed(seed, args, dev, log):
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(1000 + seed)
    model = Toy().to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    t0 = time.time()
    for step in range(args.steps):
        x, y, _, _ = sample(args.batch, gen)
        x, y = x.to(dev), y.to(dev)
        loss = Fn.cross_entropy(model(x)[:, 7], y)
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 500 == 0 or step == args.steps - 1:
            log(f"[seed {seed}] step {step} loss {loss.item():.4f}")
    model.eval().requires_grad_(False)
    log(f"[seed {seed}] trained in {time.time() - t0:.1f}s")

    def site_of(x):
        with torch.no_grad():
            return model.site(x.to(dev))

    # evaluation set Q (balanced) and accuracy
    xq, yq, zq, wq = sample(args.n_eval, gen)
    Hq, zq, wq = site_of(xq), zq.to(dev), wq.to(dev)
    with torch.no_grad():
        acc = float((model.logits(Hq)[:, 7].argmax(-1) == yq.to(dev)).float().mean())
    # probes
    xp, _, zp, wp = sample(args.n_probe, gen)
    Hp = site_of(xp)
    wprobe = LinProbe(model, Hp, wp.to(dev), dev)
    zprobe = LinProbe(model, Hp, zp.to(dev), dev)
    accs = dict(seed=seed, native_acc=acc, z_probe_acc=zprobe.acc(Hq, zq), w_probe_acc=wprobe.acc(Hq, wq))
    log(f"[seed {seed}] acc {accs}")

    evals = {"native": lambda H: native(model, H), "z_probe": zprobe, "w_probe": wprobe}
    grads = {k: mean_grad(F, Hq) for k, F in evals.items()}

    # balanced construction set -> mu_z, mu_w balanced (z-stratified)
    xb, _, zb, wb = sample(args.n_construct, gen)
    Hb, zb, wb = site_of(xb), zb.to(dev), wb.to(dev)
    mu_z = field(Hb, zb)
    mu_w_bal = field(Hb, wb, strat=zb)
    # confounded at p = 0.85 (decomposition check)
    xc, _, zc, wc = sample(args.n_construct, gen, p_eq=0.85)
    Hc, zc, wc = site_of(xc), zc.to(dev), wc.to(dev)
    mu_w_conf = field(Hc, wc)
    d85 = imbalance(zc, wc)
    rnd = torch.randn_like(mu_z); rnd *= mu_z.norm() / rnd.norm()

    svm, dec = [], []
    fields = {"mu_z": (mu_z, zq), "mu_w_balanced": (mu_w_bal, wq), "mu_w_confounded": (mu_w_conf, wq), "random": (rnd, None)}
    eff = {}
    for ek, F in evals.items():
        for fk, (M, cls) in fields.items():
            e = effects(F, grads[ek], Hq, M, alphas=(0.25, 1.0))
            mg = margin(F, Hq, cls) if cls is not None else 0.0
            eff[(ek, fk)] = e
            svm.append(dict(seed=seed, evaluator=ek, direction=fk, margin=mg, first_order=e["first_order"],
                            effect_a1=e["a1.0"], effect_a025_per_alpha=e["a0.25"] / 0.25,
                            rho=e["first_order"] / mg if cls is not None and abs(mg) > 1e-9 else None))
        for q, key in (("first_order", "first_order"), ("effect_a1", "a1.0")):
            pred = eff[(ek, "mu_w_balanced")][key] + d85 * eff[(ek, "mu_z")][key]
            obs = eff[(ek, "mu_w_confounded")][key]
            dec.append(dict(seed=seed, evaluator=ek, quantity=q, delta=d85, observed=obs, predicted=pred,
                            rel_err=abs(obs - pred) / abs(obs)))

    # confound sweep on the native evaluator
    sweep = []
    e_z = eff[("native", "mu_z")]
    for p in args.sweep:
        xs, _, zs, ws = sample(args.n_construct, gen, p_eq=p)
        Hs, zs, ws = site_of(xs), zs.to(dev), ws.to(dev)
        M = field(Hs, ws)
        e = effects(evals["native"], grads["native"], Hq, M)
        sweep.append(dict(seed=seed, p_eq=p, imbalance=imbalance(zs, ws),
                          ratio_first_order=e["first_order"] / e_z["first_order"],
                          ratio_alpha1=e["a1.0"] / e_z["a1.0"]))
        log(f"[seed {seed}] p={p:.2f} delta={sweep[-1]['imbalance']:+.4f} ratio1={sweep[-1]['ratio_first_order']:+.4f} ratioA1={sweep[-1]['ratio_alpha1']:+.4f}")
    return accs, svm, dec, sweep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--n-construct", type=int, default=4000)
    ap.add_argument("--n-eval", type=int, default=2000)
    ap.add_argument("--n-probe", type=int, default=4000)
    ap.add_argument("--sweep", default="0.5,0.6,0.7,0.8,0.9,0.95,1.0")
    ap.add_argument("--reference", default="results/toy/confound_sweep.csv")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    args.sweep = [float(s) for s in args.sweep.split(",")]
    os.makedirs(args.out, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    logf = open(os.path.join(args.out, "log.txt"), "w")

    def log(s):
        print(s, flush=True); logf.write(s + "\n"); logf.flush()

    json.dump(dict(vars(args), device=dev, torch=torch.__version__, V=V), open(os.path.join(args.out, "config.json"), "w"), indent=1)
    import pandas as pd
    A, S, D, W = [], [], [], []
    for s in [int(x) for x in args.seeds.split(",")]:
        a, svm, dec, sw = run_seed(s, args, dev, log)
        A.append(a); S += svm; D += dec; W += sw
    A, S, D, W = map(pd.DataFrame, (A, S, D, W))
    A.to_csv(os.path.join(args.out, "accuracies.csv"), index=False)
    S.to_csv(os.path.join(args.out, "steering_vs_margin.csv"), index=False)
    D.to_csv(os.path.join(args.out, "confound_decomposition_check.csv"), index=False)
    W.to_csv(os.path.join(args.out, "confound_sweep.csv"), index=False)

    def fit(x, y):
        s, i = np.polyfit(x, y, 1)
        return dict(slope=float(s), intercept=float(i), max_dev_identity=float(np.abs(y - x).max()), n=int(len(x)))

    summ = dict(first_order=fit(W.imbalance, W.ratio_first_order), alpha1=fit(W.imbalance, W.ratio_alpha1))
    ref = pd.read_csv(args.reference).dropna(subset=["p_eq"])
    summ["reference_first_order"] = fit(ref.imbalance, ref.ratio_first_order)
    summ["reference_alpha1"] = fit(ref.imbalance, ref.ratio_alpha1)
    summ["gate_slope_within_0.05_of_1"] = bool(abs(summ["first_order"]["slope"] - 1) <= 0.05)
    summ["accuracies"] = A.to_dict("records")
    dn = D[(D.evaluator == "native") & (D.quantity == "first_order")]
    summ["decomp_native_first_order_median_relerr"] = float(dn.rel_err.median())
    summ["decomp_first_order_median_relerr_by_evaluator"] = D[D.quantity == "first_order"].groupby("evaluator").rel_err.median().to_dict()
    summ["decomp_alpha1_median_relerr_by_evaluator"] = D[D.quantity == "effect_a1"].groupby("evaluator").rel_err.median().to_dict()
    q = lambda e, f, c: S[(S.evaluator == e) & (S.direction == f)][c].tolist()
    summ["native_mu_w_balanced_effect_a1"] = q("native", "mu_w_balanced", "effect_a1")
    summ["native_mu_z_effect_a1"] = q("native", "mu_z", "effect_a1")
    summ["wprobe_mu_w_balanced_effect_a1"] = q("w_probe", "mu_w_balanced", "effect_a1")
    summ["wprobe_mu_w_balanced_margin"] = q("w_probe", "mu_w_balanced", "margin")
    summ["rho_first_order"] = {f"{e}|{f}": q(e, f, "rho") for e, f in
                               (("native", "mu_z"), ("z_probe", "mu_z"), ("w_probe", "mu_w_balanced"))}
    json.dump(summ, open(os.path.join(args.out, "summary.json"), "w"), indent=1)
    log(json.dumps({k: summ[k] for k in ("first_order", "alpha1", "reference_first_order", "gate_slope_within_0.05_of_1")}, indent=1))

    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(4.6, 4))
    ax.plot([0, 1], [0, 1], "--", color="0.6", lw=1, label="Theorem 1: ratio = imbalance")
    ax.scatter(W.imbalance, W.ratio_first_order, s=22, color="#1f5aa6", label="first order (this run)")
    ax.scatter(W.imbalance, W.ratio_alpha1, s=22, facecolors="none", edgecolors="#1f5aa6", label="actual edit, α = 1 (this run)")
    ax.scatter(ref.imbalance, ref.ratio_first_order, s=14, marker="x", color="0.35", label="first order (reference CSV)")
    ax.set_xlabel("confound imbalance δ in contrast set"); ax.set_ylabel("w-vector effect ÷ z-vector effect (native)")
    f1 = summ["first_order"]
    ax.set_title(f"Toy replay: slope {f1['slope']:.3f}, intercept {f1['intercept']:+.3f}", fontsize=10)
    ax.legend(fontsize=7, frameon=False); ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(os.path.join(args.out, "confound_sweep.png"), dpi=200)
    log(f"[saved] {args.out}")


if __name__ == "__main__":
    main()
