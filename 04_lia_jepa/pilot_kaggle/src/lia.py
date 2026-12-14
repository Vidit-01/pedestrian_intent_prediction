"""LIA-JEPA pilot model (idea.md §4 with the pilot reductions of pilot.md §1/§2) and Stage-1 training.

Variants: full (K=4, joint type-plan FiLM, plan dropout), add (K=4, type token + plan FiLM), K1 (K=1, ego in
predictor), noego (K=4, FiLM from the type only).
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

VARIANTS = {
    "full": dict(K=4, cond="joint", ego=True),
    "add": dict(K=4, cond="add", ego=True),
    "K1": dict(K=1, cond="joint", ego=True),
    "noego": dict(K=4, cond="noego", ego=False),
}


class Adapter(nn.Module):
    def __init__(self, din=1024, d=384):
        super().__init__()
        self.ln = nn.LayerNorm(din)
        self.fc1 = nn.Linear(din, d)
        self.fc2 = nn.Linear(d, d)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(self.ln(x.float()))))


class Block(nn.Module):
    """Pre-LN transformer block; optional FiLM (gamma, beta) applied to both normalised sub-layer inputs."""

    def __init__(self, d=384, heads=6, mlp=4.0, drop=0.0):
        super().__init__()
        self.ln1 = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, dropout=drop, batch_first=True)
        self.ln2 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, int(d * mlp)), nn.GELU(), nn.Linear(int(d * mlp), d))

    def forward(self, x, film=None, mask=None):
        h = self.ln1(x)
        if film is not None:
            g, b = film
            h = h * (1 + g[:, None]) + b[:, None]
        x = x + self.attn(h, h, h, attn_mask=mask, need_weights=False)[0]
        h = self.ln2(x)
        if film is not None:
            h = h * (1 + g[:, None]) + b[:, None]
        return x + self.mlp(h)


class PastTokens(nn.Module):
    """Adapted pedestrian tokens (Tp x 8) + one box token per past segment, with learned positions."""

    def __init__(self, d=384, Tp=2, ntok=8, box_dim=124):
        super().__init__()
        self.box = nn.Sequential(nn.Linear(box_dim, d), nn.GELU(), nn.Linear(d, d))
        self.pos = nn.Parameter(torch.zeros(1, Tp * (ntok + 1), d))
        nn.init.trunc_normal_(self.pos, std=0.02)
        self.Tp, self.ntok = Tp, ntok

    def forward(self, a_past, box):  # a_past (B,Tp,8,d), box (B,Tp,124)
        B = a_past.shape[0]
        t = torch.cat([a_past, self.box(box)[:, :, None]], 2)  # B,Tp,9,d
        return t.reshape(B, -1, t.shape[-1]) + self.pos


class Posterior(nn.Module):
    """Intent posterior Q_phi: 2-layer transformer with CLS -> K logits. No ego input."""

    def __init__(self, K, d=384, layers=2, heads=6, Tp=2, ntok=8, box_dim=124):
        super().__init__()
        self.past = PastTokens(d, Tp, ntok, box_dim)
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        self.blocks = nn.ModuleList([Block(d, heads) for _ in range(layers)])
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, K)
        self.K = K

    def forward(self, a_past, box):
        x = self.past(a_past, box)
        x = torch.cat([self.cls.expand(x.shape[0], -1, -1), x], 1)
        for b in self.blocks:
            x = b(x)
        h = self.ln(x[:, 0])
        return self.head(h), h


class PlanEncoder(nn.Module):
    """phi(a): 1D conv + MLP over the H-step (speed, accel) plan -> 64-d."""

    def __init__(self, H=4, dp=64):
        super().__init__()
        self.conv = nn.Conv1d(2, 32, 3, padding=1)
        self.mlp = nn.Sequential(nn.Linear(32 * H, dp), nn.GELU(), nn.Linear(dp, dp))

    def forward(self, a):  # B,H,2
        return self.mlp(F.gelu(self.conv(a.transpose(1, 2))).flatten(1))


class Predictor(nn.Module):
    def __init__(self, K, cond="joint", d=384, layers=4, heads=6, Tp=2, H=4, ntok=8, box_dim=124, de=64, dp=64):
        super().__init__()
        self.K, self.cond, self.H, self.ntok, self.Tp = K, cond, H, ntok, Tp
        self.past = PastTokens(d, Tp, ntok, box_dim)
        self.queries = nn.Parameter(torch.zeros(1, H * ntok, d))
        nn.init.trunc_normal_(self.queries, std=0.02)
        self.type_emb = nn.Embedding(K, de)
        if cond in ("joint", "add"):
            self.plan_enc = PlanEncoder(H, dp)
            self.null_plan = nn.Parameter(torch.zeros(dp))
            nn.init.normal_(self.null_plan, std=0.02)
        cin = {"joint": de + dp, "add": dp, "noego": de}[cond]
        self.films = nn.ModuleList([nn.Sequential(nn.Linear(cin, 256), nn.GELU(), nn.Linear(256, 2 * d)) for _ in range(layers)])
        for f in self.films:  # FiLM starts near identity; small random weights break the symmetry between modes
            nn.init.normal_(f[-1].weight, std=0.02)
            nn.init.zeros_(f[-1].bias)
        if cond == "add":
            self.type_tok = nn.Linear(de, d)
        self.blocks = nn.ModuleList([Block(d, heads) for _ in range(layers)])
        self.ln = nn.LayerNorm(d)
        self.out = nn.Linear(d, d)
        nn.init.zeros_(self.out.weight)  # residual predictor starts at copy-last
        nn.init.zeros_(self.out.bias)
        # attention mask (True = blocked): past attends past(+type); query h attends past, type, queries <= h
        n_p = Tp * (ntok + 1) + (1 if cond == "add" else 0)
        n_q = H * ntok
        m = torch.zeros(n_p + n_q, n_p + n_q, dtype=torch.bool)
        m[:n_p, n_p:] = True
        qh = torch.arange(n_q) // ntok
        m[n_p:, n_p:] = qh[None, :] > qh[:, None]
        self.register_buffer("mask", m, persistent=False)
        self.n_p = n_p

    def plan_embedding(self, plan, null_mask, B):
        if plan is None:
            return self.null_plan[None].expand(B, -1)
        e = self.plan_enc(plan)
        if null_mask is not None:
            e = torch.where(null_mask[:, None], self.null_plan[None].expand(B, -1), e)
        return e

    def forward(self, a_past, box, plan=None, null_mask=None, base=None):
        """Returns s_hat (B, K, H, ntok, d). plan: (B,H,2) normalised or None (=> null plan).
        base: (B, 8, d) stop-grad EMA-target latent of the present segment (pre-LayerNorm) for the residual skip."""
        B, K = a_past.shape[0], self.K
        x = self.past(a_past, box)  # B,P,d
        ek = self.type_emb.weight  # K,de
        if self.cond == "joint":
            pe = self.plan_embedding(plan, null_mask, B)  # B,dp
            c = torch.cat([ek[None].expand(B, -1, -1), pe[:, None].expand(-1, K, -1)], -1)
        elif self.cond == "add":
            pe = self.plan_embedding(plan, null_mask, B)
            c = pe[:, None].expand(-1, K, -1)
        else:
            c = ek[None].expand(B, -1, -1)
        c = c.reshape(B * K, -1)
        x = x[:, None].expand(-1, K, -1, -1).reshape(B * K, x.shape[1], -1)
        toks = [x]
        if self.cond == "add":
            toks.append(self.type_tok(ek)[None].expand(B, -1, -1).reshape(B * K, 1, -1))
        # future queries start from the present segment's adapted tokens (+ learned (h, token) embeddings)
        pres = a_past[:, -1].float()  # B,8,d
        pres_q = pres[:, None].expand(-1, self.H, -1, -1).reshape(B, self.H * self.ntok, -1)
        pres_q = pres_q[:, None].expand(-1, K, -1, -1).reshape(B * K, self.H * self.ntok, -1)
        toks.append(pres_q + self.queries)
        x = torch.cat(toks, 1)
        for blk, film in zip(self.blocks, self.films):
            g, b = film(c).chunk(2, -1)
            x = blk(x, (g, b), self.mask)
        # residual to the present tokens, then the same parameter-free LayerNorm as the EMA targets
        if base is None:
            base = pres
        base_q = base.float().detach()[:, None].expand(-1, self.H, -1, -1).reshape(B, self.H * self.ntok, -1)
        base_q = base_q[:, None].expand(-1, K, -1, -1).reshape(B * K, self.H * self.ntok, -1)
        y = self.out(self.ln(x[:, self.n_p :])) + base_q
        y = F.layer_norm(y.float(), (y.shape[-1],))
        return y.reshape(B, K, self.H, self.ntok, -1)


class LIAJEPA(nn.Module):
    def __init__(self, variant="full", d=384, Tp=2, H=4, post_layers=2, pred_layers=4):
        super().__init__()
        v = VARIANTS[variant]
        self.variant, self.K, self.ego = variant, v["K"], v["ego"]
        self.adapter = Adapter(1024, d)
        self.target = Adapter(1024, d)
        self.target.load_state_dict(self.adapter.state_dict())
        for p in self.target.parameters():
            p.requires_grad_(False)
        self.posterior = Posterior(self.K, d, post_layers, 6, Tp)
        self.predictor = Predictor(self.K, v["cond"], d, pred_layers, 6, Tp, H)
        self.Tp, self.H, self.d = Tp, H, d

    def targets(self, f):  # frozen V-JEPA tokens (...,8,1024) -> stop-grad EMA target latents (LN, JEPA-style)
        with torch.no_grad():
            t = self.target(f)
            return F.layer_norm(t, (t.shape[-1],))

    def encode_past(self, fpast):  # (B,Tp,8,1024)
        return self.adapter(fpast)

    def base(self, fpast):  # stop-grad EMA target of the present segment, pre-LayerNorm (B,8,d)
        with torch.no_grad():
            return self.target(fpast[:, -1]).float()

    @torch.no_grad()
    def ema_update(self, tau):
        for pt, po in zip(self.target.parameters(), self.adapter.parameters()):
            pt.mul_(tau).add_(po.detach(), alpha=1 - tau)


def horizon_weights(H, decay=0.85, device="cpu"):
    w = decay ** torch.arange(H, dtype=torch.float32, device=device)
    return w / w.sum()


def per_mode_err(s_hat, tgt, w):
    """s_hat (B,K,H,8,d), tgt (B,H,8,d) -> weighted L1 per mode (B,K) and per-horizon (B,K,H)."""
    e = (s_hat.float() - tgt[:, None].float()).abs().mean((-1, -2))  # B,K,H
    return (e * w).sum(-1), e


# ------------------------------------------------------------------------------------ data
class SegData:
    """GPU-resident cached features and per-segment side info."""

    def __init__(self, feats_path, side_path, device):
        f = np.load(feats_path, mmap_mode="r")
        self.feats = torch.from_numpy(np.ascontiguousarray(f)).to(device)  # N,8,1024 fp16
        z = np.load(side_path)
        self.box = torch.from_numpy(z["boxfeat"]).to(device)  # N,124
        self.plan = torch.from_numpy(z["plan_norm"]).to(device)  # N,H,2 (logged)
        self.split_idx = {k: (torch.from_numpy(z[f"{k}_pres"]).to(device), torch.from_numpy(z[f"{k}_past"]).to(device),
                              torch.from_numpy(z[f"{k}_fut"]).to(device)) for k in ("train", "val")}
        self.device = device

    def batch(self, past, fut=None):
        fp = self.feats[past]  # B,Tp,8,1024
        bx = self.box[past]  # B,Tp,124
        pl = self.plan[past[:, -1]]  # plan of the present segment
        ff = self.feats[fut] if fut is not None else None
        return fp, bx, pl, ff


def cosine(a, b, t, T):
    return b + (a - b) * 0.5 * (1 + math.cos(math.pi * min(t / max(T, 1), 1.0)))


# ------------------------------------------------------------------------------------ Stage 1
def train_stage1(variant, seed, data, cfg, log=print):
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = data.device
    c = cfg["stage1"]
    model = LIAJEPA(variant, d=c["d"], Tp=cfg["Tp"], H=cfg["H"], post_layers=c["post_layers"], pred_layers=c["pred_layers"]).to(dev)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=c["lr"], weight_decay=c["wd"])
    scaler = torch.amp.GradScaler("cuda")
    pres, past, fut = data.split_idx["train"]
    n = len(pres)
    bs = c["batch"]
    steps_ep = max(1, n // bs)
    T = steps_ep * c["epochs"]
    warm = steps_ep
    w = horizon_weights(cfg["H"], c["h_decay"], dev)
    K = model.K
    step = 0
    hist = []
    t0 = time.time()
    for ep in range(c["epochs"]):
        model.train()
        perm = torch.randperm(n, device=dev)
        agg = dict(pred=0.0, post=0.0, div=0.0, n=0)
        for i in range(steps_ep):
            idx = perm[i * bs : (i + 1) * bs]
            fp, bx, pl, ff = data.batch(past[idx], fut[idx])
            lr = c["lr"] * min(1.0, (step + 1) / warm) * cosine(1.0, 0.0, max(0, step - warm), T - warm)
            for g in opt.param_groups:
                g["lr"] = lr
            eps = c["wta_eps0"] * max(0.0, 1 - step / (c["wta_anneal_frac"] * T))
            # cache_enabled=False: the no-grad winner pass below must not populate autocast's fp16 weight-cast
            # cache, otherwise the gradient pass reuses grad-less casts and the predictor never trains
            with torch.autocast("cuda", dtype=torch.float16, cache_enabled=False):
                tgt = model.targets(ff)  # B,H,8,d
                ap = model.encode_past(fp)
                bs_ = model.base(fp)
                logits, _ = model.posterior(ap.detach(), bx)  # posterior CE does not reshape the shared adapter
                if model.ego:
                    drop = torch.rand(len(idx), device=dev) < c["plan_dropout"]
                    s_mix = model.predictor(ap, bx, pl, drop, bs_)
                    e_mix, _ = per_mode_err(s_mix, tgt, w)
                    # winner always chosen under the logged plan: identical to e_mix except on plan-dropout samples
                    e_log = e_mix.detach().clone()
                    if drop.any():
                        with torch.no_grad():
                            e_log[drop] = per_mode_err(model.predictor(ap[drop], bx[drop], pl[drop], None, bs_[drop]), tgt[drop], w)[0].to(e_log.dtype)
                else:
                    e_mix, _ = per_mode_err(model.predictor(ap, bx, None, None, bs_), tgt, w)
                    e_log = e_mix.detach()
                kstar = e_log.argmin(1)
                oh = F.one_hot(kstar, K).float()
                W = (1 - eps) * oh + eps / K if K > 1 else oh
                L_pred = (W * e_mix).sum(1).mean()
                L_post = F.cross_entropy(logits.float(), kstar) if K > 1 else logits.sum() * 0
                pbar = logits.float().softmax(-1).mean(0)
                L_div = c["lambda_div"] * (pbar * (pbar * K + 1e-8).log()).sum() if K > 1 else L_pred * 0
                loss = L_pred + L_post + L_div
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt)
            scaler.update()
            # EMA momentum tau: ema0 -> 1.0 on a cosine schedule
            model.ema_update(c["ema0"] + (1 - c["ema0"]) * (1 - math.cos(math.pi * step / T)) / 2)
            step += 1
            agg["pred"] += L_pred.item(); agg["post"] += L_post.item(); agg["div"] += float(L_div.detach()); agg["n"] += 1
        v = evaluate_stage1(model, data, "val", w)
        rec = dict(epoch=ep + 1, train_pred=agg["pred"] / agg["n"], train_post=agg["post"] / agg["n"], train_div=agg["div"] / agg["n"], **v, min=(time.time() - t0) / 60)
        hist.append(rec)
        log(f"[{variant} s{seed}] ep {ep+1:2d} " + " ".join(f"{k}={x:.4f}" if isinstance(x, float) else f"{k}={x}" for k, x in rec.items() if k != "epoch"))
    return model, hist


@torch.no_grad()
def evaluate_stage1(model, data, split, w, bs=1024):
    model.eval()
    pres, past, fut = data.split_idx[split]
    tot = dict(val_pred_logged=0.0, val_pred_null=0.0, val_copy=0.0, tgt_std=0.0)
    usage = torch.zeros(model.K, device=data.device)
    n = 0
    for i in range(0, len(pres), bs):
        p, f = past[i : i + bs], fut[i : i + bs]
        fp, bx, pl, ff = data.batch(p, f)
        with torch.autocast("cuda", dtype=torch.float16):
            tgt = model.targets(ff)
            ap = model.encode_past(fp)
            logits, _ = model.posterior(ap, bx)
            bs_ = model.base(fp)
            e_l, _ = per_mode_err(model.predictor(ap, bx, pl if model.ego else None, None, bs_), tgt, w)
            e_n, _ = per_mode_err(model.predictor(ap, bx, None, None, bs_), tgt, w)
            cur = model.targets(fp[:, -1])  # B,8,d
            e_c = ((cur[:, None] - tgt).abs().mean((-1, -2)) * w).sum(-1)
        tot["val_pred_logged"] += e_l.min(1).values.sum().item()
        tot["val_pred_null"] += e_n.min(1).values.sum().item()
        tot["val_copy"] += e_c.sum().item()
        tot["tgt_std"] += tgt.float().std(0).mean().item() * len(p)
        usage += torch.bincount(e_l.argmin(1), minlength=model.K).float()
        n += len(p)
    out = {k: v / n for k, v in tot.items()}
    out["usage_min"] = float((usage / usage.sum()).min())
    return out


# ------------------------------------------------------------------------------------ inference helpers
@torch.no_grad()
def infer(model, feats, box, past_idx, plan=None, fut_idx=None, bs=512, want=("pi", "hq", "pooled")):
    """past_idx (M,Tp) LongTensor on device; plan: None (null plan) or (M,H,2) normalised tensor.
    Returns dict of numpy arrays: pi (M,K), hq (M,d), pooled (M,K,d) [mean over H x 8], hpooled (M,K,H,d),
    err (M,K,H) [L1 vs EMA targets, needs fut_idx]."""
    model.eval()
    out = {k: [] for k in want}
    for i in range(0, len(past_idx), bs):
        p = past_idx[i : i + bs]
        fp, bx = feats[p], box[p]
        with torch.autocast("cuda", dtype=torch.float16):
            ap = model.encode_past(fp)
            logits, hq = model.posterior(ap, bx)
            need_pred = any(k in want for k in ("pooled", "hpooled", "err"))
            if need_pred:
                pl = None if (plan is None or not model.ego) else plan[i : i + bs]
                s = model.predictor(ap, bx, pl, None, model.base(fp)).float()  # B,K,H,8,d
        if "pi" in want:
            out["pi"].append(logits.float().softmax(-1).cpu())
        if "hq" in want:
            out["hq"].append(hq.float().cpu())
        if "pooled" in want:
            out["pooled"].append(s.mean((2, 3)).cpu())
        if "hpooled" in want:
            out["hpooled"].append(s.mean(3).half().cpu())
        if "err" in want:
            tgt = model.targets(feats[fut_idx[i : i + bs]]).float()
            out["err"].append((s - tgt[:, None]).abs().mean((-1, -2)).cpu())
    return {k: torch.cat(v).numpy() for k, v in out.items()}


def load_model(path, device):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    c = ck["cfg"]
    m = LIAJEPA(ck["variant"], d=c["stage1"]["d"], Tp=c["Tp"], H=c["H"], post_layers=c["stage1"]["post_layers"], pred_layers=c["stage1"]["pred_layers"])
    m.load_state_dict(ck["state"])
    return m.to(device).eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", required=True)
    ap.add_argument("--feats", required=True)
    ap.add_argument("--side", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", required=True, help="comma list of variant:seed")
    ap.add_argument("--gpu", type=int, default=0)
    a = ap.parse_args()
    torch.cuda.set_device(a.gpu)
    dev = f"cuda:{a.gpu}"
    with open(a.cfg) as f:
        cfg = json.load(f)
    data = SegData(a.feats, a.side, dev)
    for job in a.jobs.split(","):
        variant, seed = job.split(":")
        seed = int(seed)
        model, hist = train_stage1(variant, seed, data, cfg, log=lambda s: print(s, flush=True))
        torch.save(dict(state=model.state_dict(), variant=variant, seed=seed, cfg=cfg, hist=hist), os.path.join(a.out, f"stage1_{variant}_seed{seed}.pt"))
        print(f"[stage1] saved {variant} seed {seed}", flush=True)


if __name__ == "__main__":
    main()
