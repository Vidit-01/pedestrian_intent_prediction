"""Train one or more RF-JEPA pilot models and evaluate them immediately (results saved per run, resumable).

python train.py --data DIR --out DIR --cfg pilot_config.json --jobs kind:cond:seed,... --gpu 0 --deadline <unix time>
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch

import models as M
from reactgrid import SIZE

TOKEN_L = 16
GLOBAL_L = 4


class Cond:
    """A dataset condition held on the GPU (frames uint8)."""

    def __init__(self, data_dir, name, dev):
        z = np.load(os.path.join(data_dir, f"{name}.npz"))
        self.frames = torch.from_numpy(np.load(os.path.join(data_dir, f"{name}_frames.npy"))).to(dev)
        self.act = torch.from_numpy(z["act"]).to(dev)
        self.pos = torch.from_numpy(z["pos"]).to(dev)
        self.types = torch.from_numpy(z["types"]).long().to(dev)
        self.kap = z["kap"]
        self.E, self.T = self.frames.shape[:2]
        self.n_train = int(self.E * 0.8)
        self.test_start = int(self.E * 0.9)
        self.dev = dev

    def sample(self, B, L, g):
        ep = torch.randint(0, self.n_train, (B,), device=self.dev, generator=g)
        t0 = torch.randint(0, self.T - L + 1, (B,), device=self.dev, generator=g)
        return self.window(ep, t0, L)

    def window(self, ep, t0, L):
        idx = t0[:, None] + torch.arange(L, device=self.dev)[None]
        e = ep[:, None]
        return dict(frames=self.frames[e, idx], pos=self.pos[e, idx], act=self.act[e, idx], types=self.types[ep])


def lr_at(step, total, base, warm=200):
    if step < warm:
        return base * (step + 1) / warm
    return base * 0.5 * (1 + math.cos(math.pi * (step - warm) / max(total - warm, 1)))


def train(kind, cond, seed, cfg, dev, log):
    torch.manual_seed(seed)
    gen = torch.Generator(device=dev).manual_seed(seed)
    m = M.build(kind).to(dev)
    tc = cfg["train"]
    is_global = kind in ("lewmg", "cfg")
    L = GLOBAL_L if is_global else TOKEN_L
    steps = tc["steps_global"] if is_global else tc["steps"]
    params = [p for p in m.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=tc["lr"], weight_decay=tc["wd"])
    scaler = torch.amp.GradScaler("cuda")
    bs = tc["batch"]
    t0 = time.time()
    m.train()
    agg = {}
    for s in range(steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(s, steps, tc["lr"])
        b = cond.sample(bs, L, gen)
        with torch.autocast("cuda", dtype=torch.float16):
            loss, logs = m.loss(b, s / steps)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        scaler.step(opt)
        scaler.update()
        for k, v in logs.items():
            agg[k] = agg.get(k, 0.0) + float(v)
        if (s + 1) % max(1, steps // 10) == 0:
            n = max(1, steps // 10)
            log(f"[{kind}/{seed}] step {s+1}/{steps} " + " ".join(f"{k}={v/n:.3f}" for k, v in agg.items()) + f" | {(time.time()-t0)/60:.1f} min")
            agg = {}
    return m, time.time() - t0


@torch.no_grad()
def fit_probes(m, cond, cfg, seed):
    """Ridge probes, latents -> entity positions (fit once on train data, then frozen)."""
    kind = m.kind
    dev = cond.dev
    g = torch.Generator(device=dev).manual_seed(seed + 1000)
    Xs, Ys, X2, Y2 = [], [], [], []
    is_global = kind in ("lewmg", "cfg")
    for _ in range(cfg["train"]["probe_batches"]):
        b = cond.sample(128, 2, g)
        m.eval()
        if is_global:
            z = m.encode(b["frames"])  # (B,2,D)
            Xs.append(z.flatten(0, 1).float())
            Ys.append(b["pos"].reshape(len(z) * 2, 14).float())
        else:
            z = m.encode(b["frames"], b["pos"])  # (B,2,n,D)
            pos = b["pos"]
            if m.shared:
                Xs.append(z[:, :, 1].flatten(0, 1).float())
                Ys.append(pos[:, :, 0].flatten(0, 1).float())
                X2.append(z[:, :, 2].flatten(0, 1).float())
                Y2.append(pos[:, :, 1:].reshape(len(z) * 2, 12).float())
            else:
                Xs.append(z[:, :, 1:].flatten(0, 2).float())
                Ys.append(pos.flatten(0, 2).float())

    def ridge(X, Y, lam=1e-1):
        X, Y = torch.cat(X).double(), torch.cat(Y).double()
        xm, ym = X.mean(0), Y.mean(0)
        Xc, Yc = X - xm, Y - ym
        A = torch.linalg.solve(Xc.T @ Xc + lam * len(Xc) * torch.eye(Xc.shape[1], device=dev, dtype=X.dtype) * 1e-3, Xc.T @ Yc)
        return A.float(), (ym - xm @ A).float()

    A, b0 = ridge(Xs, Ys)
    m.probe_A.copy_(A)
    m.probe_b.copy_(b0)
    if not is_global and m.shared:
        A2, b2 = ridge(X2, Y2)
        m.probe_A2.copy_(A2)
        m.probe_b2.copy_(b2)


@torch.no_grad()
def probe_test_error(m, c, seed, n=2048):
    """Validity check: mean px error of the frozen linear probe on TRUE (not predicted) test latents, per entity."""
    g = torch.Generator(device=c.dev).manual_seed(seed + 2000)
    errs = []
    for _ in range(n // 128):
        ep = torch.randint(c.test_start, c.E, (128,), device=c.dev, generator=g)
        t = torch.randint(0, c.T, (128,), device=c.dev, generator=g)
        fr, po = c.frames[ep, t][:, None], c.pos[ep, t][:, None]
        z = m.encode(fr) if m.kind in ("lewmg", "cfg") else m.encode(fr, po)
        errs.append((m.positions(z[:, 0]).float() - po[:, 0].float()).norm(dim=-1).mean(0).cpu())
    return torch.stack(errs).mean(0).numpy()


@torch.no_grad()
def eval_cf(m, data_cond, cf, cfg, dev):
    """Counterfactual rollouts over the 300 held-out states x 8 plans."""
    te = data_cond.test_start
    ep = torch.as_tensor(cf["ep"] + te, device=dev)
    t = torch.as_tensor(cf["t"], device=dev)
    plans = torch.as_tensor(cf["plans"], device=dev)  # (S,8,H,2)
    types = torch.as_tensor(cf["types"], device=dev).long()
    S = len(ep)
    H = plans.shape[2]
    M_s = cfg["eval"]["M"] if getattr(m, "is_rf", False) else 1
    is_global = m.kind in ("lewmg", "cfg")
    mean = np.empty((S, 8, H, 7, 2), np.float32)
    samples = np.empty((S, 8, M_s, 7, 2), np.float32)
    bs = cfg["eval"]["batch"]
    for i in range(0, S, bs):
        ii = torch.arange(i, min(i + bs, S), device=dev)
        w = data_cond.window(ep[ii], t[ii] - 7, 8)
        w_act = data_cond.window(ep[ii], t[ii] - 2, 3)["act"] if is_global else None  # a_{t-2}..a_t; rollout_eval replaces a_t
        for j in range(8):
            with torch.autocast("cuda", dtype=torch.float16):
                if is_global:
                    p = m.rollout_eval(w["frames"], w["pos"], plans[ii, j], w_act)
                else:
                    p = m.rollout_eval(w["frames"], w["pos"], plans[ii, j], M=M_s, types=types[ii])
            p = p.float()
            mean[i : i + len(ii), j] = p.mean(1).cpu().numpy()
            samples[i : i + len(ii), j] = p[:, :, -1].cpu().numpy()
    return dict(mean=mean, samples=samples)


def probe_plans(pos_t, H, dev):
    """Approach / hold / retreat per entity: (B,3,7,H,2)."""
    d = pos_t[:, 1:] - pos_t[:, :1]
    u = d / d.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    u = torch.cat([torch.zeros_like(u[:, :1]), u], 1)  # the agent's own token gets the "hold" direction
    a = u[:, :, None].expand(-1, -1, H, -1)
    return torch.stack([a, torch.zeros_like(a), -a], 1)


@torch.no_grad()
def eval_reactivity(m, c, n_times=4, H=8, graded=False):
    dev = c.dev
    te = c.test_start if not graded else 0
    eps = torch.arange(te, c.E, device=dev)
    times = torch.linspace(12, c.T - H - 2, n_times, device=dev).long()
    rs, gs = [], []
    for t in times:
        tt = torch.full_like(eps, t)
        w = c.window(eps, tt - 7, 8)
        plans = probe_plans(w["pos"][:, -1], H, dev)
        rr, gg = [], []
        for i in range(0, len(eps), 128):
            with torch.autocast("cuda", dtype=torch.float16):
                r, g = m.reactivity(w["frames"][i : i + 128], w["pos"][i : i + 128], plans[i : i + 128])
            rr.append(r.float())
            gg.append(g.float())
        rs.append(torch.cat(rr))
        gs.append(torch.cat(gg))
    r = torch.stack(rs).mean(0).cpu().numpy()[:, 1:]
    g = torch.stack(gs).mean(0).cpu().numpy()[:, 1:]
    return r, g  # (n_ep, 6)


def eval_gradnorm(m, c, n_times=4, H=8, eps_fd=0.1):
    """Per-entity action sensitivity of the predicted token (finite difference of the first action, mean over h)."""
    dev = c.dev
    te = c.test_start
    eps = torch.arange(te, c.E, device=dev)
    times = torch.linspace(12, c.T - H - 2, n_times, device=dev).long()
    out = []
    with torch.no_grad():
        for t in times:
            tt = torch.full_like(eps, t)
            w = c.window(eps, tt - 7, 8)
            fut = c.window(eps, tt, H)["act"]
            s = []
            for ax in range(2):
                for sgn in (1.0, -1.0):
                    p = fut.clone()
                    p[:, 0, ax] = p[:, 0, ax] + sgn * eps_fd
                    with torch.autocast("cuda", dtype=torch.float16):
                        s.append(m.token_rollout_for_grad(w["frames"], w["pos"], p).float())
            dx = (s[0] - s[1]) / (2 * eps_fd)
            dy = (s[2] - s[3]) / (2 * eps_fd)
            out.append(((dx**2 + dy**2).sum(-1).sqrt()).mean(1))  # (n_ep,6)
    return torch.stack(out).mean(0).cpu().numpy()


@torch.no_grad()
def eval_leakage(m, c, n_times=4, H=8):
    """Inverse-model codes of each entity with the concurrent ego action (mixed test episodes)."""
    dev = c.dev
    te = c.test_start
    eps = torch.arange(te, c.E, device=dev)
    times = torch.linspace(12, c.T - 18, n_times, device=dev).long()
    Q, A = [], []
    for t in times:
        tt = torch.full_like(eps, t)
        w = c.window(eps, tt, 16)
        q = []
        for i in range(0, len(eps), 64):
            with torch.autocast("cuda", dtype=torch.float16):
                q.append(m.latent_codes(w["frames"][i : i + 64], w["pos"][i : i + 64], w["act"][i : i + 64]).float())
        Q.append(torch.cat(q))
        A.append(w["act"][:, 1:15])
    return torch.stack(Q).cpu().numpy(), torch.stack(A).cpu().numpy()  # (t,E,14,7,3), (t,E,14,2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cfg", required=True)
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--deadline", type=float, default=1e18)
    a = ap.parse_args()
    cfg = json.load(open(a.cfg))
    dev = f"cuda:{a.gpu}"
    torch.cuda.set_device(a.gpu)
    os.makedirs(os.path.join(a.out, "models"), exist_ok=True)
    os.makedirs(os.path.join(a.out, "runs"), exist_ok=True)
    cache = {}

    def get_cond(name):
        if name not in cache:
            for k in [k for k in cache if k not in ("mixed", name, "graded")]:
                cache.pop(k)
            torch.cuda.empty_cache()
            cache[name] = Cond(a.data, name, dev)
        return cache[name]

    log = lambda s: print(s, flush=True)
    for job in a.jobs.split(","):
        kind, cond_name, seed = job.split(":")
        seed = int(seed)
        tag = f"{kind}_{cond_name}_seed{seed}"
        out_npz = os.path.join(a.out, "runs", tag + ".npz")
        if os.path.exists(out_npz):
            log(f"[skip] {tag}")
            continue
        if time.time() > a.deadline:
            log(f"[deadline] skipping {tag}")
            continue
        t0 = time.time()
        c = get_cond(cond_name)
        m, train_sec = train(kind, c, seed, cfg, dev, log)
        fit_probes(m, c, cfg, seed)
        m.eval()
        # evaluation condition: sigma runs are scored on the common mixed test set (sigma = 0.3)
        ev_name = "mixed" if cond_name.startswith("mixed") else cond_name
        ev = get_cond(ev_name)
        cf = np.load(os.path.join(a.data, f"cf_{ev_name}.npz"))
        out = dict(train_sec=train_sec, params=M.param_count(m), probe_test_error=probe_test_error(m, c, seed))
        r = eval_cf(m, ev, cf, cfg, dev)
        out["cf_mean"], out["cf_samples"] = r["mean"], r["samples"]
        if kind in ("rf", "oracle", "rf_exo") and not m.shared:
            r_i, g_i = eval_reactivity(m, ev)
            out["r"], out["gamma"] = r_i, g_i
            gr = get_cond("graded")
            r_g, g_g = eval_reactivity(m, gr, graded=True)
            out["r_graded"], out["gamma_graded"] = r_g, g_g
            q, ac = eval_leakage(m, ev)
            out["leak_q"], out["leak_a"] = q[..., 1:, :], ac  # entity tokens 1..6 (agent removed)
        if kind == "cfa":
            out["gradnorm"] = eval_gradnorm(m, ev)
        np.savez_compressed(out_npz, **out)
        if seed == 0 or kind in ("rf",):
            torch.save(m.state_dict(), os.path.join(a.out, "models", tag + ".pt"))
        log(f"[done] {tag} train {train_sec/60:.1f} min total {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()
