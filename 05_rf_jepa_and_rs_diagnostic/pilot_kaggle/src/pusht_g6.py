"""G6 (pilot.md Day 6-7): PushT with LeWM's released dataset, CEM planner and success criterion.

Modes (python pusht_g6.py <mode> ...):
  prep   : decompress + resize a subset of the official dataset; build the official 50-episode evaluation set
  train  : train lewm / rf (one seed per process call, jobs comma-separated)
  eval   : evaluate a checkpoint (or the official LeWM weights) with the official protocol
Model definitions for LeWM are the official repository's (module.py / jepa.py, MIT licence), instantiated with its config.
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

IMG = 112
PATCH = 14
FRAMESKIP = 5
MEAN = torch.tensor([0.485, 0.456, 0.406])
STD = torch.tensor([0.229, 0.224, 0.225])


# ------------------------------------------------------------------------------------------ official LeWM architecture
def build_lewm(img_size):
    from functools import partial

    from transformers import ViTConfig, ViTModel

    import lewm_jepa as J
    import lewm_module as Mo

    enc = ViTModel(ViTConfig(hidden_size=192, num_hidden_layers=12, num_attention_heads=3, intermediate_size=768, image_size=img_size, patch_size=PATCH), add_pooling_layer=False)
    norm = partial(nn.BatchNorm1d)
    return J.JEPA(encoder=enc, predictor=Mo.ARPredictor(num_frames=3, input_dim=192, hidden_dim=192, output_dim=192, depth=6, heads=16, mlp_dim=2048, dim_head=64, dropout=0.1, emb_dropout=0.0),
                  action_encoder=Mo.Embedder(input_dim=10, emb_dim=192), projector=Mo.MLP(input_dim=192, output_dim=192, hidden_dim=2048, norm_fn=norm), pred_proj=Mo.MLP(input_dim=192, output_dim=192, hidden_dim=2048, norm_fn=norm))


def norm_img(x, dev):  # x (...,H,W,3) uint8 -> (...,3,H,W) ImageNet-normalised
    x = x.float() / 255.0
    x = (x - MEAN.to(dev)) / STD.to(dev)
    return x.movedim(-1, -3)


# ------------------------------------------------------------------------------------------ RF-JEPA on PushT
class RFPushT(nn.Module):
    """RF-JEPA (idea.md §3) with two entity tokens (agent, T-block) + the global token."""

    def __init__(self, T=3, H=4, act_dim=10):
        super().__init__()
        from transformers import ViTConfig, ViTModel

        import models as Mo

        self.T, self.H = T, H
        self.vit = ViTModel(ViTConfig(hidden_size=192, num_hidden_layers=12, num_attention_heads=3, intermediate_size=768, image_size=IMG, patch_size=PATCH), add_pooling_layer=False)
        self.ent_proj = nn.Linear(192, 192)
        self.loc_proj = nn.Linear(2, 192)  # the mask's location is part of the ground-truth entity mask
        self.glob_proj = nn.Linear(192, 192)
        self.act = nn.Sequential(nn.Linear(act_dim, 64), nn.GELU(), nn.Linear(64, 64))
        self.inverse = nn.Sequential(nn.Linear(3 * 192 + 64, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, 3))
        self.code = nn.Linear(3, 16)
        self.F = Mo.Forward(192, 192, 4, 6, 80)
        self.policy = Mo.Policy(k=H, T=T)
        self.policy.plan = nn.Sequential(nn.Flatten(1), nn.Linear(act_dim * H, 64), nn.GELU(), nn.Linear(64, 64))
        self.sigreg = Mo.SIGReg()
        self.fsq, self.code_vec = Mo.fsq, Mo.code_vec
        self.register_buffer("roles", torch.tensor([0, 1, 2]))

    def masks(self, pos, dev):
        """pos (X,2,2) in 512-px simulator coords (agent, block) -> patch weights (X,2,64) from discs (r 5 / 16 px at 112)."""
        c = torch.arange(IMG, device=dev, dtype=torch.float32) + 0.5
        yy, xx = torch.meshgrid(c, c, indexing="ij")
        p = pos * IMG / 512.0
        rs = torch.tensor([5.0, 16.0], device=dev)
        d = ((xx[None, None] - p[..., 0, None, None]) ** 2 + (yy[None, None] - p[..., 1, None, None]) ** 2).sqrt()
        a = (rs[None, :, None, None] + 0.5 - d).clamp(0, 1)
        m = F.avg_pool2d(a.flatten(0, 1)[:, None], PATCH, PATCH).flatten(1)
        m = m / m.sum(1, keepdim=True).clamp_min(1e-6)
        return m.reshape(len(pos), 2, 64)

    def encode(self, frames, pos):
        """frames (B,T,112,112,3) uint8; pos (B,T,2,2) -> tokens (B,T,3,192)."""
        B, T = frames.shape[:2]
        dev = frames.device
        out = self.vit(norm_img(frames.flatten(0, 1), dev)).last_hidden_state[:, 1:]
        m = self.masks(pos.flatten(0, 1), dev)
        ent = self.ent_proj(m @ out) + self.loc_proj(pos.flatten(0, 1).float() / 256.0 - 1.0)
        bg = (m.sum(1, keepdim=True) <= 0).float()
        bg = bg / bg.sum(-1, keepdim=True).clamp_min(1e-6)
        glob = self.glob_proj(bg @ out)
        return torch.cat([glob, ent], 1).reshape(B, T, 3, 192)

    def fstep(self, z, zp, a, q):
        ae = self.act(a)[:, None].expand(-1, 3, -1)
        ce = self.code(q)
        ce = torch.cat([torch.zeros_like(ce[:, :1]), ce], 1)
        return self.F(z, zp, self.roles, torch.cat([ce, ae], -1))

    def pol_h(self, hist, zcur):
        """hist (X,T,n_e,D); zcur (X,n_e,D) -> h (X*n_e, d)."""
        B, T, n_e, D = hist.shape
        other = torch.stack([zcur[:, 1], zcur[:, 0]], 1)
        nb = torch.cat([other[:, :, None], torch.zeros(B, n_e, 2, D, device=hist.device, dtype=hist.dtype), zcur[:, :1].expand(-1, n_e, -1)[:, :, None]], 2)
        return self.policy.history(hist.transpose(1, 2).flatten(0, 1), nb.flatten(0, 1))

    def loss(self, b):
        z = self.encode(b["frames"], b["pos"])  # (B,T+H,3,D)
        a = b["act"]  # (B,T+H,10) in normalised units
        B, L, n, D = z.shape
        t0, H = self.T - 1, self.H
        codes_q, codes_i = [], []
        for j in range(t0, t0 + H):
            inp = torch.cat([z[:, j - 1, 1:], z[:, j, 1:], z[:, j + 1, 1:], self.act(a[:, j])[:, None].expand(-1, n - 1, -1)], -1)
            q, idx = self.fsq(self.inverse(inp))
            codes_q.append(q)
            codes_i.append(idx)
        cur, prev = z[:, t0], z[:, t0 - 1]
        preds = []
        for h in range(H):
            nx = self.fstep(cur, prev, a[:, t0 + h], codes_q[h])
            preds.append(nx)
            prev, cur = cur, nx
        L_fwd = (torch.stack(preds, 1).float() - z[:, t0 + 1 : t0 + 1 + H].float()).pow(2).mean()
        L_sig = self.sigreg(z.transpose(0, 1).reshape(L, B * n, D).float()[:, torch.randperm(B * n, device=z.device)[:128]])
        # policy (stop-gradient inputs and codes)
        zs = z[:, :, 1:].detach()
        pols, gates = [], []
        for h in range(H):
            j = t0 + h
            hh = self.pol_h(zs[:, j - self.T + 1 : j + 1], zs[:, j])
            ka = a[:, j : j + H]
            if ka.shape[1] < H:
                ka = torch.cat([ka, ka[:, -1:].expand(-1, H - ka.shape[1], -1)], 1)
            plan = ka[:, None].expand(-1, 2, -1, -1).flatten(0, 1)
            p, g, _, _ = self.policy.probs(hh, plan)
            pols.append(F.nll_loss((p + 1e-8).log(), codes_i[h].flatten().detach()))
            gates.append(g.abs().mean())
        L_pol, L_g = torch.stack(pols).mean(), torch.stack(gates).mean()
        return L_fwd + 0.09 * L_sig + L_pol + 0.01 * L_g, dict(fwd=L_fwd.detach(), sig=L_sig.detach(), pol=L_pol.detach(), gate=L_g.detach())

    @torch.no_grad()
    def init_tokens(self, frame, pos):
        z = self.encode(frame[:, None], pos[:, None])
        return z.repeat(1, self.T, 1, 1)  # history padded with the current frame

    @torch.no_grad()
    def rollout_cost(self, zhist0, zgoal, cand):
        """zhist0 (S,T,3,D), zgoal (S,3,D), cand (S,H_plan,10) -> cost (S,): last-step MSE (LeWM's criterion, over tokens)."""
        hist = [zhist0[:, i] for i in range(self.T)]
        S, Hp = cand.shape[0], cand.shape[1]
        for h in range(Hp):
            ka = cand[:, h : h + self.H]
            if ka.shape[1] < self.H:
                ka = torch.cat([ka, ka[:, -1:].expand(-1, self.H - ka.shape[1], -1)], 1)
            ent = torch.stack([x[:, 1:] for x in hist[-self.T :]], 1)
            hh = self.pol_h(ent, hist[-1][:, 1:])
            plan = ka[:, None].expand(-1, 2, -1, -1).flatten(0, 1)
            p, _, _, _ = self.policy.probs(hh, plan)
            q = self.code_vec(torch.multinomial(p, 1)[:, 0]).reshape(S, 2, 3)
            hist.append(self.fstep(hist[-1], hist[-2], cand[:, h], q))
        return ((hist[-1] - zgoal) ** 2).sum((-1, -2))

    @torch.no_grad()
    def reactivity_scores(self, b):
        """r_i (JS over three probe plans) for agent and T-block tokens, and the forward error without latent actions."""
        z = self.encode(b["frames"], b["pos"]).detach()
        ent = z[:, :, 1:]
        t0, H = self.T - 1, self.H
        hh = self.pol_h(ent[:, t0 - self.T + 1 : t0 + 1], ent[:, t0])
        plans = [torch.zeros_like(b["act"][:, : H]) for _ in range(3)]
        plans[0] = torch.randn_like(plans[0])
        plans[2] = -plans[0]
        ps = [self.policy.probs(hh, p[:, None].expand(-1, 2, -1, -1).flatten(0, 1))[0] for p in plans]
        js = []
        for x, y in ((0, 1), (0, 2), (1, 2)):
            m = (ps[x] + ps[y]) / 2
            js.append(0.5 * (ps[x] * ((ps[x] + 1e-9).log() - (m + 1e-9).log())).sum(-1) + 0.5 * (ps[y] * ((ps[y] + 1e-9).log() - (m + 1e-9).log())).sum(-1))
        r = torch.stack(js).mean(0).reshape(len(z), 2).mean(0)
        a = b["act"]
        inp = torch.cat([z[:, t0 - 1, 1:], z[:, t0, 1:], z[:, t0 + 1, 1:], self.act(a[:, t0])[:, None].expand(-1, 2, -1)], -1)
        q, _ = self.fsq(self.inverse(inp))
        with_u = self.fstep(z[:, t0], z[:, t0 - 1], a[:, t0], q)
        no_u = self.fstep(z[:, t0], z[:, t0 - 1], a[:, t0], torch.zeros_like(q))
        tgt = z[:, t0 + 1]
        e_u = ((with_u - tgt) ** 2).mean((0, 2))
        e_0 = ((no_u - tgt) ** 2).mean((0, 2))
        return dict(r_agent=float(r[0]), r_block=float(r[1]), err_with_code_block=float(e_u[2]), err_no_code_block=float(e_0[2]), err_with_code_agent=float(e_u[1]), err_no_code_agent=float(e_0[1]))


# ------------------------------------------------------------------------------------------ data
def _resize_range(args):
    import cv2
    import h5py
    import hdf5plugin  # noqa: F401  (registers the compression filter of the official dataset)

    h5path, offsets, lens, ids, out, n_total = args
    f = h5py.File(h5path, "r")
    mm = np.memmap(out, dtype=np.uint8, mode="r+", shape=(n_total, IMG, IMG, 3))
    for i, o, l in ids:
        arr = f["pixels"][o : o + l]
        mm[i : i + l] = np.stack([cv2.resize(x, (IMG, IMG), interpolation=cv2.INTER_AREA) for x in arr])
    mm.flush()
    return len(ids)


def prep(a, cfg):
    import h5py
    import hdf5plugin  # noqa: F401
    from multiprocessing import get_context

    t0 = time.time()
    f = h5py.File(a.h5, "r")
    off, lens = f["ep_offset"][:], f["ep_len"][:]
    act, st = f["action"][:], f["state"][:]
    os.makedirs(a.work, exist_ok=True)
    keep = np.sort(np.random.default_rng(0).choice(len(off), cfg["n_episodes"], replace=False))
    n_total = int(lens[keep].sum())
    new_off = np.r_[0, np.cumsum(lens[keep])[:-1]]
    fp = os.path.join(a.work, "frames.dat")
    np.memmap(fp, dtype=np.uint8, mode="w+", shape=(n_total, IMG, IMG, 3)).flush()
    ids = [(int(new_off[i]), int(off[e]), int(lens[e])) for i, e in enumerate(keep)]
    chunks = [ids[i :: 4] for i in range(4)]
    with get_context("spawn").Pool(4) as p:
        print("resized", p.map(_resize_range, [(a.h5, off, lens, c, fp, n_total) for c in chunks]), flush=True)
    src_idx = np.concatenate([np.arange(o, o + l) for o, l in zip(off[keep], lens[keep])])
    good = ~np.isnan(act).any(1)
    amean, astd = act[good].mean(0), act[good].std(0)
    np.savez(os.path.join(a.work, "meta.npz"), act=act[src_idx], state=st[src_idx], ep_off=new_off, ep_len=lens[keep], n_total=n_total, amean=amean, astd=astd)
    # official eval set: seed 42, goal offset 25, eval budget 50 (LeWM eval.py / config/eval/pusht.yaml)
    ei, si = f["episode_idx"][:], f["step_idx"][:]
    max_start = lens - cfg["goal_offset"] - 1
    valid = np.nonzero(si <= max_start[ei])[0]
    chosen = np.sort(valid[np.random.default_rng(42).choice(len(valid) - 1, size=cfg["n_eval"], replace=False)])
    goal_idx = chosen + cfg["goal_offset"]
    np.savez(os.path.join(a.work, "eval_set.npz"), start_state=st[chosen], goal_state=st[goal_idx],
             goal_pixels=np.stack([f["pixels"][int(g)] for g in goal_idx]), ep=ei[chosen], step=si[chosen])
    print(f"prep: {cfg['n_episodes']} episodes, {n_total} frames, {(time.time()-t0)/60:.1f} min", flush=True)


class Data:
    def __init__(self, work, seed):
        m = np.load(os.path.join(work, "meta.npz"))
        self.n = int(m["n_total"])
        self.frames = np.memmap(os.path.join(work, "frames.dat"), dtype=np.uint8, mode="r", shape=(self.n, IMG, IMG, 3))
        self.act = np.nan_to_num(m["act"], nan=0.0)
        self.amean, self.astd = m["amean"], m["astd"]
        self.act = (self.act - self.amean) / self.astd
        self.state = m["state"]
        self.off, self.len = m["ep_off"], m["ep_len"]
        self.rng = np.random.default_rng(seed)

    def batch(self, B, L, dev):
        """Windows of L frames at frameskip 5; actions are the 5 raw actions between consecutive frames (10-d, normalised)."""
        need = (L - 1) * FRAMESKIP + 1
        eps = self.rng.choice(len(self.off), B, p=self.len / self.len.sum())
        t = (self.rng.random(B) * np.maximum(self.len[eps] - need - FRAMESKIP + 1, 1)).astype(np.int64)
        base = self.off[eps] + t
        idx = base[:, None] + FRAMESKIP * np.arange(L)[None]
        fr = np.stack([self.frames[i] for i in idx])
        ai = idx[..., None] + np.arange(FRAMESKIP)
        act = self.act[ai].reshape(B, L, FRAMESKIP * 2)
        pos = np.stack([self.state[idx][..., :2], self.state[idx][..., 2:4]], 2)  # (B,L,2,2): agent, block
        return dict(frames=torch.from_numpy(fr).to(dev), act=torch.from_numpy(act).float().to(dev), pos=torch.from_numpy(pos).float().to(dev))


def lr_at(s, total, base, warm=500):
    return base * (s + 1) / warm if s < warm else base * 0.5 * (1 + math.cos(math.pi * (s - warm) / max(total - warm, 1)))


# ------------------------------------------------------------------------------------------ training
def train_one(kind, seed, a, cfg):
    dev = f"cuda:{a.gpu}"
    torch.manual_seed(seed)
    D = Data(a.work, seed)
    steps = cfg["steps"]
    if kind == "lewm":
        m = build_lewm(IMG).to(dev)
        sig = None
        import lewm_module as Mo

        sig = Mo.SIGReg(knots=17, num_proj=1024).to(dev)
        B, L = 128, 4
    else:
        m = RFPushT().to(dev)
        B, L = 64, 7
    params = [p for p in m.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=1e-3)
    scaler = torch.amp.GradScaler("cuda")
    t0 = time.time()
    agg = {}
    log_every = max(1, steps // 10)
    for s in range(steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(s, steps, cfg["lr"])
        b = D.batch(B, L, dev)
        m.train()
        with torch.autocast("cuda", dtype=torch.float16):
            if kind == "lewm":
                out = m.encode(dict(pixels=norm_img(b["frames"], dev).float(), action=b["act"]))
                emb, ae = out["emb"], out["act_emb"]
                pred = m.predict(emb[:, :3], ae[:, :3])
                L_p = (pred - emb[:, 1:]).pow(2).mean()
                L_s = sig(emb.transpose(0, 1))
                loss = L_p + 0.09 * L_s
                logs = dict(fwd=L_p.detach(), sig=L_s.detach())
            else:
                loss, logs = m.loss(b)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        scaler.step(opt)
        scaler.update()
        for k, v in logs.items():
            agg[k] = agg.get(k, 0.0) + float(v)
        if (s + 1) % log_every == 0:
            print(f"[{kind}/{seed}] {s+1}/{steps} " + " ".join(f"{k}={v/log_every:.3f}" for k, v in agg.items()) + f" | {(time.time()-t0)/60:.1f} min", flush=True)
            agg = {}
    extra = {}
    m.eval()
    if kind == "rf":
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            b = D.batch(512, 7, dev)
            extra = m.reactivity_scores(b)
    torch.save(dict(state=m.state_dict(), extra=extra, train_sec=time.time() - t0, steps=steps), os.path.join(a.out, f"g6_{kind}_seed{seed}.pt"))
    return time.time() - t0


# ------------------------------------------------------------------------------------------ evaluation (LeWM protocol)
def plan_cem(cost_fn, A, n_samples, n_iter, topk, horizon, dev, g):
    """CEM over (horizon, A) normalised actions, identical to stable-worldmodel's CEMSolver (var_scale 1)."""
    mean = torch.zeros(horizon, A, device=dev)
    var = torch.ones(horizon, A, device=dev)
    for _ in range(n_iter):
        c = torch.randn(n_samples, horizon, A, generator=g, device=dev) * var + mean
        c[0] = mean
        cost = cost_fn(c)
        e = c[torch.topk(cost, topk, largest=False).indices]
        mean = e.mean(0)
        var = e.std(0, correction=0)
    return mean


def evaluate(kind, ckpt, a, cfg):
    """50 episodes, goal offset 25, budget 50, horizon 5 blocks of 5, replan every 5 blocks."""
    import cv2
    import gymnasium as gym
    import stable_worldmodel  # noqa: F401  (registers swm/PushT-v1)

    dev = f"cuda:{a.gpu}"
    E = np.load(os.path.join(a.work, "eval_set.npz"))
    m_ = np.load(os.path.join(a.work, "meta.npz"))
    amean, astd = m_["amean"], m_["astd"]
    env = gym.make("swm/PushT-v1").unwrapped
    n_eval = len(E["start_state"])
    img = 224 if kind == "official" else IMG
    if kind == "rf":
        model = RFPushT().to(dev)
        ck = torch.load(ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["state"])
    else:
        model = build_lewm(img).to(dev)
        if kind == "official":
            sd = torch.load(ckpt, map_location="cpu", weights_only=True)
            model.load_state_dict(sd, strict=True)  # a partial load would silently evaluate a random encoder
            print("official weights loaded strictly", flush=True)
        else:
            ck = torch.load(ckpt, map_location="cpu", weights_only=False)
            model.load_state_dict(ck["state"])
    model.eval()
    g = torch.Generator(device=dev).manual_seed(cfg["seed"])
    H_plan = cfg["horizon"]

    def preprocess(frame):
        return torch.from_numpy(cv2.resize(frame, (img, img), interpolation=cv2.INTER_AREA) if img != 224 else frame.copy()).to(dev)

    succ, plan_t = [], []
    for i in range(n_eval):
        env.reset(seed=int(E["ep"][i]))
        env._set_state(E["start_state"][i])
        env._set_goal_state(E["goal_state"][i])
        goal = preprocess(E["goal_pixels"][i])
        success = False
        steps = 0
        while steps < cfg["eval_budget"] and not success:
            obs_frame = preprocess(env.render())
            state = env._get_obs()
            t0 = time.time()
            with torch.autocast("cuda", dtype=torch.float16):
                if kind == "rf":
                    st = torch.tensor(state, device=dev, dtype=torch.float32)[None]
                    pos = torch.stack([st[:, :2], st[:, 2:4]], 1)
                    gs = torch.tensor(E["goal_state"][i], device=dev, dtype=torch.float32)[None]
                    gp = torch.stack([gs[:, :2], gs[:, 2:4]], 1)
                    hist0 = model.init_tokens(obs_frame[None], pos)
                    zg = model.encode(goal[None, None], gp[:, None])[:, 0]
                    cost_fn = lambda c: model.rollout_cost(hist0.expand(len(c), -1, -1, -1), zg.expand(len(c), -1, -1), c)
                else:
                    out = model.encode(dict(pixels=norm_img(obs_frame[None, None], dev).float()))
                    z0 = out["emb"]
                    zg = model.encode(dict(pixels=norm_img(goal[None, None], dev).float()))["emb"]

                    def cost_fn(c):
                        S = len(c)
                        emb = z0.expand(S, -1, -1).clone()
                        for t in range(c.shape[1]):
                            ae = model.action_encoder(c[:, : t + 1])
                            p = model.predict(emb[:, -3:], ae[:, -3:])[:, -1:]
                            emb = torch.cat([emb, p], 1)
                        return ((emb[:, -1] - zg[:, 0]) ** 2).sum(-1)

                with torch.no_grad():
                    plan = plan_cem(cost_fn, 10, cfg["cem_samples"], cfg["cem_iters"], cfg["cem_topk"], H_plan, dev, g)
            plan_t.append(time.time() - t0)
            acts = plan.float().cpu().numpy() * np.r_[astd, astd, astd, astd, astd] + np.r_[amean, amean, amean, amean, amean]
            for blk in range(min(cfg["receding"], H_plan)):
                for k in range(FRAMESKIP):
                    if steps >= cfg["eval_budget"] or success:
                        break
                    o, r, term, trunc, info = env.step(np.clip(acts[blk, 2 * k : 2 * k + 2], -1, 1))
                    steps += 1
                    success = success or bool(term)
        succ.append(success)
        if (i + 1) % 10 == 0:
            print(f"[eval {kind} {os.path.basename(ckpt)}] {i+1}/{n_eval} success so far {np.mean(succ)*100:.1f}%", flush=True)
    return dict(success=np.array(succ), plan_sec_per_step=float(np.mean(plan_t)), params=int(sum(p.numel() for p in model.parameters())))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode")
    ap.add_argument("--h5")
    ap.add_argument("--work", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cfg", required=True)
    ap.add_argument("--jobs", default="")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--ckpt", default="")
    a = ap.parse_args()
    cfg = json.load(open(a.cfg))
    os.makedirs(a.out, exist_ok=True)
    torch.cuda.set_device(a.gpu) if torch.cuda.is_available() else None
    if a.mode == "prep":
        prep(a, cfg)
    elif a.mode == "train":
        for j in a.jobs.split(","):
            kind, seed = j.split(":")
            s = train_one(kind, int(seed), a, cfg)
            print(f"[done] {j} {s/60:.1f} min", flush=True)
    elif a.mode == "eval":
        for j in a.jobs.split(","):
            kind, ck = j.split("=")
            r = evaluate(kind, ck, a, cfg)
            name = os.path.basename(ck).replace(".pt", "")
            np.savez(os.path.join(a.out, f"eval_{kind}_{name}.npz"), **r)
            print(f"[done] eval {kind} {name}: {r['success'].mean()*100:.1f}% ({r['plan_sec_per_step']:.2f} s/plan)", flush=True)


if __name__ == "__main__":
    main()
