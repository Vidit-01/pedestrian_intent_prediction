"""RF-JEPA pilot models (idea.md §3, pilot.md §2) on a shared ViT-Tiny/8 encoder with ground-truth entity masks.

Token models (entity tokens, multi-step rollout):
  lewm      action-conditioned predictor, no factorisation
  cf        CF-JEPA: controllable/uncontrollable split per token, inverse dynamics, gradient-reversal adversary
  cfa       CF-JEPA+a: action given to the uncontrollable branch, adversary removed (kill baseline)
  rf        RF-JEPA: per-entity latent actions (FSQ), response policy with reactivity gate
  rf_shared one pooled noncontrollable token instead of per-entity tokens
  rf_exo    response policy without ego conditioning (gamma = 0)
  oracle    RF-JEPA with the gate fixed from the true entity type
Global-latent models (published recipes, secondary G1 reference): lewmg, cfg.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

D = 192
N_ENT = 7  # agent + 6 entities
LEVELS = 4  # FSQ: 3 dims x 4 levels = 64 codes


# ------------------------------------------------------------------------------------------ SIGReg (LeWM recipe)
class SIGReg(nn.Module):
    def __init__(self, knots=17, num_proj=1024):
        super().__init__()
        self.num_proj = num_proj
        t = torch.linspace(0, 3, knots)
        dt = 3 / (knots - 1)
        w = torch.full((knots,), 2 * dt)
        w[[0, -1]] = dt
        win = torch.exp(-t.square() / 2.0)
        self.register_buffer("t", t)
        self.register_buffer("phi", win)
        self.register_buffer("weights", w * win)

    def forward(self, proj):  # proj (T, N, D)
        A = torch.randn(proj.size(-1), self.num_proj, device=proj.device)
        A = A / A.norm(p=2, dim=0)
        x_t = (proj.float() @ A).unsqueeze(-1) * self.t
        err = (x_t.cos().mean(-3) - self.phi).square() + x_t.sin().mean(-3).square()
        return ((err @ self.weights) * proj.size(-2)).mean()


class Block(nn.Module):
    def __init__(self, d, heads, mlp=4.0):
        super().__init__()
        self.n1 = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.n2 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, int(d * mlp)), nn.GELU(), nn.Linear(int(d * mlp), d))

    def forward(self, x, film=None):
        h = self.n1(x)
        if film is not None:
            g, b = film
            h = h * (1 + g) + b
        x = x + self.attn(h, h, h, need_weights=False)[0]
        h = self.n2(x)
        if film is not None:
            h = h * (1 + g) + b
        return x + self.mlp(h)


class Encoder(nn.Module):
    """ViT-Tiny, patch 8, 64x64 -> 64 patch tokens + CLS (d = 192)."""

    def __init__(self, depth=12, heads=3):
        super().__init__()
        self.patch = nn.Conv2d(3, D, 8, 8)
        self.pos = nn.Parameter(torch.zeros(1, 64, D))
        self.cls = nn.Parameter(torch.zeros(1, 1, D))
        nn.init.trunc_normal_(self.pos, std=0.02)
        nn.init.trunc_normal_(self.cls, std=0.02)
        self.blocks = nn.ModuleList([Block(D, heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(D)

    def forward(self, x):  # x (B,3,64,64) float in [-1,1]
        p = self.patch(x).flatten(2).transpose(1, 2) + self.pos
        t = torch.cat([self.cls.expand(len(p), -1, -1), p], 1)
        for b in self.blocks:
            t = b(t)
        t = self.norm(t)
        return t[:, 0], t[:, 1:]


# pixel grid for ground-truth masks (discs around true positions, pooled to the 8x8 patch grid)
def patch_masks(pos, r=4.0):
    """pos (...,N,2) in pixels -> per-entity patch weights (...,N,64) summing to 1."""
    dev = pos.device
    c = torch.arange(64, device=dev, dtype=torch.float32) + 0.5
    yy, xx = torch.meshgrid(c, c, indexing="ij")
    sh = pos.shape[:-1]
    px = pos.reshape(-1, 2)
    d = ((xx[None] - px[:, 0, None, None]) ** 2 + (yy[None] - px[:, 1, None, None]) ** 2).sqrt()
    a = (r + 0.5 - d).clamp(0, 1)
    m = F.avg_pool2d(a[:, None], 8, 8).flatten(1)
    m = m / m.sum(1, keepdim=True).clamp_min(1e-6)
    return m.reshape(*sh, 64)


class ActionEnc(nn.Module):
    def __init__(self, dp=64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2, dp), nn.GELU(), nn.Linear(dp, dp))

    def forward(self, a):
        return self.net(a)


class PlanEnc(nn.Module):
    """psi over a_{t:t+k} (1D-conv)."""

    def __init__(self, k=8, dp=64):
        super().__init__()
        self.conv = nn.Conv1d(2, 32, 3, padding=1)
        self.mlp = nn.Sequential(nn.Linear(32 * k, dp), nn.GELU(), nn.Linear(dp, dp))

    def forward(self, a):  # (B,k,2)
        return self.mlp(F.gelu(self.conv(a.transpose(1, 2))).flatten(1))


class Forward(nn.Module):
    """Transformer over tokens; each token FiLM'd by its own conditioning vector."""

    def __init__(self, dz, d, layers, heads, cdim, n_roles=3):
        super().__init__()
        self.inp = nn.Linear(2 * dz, d)
        self.role = nn.Embedding(n_roles, d)
        self.blocks = nn.ModuleList([Block(d, heads) for _ in range(layers)])
        self.films = nn.ModuleList([nn.Sequential(nn.Linear(cdim, 256), nn.GELU(), nn.Linear(256, 2 * d)) for _ in range(layers)]) if cdim else None
        if self.films is not None:
            for f in self.films:
                nn.init.zeros_(f[-1].weight)
                nn.init.zeros_(f[-1].bias)
        self.n = nn.LayerNorm(d)
        self.out = nn.Linear(d, dz)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, z, zp, roles, cond=None):  # z, zp (B,n,dz); roles (n); cond (B,n,cdim)
        x = self.inp(torch.cat([z, z - zp], -1)) + self.role(roles)[None]
        for i, blk in enumerate(self.blocks):
            film = self.films[i](cond).chunk(2, -1) if self.films is not None else None
            x = blk(x, film)
        return z + self.out(self.n(x))


class GradRev(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -g


def fsq(z):
    """FSQ, 3 dims x 4 levels -> (quantised vector in [-1,1]^3, code index in [0,64))."""
    h = (LEVELS - 1) / 2.0
    b = torch.tanh(z) * h
    lv = (b + h).round().clamp(0, LEVELS - 1)
    q = b + ((lv - h) - b).detach()
    idx = (lv * torch.tensor([1.0, 4.0, 16.0], device=z.device)).sum(-1).long()
    return q / h, idx


def code_vec(idx):
    """Code index -> quantised vector (sampling at test time)."""
    h = (LEVELS - 1) / 2.0
    a = idx % 4
    b = (idx // 4) % 4
    c = (idx // 16) % 4
    return (torch.stack([a, b, c], -1).float() - h) / h


class Policy(nn.Module):
    """pi(u | h, psi(a)) = (1 - gamma) pi_exo(u | h) + gamma pi_react(u | h, psi(a)); shared across entities."""

    def __init__(self, dz=D, d=128, layers=2, heads=4, k=8, dp=64, T=8):
        super().__init__()
        self.inp = nn.Linear(dz, d)
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        self.pos = nn.Parameter(torch.zeros(1, T + 4, d))
        nn.init.trunc_normal_(self.pos, std=0.02)
        self.blocks = nn.ModuleList([Block(d, heads) for _ in range(layers)])
        self.n = nn.LayerNorm(d)
        self.exo = nn.Linear(d, LEVELS**3)
        self.react = nn.Sequential(nn.Linear(d + dp, 256), nn.GELU(), nn.Linear(256, LEVELS**3))
        self.gate = nn.Sequential(nn.Linear(d, 64), nn.GELU(), nn.Linear(64, 1))
        self.plan = PlanEnc(k, dp)

    def history(self, hist, nb):  # hist (X,T,dz), nb (X,4,dz)
        x = self.inp(torch.cat([hist, nb], 1)) + self.pos
        x = torch.cat([self.cls.expand(len(x), -1, -1), x], 1)
        for b in self.blocks:
            x = b(x)
        return self.n(x[:, 0])

    def probs(self, h, plan, gamma=None):
        pe = self.exo(h).softmax(-1)
        pr = self.react(torch.cat([h, self.plan(plan)], -1)).softmax(-1)
        g = torch.sigmoid(self.gate(h)) if gamma is None else gamma
        return (1 - g) * pe + g * pr, g[..., 0], pe, pr


class TokenWM(nn.Module):
    def __init__(self, kind, H=8, T=8):
        super().__init__()
        self.kind, self.H, self.T = kind, H, T
        self.enc = Encoder()
        self.ent_proj = nn.Linear(D, D)
        self.loc_proj = nn.Linear(2, D)  # the mask's location is part of the ground-truth entity mask
        self.glob_proj = nn.Linear(D, D)
        self.act = ActionEnc(64)
        self.sigreg = SIGReg()
        self.is_rf = kind in ("rf", "rf_shared", "rf_exo", "oracle")
        self.shared = kind == "rf_shared"
        if self.shared:
            self.pool = nn.Linear(6 * D, D)
        self.n_tok = 3 if self.shared else N_ENT + 1  # [global, agent, entities...] or [global, agent, pooled]
        roles = [0, 1] + [2] * (self.n_tok - 2)
        self.register_buffer("roles", torch.tensor(roles))
        if self.is_rf:
            self.inverse = nn.Sequential(nn.Linear(3 * D + 64, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, 3))
            self.code = nn.Linear(3, 16)
            self.F = Forward(D, D, 4, 6, 80)
            self.policy = Policy(k=H, T=T)
        elif kind == "lewm":
            self.F = Forward(D, D, 4, 6, 64)
        else:  # cf, cfa
            self.Fc = Forward(128, 128, 4, 4, 64)
            self.Fu = Forward(64, 64, 2, 4, 64 if kind == "cfa" else 0)
            self.inv_c = nn.Sequential(nn.Linear(2 * 128, 256), nn.GELU(), nn.Linear(256, 2))
            if kind == "cf":
                self.adv_u = nn.Sequential(nn.Linear(2 * 64, 256), nn.GELU(), nn.Linear(256, 2))
        self.register_buffer("probe_A", torch.zeros(D, 2))
        self.register_buffer("probe_b", torch.zeros(2))
        if self.shared:
            self.register_buffer("probe_A2", torch.zeros(D, 12))
            self.register_buffer("probe_b2", torch.zeros(12))

    # -------------------------------------------------- encoding
    def encode(self, frames, pos):
        """frames (B,T,64,64,3) uint8; pos (B,T,7,2) -> tokens (B,T,n,D)."""
        B, T = frames.shape[:2]
        x = (frames.flatten(0, 1).permute(0, 3, 1, 2).float() / 127.5) - 1.0
        _, p = self.enc(x)  # (BT,64,D)
        m = patch_masks(pos.flatten(0, 1))  # (BT,7,64)
        ent = self.ent_proj(m @ p) + self.loc_proj((pos.flatten(0, 1).float() - 32.0) / 16.0)
        bg = (m.sum(1, keepdim=True) <= 0).float()  # patches covered by no entity
        bg = bg / bg.sum(-1, keepdim=True).clamp_min(1e-6)
        glob = self.glob_proj(bg @ p)
        if self.shared:
            ag, others = ent[:, :1], ent[:, 1:]
            pooled = self.pool(others.flatten(1))[:, None]
            z = torch.cat([glob, ag, pooled], 1)
        else:
            z = torch.cat([glob, ent], 1)
        return z.reshape(B, T, self.n_tok, D)

    # -------------------------------------------------- stepping
    def step_det(self, z, zp, a):
        ae = self.act(a)[:, None].expand(-1, self.n_tok, -1)
        if self.kind == "lewm":
            return self.F(z, zp, self.roles, ae)
        c, u = z[..., :128], z[..., 128:]
        cp, up = zp[..., :128], zp[..., 128:]
        cn = self.Fc(c, cp, self.roles, ae)
        un = self.Fu(u, up, self.roles, ae if self.kind == "cfa" else None)
        return torch.cat([cn, un], -1)

    def step_rf(self, z, zp, a, ucode):
        """ucode (B,n-1,3): quantised codes for entity tokens (global has none)."""
        ae = self.act(a)[:, None].expand(-1, self.n_tok, -1)
        ce = self.code(ucode)
        ce = torch.cat([torch.zeros_like(ce[:, :1]), ce], 1)
        return self.F(z, zp, self.roles, torch.cat([ce, ae], -1))

    # -------------------------------------------------- losses
    def loss(self, batch, step_frac=0.0):
        # the oldest frames only feed the stop-gradient policy history, so they are encoded without gradients
        with torch.no_grad():
            z_old = self.encode(batch["frames"][:, : self.T - 2], batch["pos"][:, : self.T - 2])
        z = torch.cat([z_old, self.encode(batch["frames"][:, self.T - 2 :], batch["pos"][:, self.T - 2 :])], 1)  # (B,16,n,D)
        a = batch["act"]
        B, L, n, _ = z.shape
        t0 = self.T - 1
        H = self.H
        target = z[:, t0 + 1 : t0 + 1 + H]
        logs = {}
        z_cur, z_prev = z[:, t0], z[:, t0 - 1]
        preds = []
        if self.is_rf:
            codes_q, codes_idx = [], []
            for j in range(t0, t0 + H):
                inp = torch.cat([z[:, j - 1, 1:], z[:, j, 1:], z[:, j + 1, 1:], self.act(a[:, j])[:, None].expand(-1, n - 1, -1)], -1)
                q, idx = fsq(self.inverse(inp))
                codes_q.append(q)
                codes_idx.append(idx)
            for h in range(H):
                nxt = self.step_rf(z_cur, z_prev, a[:, t0 + h], codes_q[h])
                preds.append(nxt)
                z_prev, z_cur = z_cur, nxt
        else:
            for h in range(H):
                nxt = self.step_det(z_cur, z_prev, a[:, t0 + h])
                preds.append(nxt)
                z_prev, z_cur = z_cur, nxt
        pred = torch.stack(preds, 1)
        L_fwd = (pred.float() - target.float()).pow(2).mean()  # mean over horizon, tokens and dims (LeWM's reduction)
        # SIGReg on the same footprint as LeWM's: 128 samples per time step, here on 4 random time steps
        ts = torch.randperm(L, device=z.device)[:4]
        toks = z[:, ts].transpose(0, 1).reshape(4, B * n, D).float()
        L_sig = self.sigreg(toks[:, torch.randperm(B * n, device=z.device)[:128]])
        loss = L_fwd + 0.09 * L_sig
        logs.update(fwd=L_fwd.detach(), sig=L_sig.detach())
        if self.is_rf:
            L_pol, L_gate = self.policy_loss(z, a, codes_idx, batch)
            loss = loss + L_pol + 0.01 * L_gate
            all_idx = torch.cat([c.flatten() for c in codes_idx])
            h = torch.bincount(all_idx, minlength=LEVELS**3).float()
            p = h / h.sum()
            logs.update(pol=L_pol.detach(), gate=L_gate.detach(), perplexity=torch.exp(-(p[p > 0] * p[p > 0].log()).sum()).detach())
        elif self.kind in ("cf", "cfa"):
            c, u = z[..., :128], z[..., 128:]
            ca = torch.cat([c[:, t0 : t0 + H].mean(2), c[:, t0 + 1 : t0 + H + 1].mean(2)], -1)
            L_inv = (self.inv_c(ca) - a[:, t0 : t0 + H]).pow(2).mean()
            loss = loss + 3.0 * L_inv
            logs["inv"] = L_inv.detach()
            if self.kind == "cf":
                ua = GradRev.apply(torch.cat([u[:, t0 : t0 + H], u[:, t0 + 1 : t0 + H + 1]], -1))
                pred_a = self.adv_u(ua)
                L_adv = (pred_a - a[:, t0 : t0 + H, None].expand(-1, -1, n, -1)).pow(2).mean()
                loss = loss + L_adv
                logs["adv"] = L_adv.detach()
        logs["loss"] = loss.detach()
        return loss, logs

    def nearest(self, pos_t):
        """pos_t (B,n_e,2): for each entity index, 3 nearest other entities (agent-aware indices 0..n_e-1)."""
        d = torch.cdist(pos_t, pos_t)
        d = d + torch.eye(d.shape[1], device=d.device) * 1e6
        k = min(3, d.shape[1] - 1)
        return d.topk(k, largest=False).indices

    def _gate_fixed(self, types_e, X, dev):
        """Fixed gate for the Oracle (true types) and RF-exoOnly (zero); None means the learned gate. Returns (X,1)."""
        if self.kind == "oracle":
            return (types_e.flatten() != 0).float()[:, None]
        if self.kind == "rf_exo":
            return torch.zeros(X, 1, device=dev)
        return None

    def policy_inputs(self, z, j, pos_ent, plan):
        """History and neighbour inputs at time j. plan: (B,>=1,2) starting at time j (padded to H) or (B,n_e,H,2).
        Neighbours = 3 nearest entities + the ego token (always available, otherwise followers can't see the agent)."""
        T, H = self.T, self.H
        B, _, n, _ = z.shape
        n_e = n - 1
        ent = z[:, :, 1:].detach()
        hist = ent[:, j - T + 1 : j + 1]  # (B,T,n_e,D)
        idx = self.nearest(pos_ent)  # (B,n_e,k)
        k = idx.shape[-1]
        cur = ent[:, j]
        nb = torch.gather(cur[:, None].expand(-1, n_e, -1, -1), 2, idx[..., None].expand(-1, -1, -1, D))  # (B,n_e,k,D)
        if k < 3:
            nb = torch.cat([nb, torch.zeros(B, n_e, 3 - k, D, device=nb.device, dtype=nb.dtype)], 2)
        nb = torch.cat([nb, cur[:, :1].expand(-1, n_e, -1)[:, :, None]], 2)
        if plan.ndim == 3:
            ka = plan[:, :H]
            if ka.shape[1] < H:
                ka = torch.cat([ka, ka[:, -1:].expand(-1, H - ka.shape[1], -1)], 1)
            plan = ka[:, None].expand(-1, n_e, -1, -1)
        return hist.transpose(1, 2).flatten(0, 1), nb.flatten(0, 1), plan.flatten(0, 1)

    def policy_loss(self, z, a, codes_idx, batch):
        t0, H = self.T - 1, self.H
        types_e = self._ent_types(batch)
        pols, gates = [], []
        for h in torch.randperm(H)[:3].tolist():  # 3 random anchors per batch
            j = t0 + h
            hist, nb, plan = self.policy_inputs(z, j, self._ent_pos(batch["pos"][:, j]), a[:, j:])
            hh = self.policy.history(hist, nb)
            p, g, _, _ = self.policy.probs(hh, plan, self._gate_fixed(types_e, len(hh), z.device))
            pols.append(F.nll_loss((p + 1e-8).log(), codes_idx[h].flatten().detach()))
            gates.append(g.abs().mean())
        return torch.stack(pols).mean(), torch.stack(gates).mean()

    def _ent_types(self, batch):
        ty = batch["types"]  # (B,6) entity types; agent = 0
        ag = torch.zeros_like(ty[:, :1])
        ty_all = torch.cat([ag, ty], 1)
        if self.shared:  # pooled token is "reactive" if any entity is; agent 0
            return torch.cat([ag, (ty != 0).any(1, keepdim=True).long()], 1)
        return ty_all

    def _ent_pos(self, pos_t):
        if self.shared:
            return torch.stack([pos_t[:, 0], pos_t[:, 1:].mean(1)], 1)
        return pos_t

    # -------------------------------------------------- evaluation
    def positions(self, z):
        """Tokens (...,n,D) -> entity positions (...,7,2) through the frozen linear probe."""
        if self.shared:
            ag = z[..., 1, :] @ self.probe_A + self.probe_b
            ot = z[..., 2, :] @ self.probe_A2 + self.probe_b2
            return torch.cat([ag[..., None, :], ot.reshape(*ot.shape[:-1], 6, 2)], -2)
        return z[..., 1:, :] @ self.probe_A + self.probe_b

    @torch.no_grad()
    def rollout_eval(self, frames, pos, plan, M=16, types=None):
        """Context frames (B,8,...), positions (B,8,7,2), plan (B,H,2) -> predicted positions (B,M,H,7,2).
        RF variants sample codes from the response policy; deterministic models return M = 1."""
        B = len(frames)
        z = self.encode(frames, pos)
        if not self.is_rf:
            z_cur, z_prev = z[:, -1], z[:, -2]
            out = []
            for h in range(self.H):
                nxt = self.step_det(z_cur, z_prev, plan[:, h])
                out.append(self.positions(nxt))
                z_prev, z_cur = z_cur, nxt
            return torch.stack(out, 1)[:, None]
        Z = z.repeat_interleave(M, 0)  # (BM,T,n,D)
        P = plan.repeat_interleave(M, 0)
        n = z.shape[2]
        te = None
        if types is not None:
            te = self._ent_types(dict(types=types)).repeat_interleave(M, 0)
        zs = [Z[:, i] for i in range(Z.shape[1])]
        out = []
        for h in range(self.H):
            hist = torch.stack(zs[-self.T :], 1)
            hx, nb, pl = self.policy_inputs(hist, self.T - 1, self._ent_pos(self.positions(zs[-1])), P[:, h:])
            hh = self.policy.history(hx, nb)
            p, _, _, _ = self.policy.probs(hh, pl, self._gate_fixed(te, len(hh), Z.device))
            u = torch.multinomial(p, 1)[:, 0]
            q = code_vec(u).reshape(len(Z), n - 1, 3)
            nxt = self.step_rf(zs[-1], zs[-2], P[:, h], q)
            zs.append(nxt)
            out.append(self.positions(nxt))
        return torch.stack(out, 1).reshape(B, M, self.H, 7, 2)

    @torch.no_grad()
    def reactivity(self, frames, pos, plans_by_entity):
        """Per-entity r_i (mean pairwise JS over probe plans) and gate gamma_i.
        frames (B,8,...), pos (B,8,7,2), plans_by_entity (B,3,7,H,2): approach/hold/retreat relative to entity i."""
        z = self.encode(frames, pos)
        B = len(z)
        n_e = z.shape[2] - 1
        pos_ent = self._ent_pos(pos[:, -1])
        ps = []
        for c in range(plans_by_entity.shape[1]):
            xhist, xnb, xplan = self.policy_inputs(z, self.T - 1, pos_ent, plans_by_entity[:, c])
            hh = self.policy.history(xhist, xnb)
            p, g, _, _ = self.policy.probs(hh, xplan)
            ps.append(p)
        p = torch.stack(ps, 1)  # (BN,3,64)
        js = []
        for a, b in ((0, 1), (0, 2), (1, 2)):
            m = (p[:, a] + p[:, b]) / 2
            js.append(0.5 * (p[:, a] * ((p[:, a] + 1e-9).log() - (m + 1e-9).log())).sum(-1) + 0.5 * (p[:, b] * ((p[:, b] + 1e-9).log() - (m + 1e-9).log())).sum(-1))
        r = torch.stack(js).mean(0).reshape(B, n_e)
        return r, g.reshape(B, n_e)

    @torch.no_grad()
    def latent_codes(self, frames, pos, act):
        """Inverse-model codes over the context: frames (B,L,...), act (B,L,2) -> indices (B,L-2,n-1)."""
        z = self.encode(frames, pos)
        qs = []
        for j in range(1, z.shape[1] - 1):
            inp = torch.cat([z[:, j - 1, 1:], z[:, j, 1:], z[:, j + 1, 1:], self.act(act[:, j])[:, None].expand(-1, z.shape[2] - 1, -1)], -1)
            q, _ = fsq(self.inverse(inp))
            qs.append(q)
        return torch.stack(qs, 1)  # (B,L-2,n-1,3)

    def token_rollout_for_grad(self, frames, pos, plan):
        """Deterministic per-entity predicted tokens over the horizon for an action-gradient score (cfa)."""
        z = self.encode(frames, pos)
        z_cur, z_prev = z[:, -1], z[:, -2]
        out = []
        for h in range(self.H):
            nxt = self.step_det(z_cur, z_prev, plan[:, h])
            out.append(nxt[:, 2:])
            z_prev, z_cur = z_cur, nxt
        return torch.stack(out, 1)  # (B,H,6,D)


class GlobalWM(nn.Module):
    """Published global-latent recipes (CLS -> projector; AdaLN-style predictor; 1-step training; history 3)."""

    def __init__(self, kind, H=8):
        super().__init__()
        self.kind, self.H = kind, H
        self.enc = Encoder()
        self.proj = nn.Sequential(nn.Linear(D, 1024), nn.GELU(), nn.Linear(1024, D))
        self.act = ActionEnc(64)
        self.sigreg = SIGReg()
        self.hist_pos = nn.Parameter(torch.zeros(1, 3, D))
        nn.init.trunc_normal_(self.hist_pos, std=0.02)
        if kind == "lewmg":
            self.pred = nn.ModuleList([Block(D, 6) for _ in range(4)])
            self.films = nn.ModuleList([nn.Sequential(nn.Linear(64, 256), nn.GELU(), nn.Linear(256, 2 * D)) for _ in range(4)])
            self.outp = nn.Linear(D, D)
        else:
            self.predc = nn.ModuleList([Block(128, 4) for _ in range(4)])
            self.filmsc = nn.ModuleList([nn.Sequential(nn.Linear(64, 256), nn.GELU(), nn.Linear(256, 2 * 128)) for _ in range(4)])
            self.outc = nn.Linear(128, 128)
            self.predu = nn.ModuleList([Block(64, 4) for _ in range(2)])
            self.outu = nn.Linear(64, 64)
            self.inv_c = nn.Sequential(nn.Linear(256, 256), nn.GELU(), nn.Linear(256, 2))
            self.adv_u = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 2))
            self.pos_c = nn.Parameter(torch.zeros(1, 3, 128))
            self.pos_u = nn.Parameter(torch.zeros(1, 3, 64))
        self.register_buffer("probe_A", torch.zeros(D, 14))
        self.register_buffer("probe_b", torch.zeros(14))

    def encode(self, frames):
        B, T = frames.shape[:2]
        x = (frames.flatten(0, 1).permute(0, 3, 1, 2).float() / 127.5) - 1.0
        c, _ = self.enc(x)
        return self.proj(c).reshape(B, T, D)

    def pstep(self, zh, ah):  # zh (B,3,D), ah (B,3,2) -> next latent (B,D)
        ae = self.act(ah)
        if self.kind == "lewmg":
            x = zh + self.hist_pos
            for blk, f in zip(self.pred, self.films):
                g, b = f(ae).chunk(2, -1)
                x = blk(x, (g, b))
            return zh[:, -1] + self.outp(x)[:, -1]
        c, u = zh[..., :128], zh[..., 128:]
        x = c + self.pos_c
        for blk, f in zip(self.predc, self.filmsc):
            g, b = f(ae).chunk(2, -1)
            x = blk(x, (g, b))
        y = u + self.pos_u
        for blk in self.predu:
            y = blk(y)
        return torch.cat([c[:, -1] + self.outc(x)[:, -1], u[:, -1] + self.outu(y)[:, -1]], -1)

    def loss(self, batch, step_frac=0.0):
        z = self.encode(batch["frames"])  # (B,4,D)
        a = batch["act"]
        pred = self.pstep(z[:, :3], a[:, :3])
        L_fwd = (pred.float() - z[:, 3].float()).pow(2).mean()
        L_sig = self.sigreg(z.transpose(0, 1).float())
        loss = L_fwd + 0.09 * L_sig
        logs = dict(fwd=L_fwd.detach(), sig=L_sig.detach())
        if self.kind == "cfg":
            c, u = z[..., :128], z[..., 128:]
            L_inv = (self.inv_c(torch.cat([c[:, 2], c[:, 3]], -1)) - a[:, 2]).pow(2).mean()
            L_adv = (self.adv_u(GradRev.apply(torch.cat([u[:, 2], u[:, 3]], -1))) - a[:, 2]).pow(2).mean()
            loss = loss + 3.0 * L_inv + L_adv
            logs.update(inv=L_inv.detach(), adv=L_adv.detach())
        logs["loss"] = loss.detach()
        return loss, logs

    def positions(self, z):
        return (z @ self.probe_A + self.probe_b).reshape(*z.shape[:-1], 7, 2)

    @torch.no_grad()
    def rollout_eval(self, frames, pos, plan, past_act, M=1, sample=False):
        z = self.encode(frames[:, -3:])
        hist = z
        ah = past_act[:, -3:].clone()  # actions aligned with the last three frames; the newest is replaced by the plan
        out = []
        for h in range(self.H):
            ah = torch.cat([ah[:, :-1], plan[:, h : h + 1]], 1)
            nxt = self.pstep(hist, ah)
            out.append(self.positions(nxt))
            hist = torch.cat([hist[:, 1:], nxt[:, None]], 1)
            ah = torch.cat([ah[:, 1:], plan[:, h : h + 1]], 1)
        return torch.stack(out, 1)[:, None]


def build(kind):
    return GlobalWM(kind) if kind in ("lewmg", "cfg") else TokenWM(kind)


def param_count(m):
    return sum(p.numel() for p in m.parameters())
