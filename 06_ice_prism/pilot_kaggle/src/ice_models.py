"""Compact ICE-PRISM pilot models (pilot.md §6) on the synthetic task. All neural models share one backbone.

M0 direct classifier | M1 event predictor, no vehicle conditioning | M2f action-conditioned, factual profile to the head |
M2a action-conditioned, all candidate distributions to the head | M3 explicit response signature |
M3s shuffled-contrast control | M4 M3 + paired response loss.
M2a and M3 have identical input size, so the same parameter count; M3 is a fixed linear transform of M2a's inputs.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ice_sim import K, N_STATES, REFERENCE, TRAIN_LEVELS

NOPLAN = {"M0", "M1"}


class ICEModel(nn.Module):
    def __init__(self, kind, hist_dim=11, d=64):
        super().__init__()
        self.kind, self.d = kind, d
        self.gru = nn.GRU(hist_dim, d, batch_first=True)
        self.prof = nn.Linear(3, 16)
        self.cell = nn.GRUCell(16 + 1 + N_STATES, d)  # step-wise: predicted pedestrian state re-enters each step
        self.event = nn.Linear(d, N_STATES)
        self.phys = nn.Linear(d, 1)
        n_cand = len(TRAIN_LEVELS)
        flat = K * N_STATES
        hin = {"M0": d, "M1": d + flat, "M2f": d + flat, "M2a": d + flat * (n_cand + 1), "M3": d + flat * (n_cand + 1), "M3s": d + flat * (n_cand + 1), "M4": d + flat * (n_cand + 1)}[kind]
        self.head = nn.Sequential(nn.Linear(hin, 64), nn.GELU(), nn.Linear(64, 64), nn.GELU(), nn.Linear(64, 1))

    def encode(self, h):
        return self.gru(h)[1][0]

    def roll(self, z0, prof):
        """prof (B,K,3) or None. Returns log-probs (B,K,S), probs and predicted curb-position changes (B,K)."""
        B = z0.shape[0]
        z, px, pe = z0, torch.zeros(B, 1, device=z0.device), torch.ones(B, N_STATES, device=z0.device) / N_STATES
        ps, xs = [], []
        for k in range(K):
            pin = torch.zeros(B, 16, device=z0.device) if prof is None or self.kind in NOPLAN else self.prof(prof[:, k])
            z = self.cell(torch.cat([pin, px, pe], -1), z)
            pe = F.softmax(self.event(z), -1)
            px = self.phys(z)
            ps.append(pe)
            xs.append(px)
        return torch.stack(ps, 1), torch.cat(xs, 1)

    def head_input(self, z0, prof_all, prof_fact, ref_override=None):
        B = z0.shape[0]
        Pf, xf = self.roll(z0, prof_fact)
        flatf = Pf.flatten(1)
        if self.kind == "M0":
            return z0, Pf, xf, None
        if self.kind in ("M1", "M2f"):
            return torch.cat([z0, flatf], 1), Pf, xf, None
        cand = torch.stack([self.roll(z0, prof_all[:, i])[0] for i in range(len(TRAIN_LEVELS))], 1)  # (B,A,K,S)
        if self.kind == "M2a":
            return torch.cat([z0, flatf, cand.flatten(1)], 1), Pf, xf, cand
        if self.kind == "M3s":  # contrast against a random reference: a structure control
            ri = ref_override if ref_override is not None else torch.randint(0, cand.shape[1], (B,), device=z0.device)
            pick = cand[torch.arange(B, device=z0.device), ri]
        else:
            pick = cand[:, 0]  # candidate 0 is the reference profile
        contrasts = cand[:, 1:] - pick[:, None]
        return torch.cat([z0, flatf, pick.flatten(1), contrasts.flatten(1)], 1), Pf, xf, cand

    def forward(self, h, prof_all, prof_fact):
        z0 = self.encode(h)
        hi, P, x, cand = self.head_input(z0, prof_all, prof_fact)
        return self.head(hi)[:, 0], P, x, cand


def nparams(m):
    return sum(p.numel() for p in m.parameters())


def losses(kind, y, P, x, S, dx, cand, stratum, obs_cand, obs_ok, lam):
    ev = -torch.log(torch.gather(P.clamp_min(1e-6), 2, S[..., None])[..., 0]).mean()
    ph = F.smooth_l1_loss(x, dx)
    ly = F.binary_cross_entropy_with_logits(y[0], y[1])
    total = (0.0 if kind == "M0" else ev) + ph + ly
    resp = torch.zeros(1, device=P.device)[0]
    if kind == "M4" and cand is not None:
        # paired response objective: predicted vs observed contrasts, per covariate stratum of the randomised trials
        vals = []
        for st in stratum.unique():
            pair_ok = obs_ok[st][1:] & obs_ok[st][0]  # (A-1): this contrast has enough randomised trials
            if not pair_ok.any():
                continue
            m = stratum == st
            pred = cand[m].mean(0)  # mean predicted distribution over the stratum's trials, (A,K,S)
            ob = obs_cand[st]
            err = ((pred[1:] - pred[:1]) - (ob[1:] - ob[:1])) ** 2  # (A-1,K,S)
            vals.append((err * pair_ok[:, None, None]).sum() / (pair_ok.sum() * K * N_STATES))
        if vals:
            resp = torch.stack(vals).mean()
            total = total + lam * resp
    return total, dict(event=float(ev.detach()), phys=float(ph.detach()), intent=float(ly.detach()), resp=float(resp.detach()))
