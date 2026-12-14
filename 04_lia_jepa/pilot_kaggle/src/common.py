"""Shared utilities for the LIA-JEPA pilot: config, seeding, AUROC, pedestrian-clustered bootstrap."""
import hashlib
import json
import os
import random

import numpy as np


def load_cfg(path):
    with open(path) as f:
        return json.load(f)


def save_json(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=_json_default)


def _json_default(o):
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read())
    return h.hexdigest()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def auroc(y, s):
    """Rank-based AUROC (Mann-Whitney) with tie handling. Returns nan if one class is absent."""
    y = np.asarray(y).astype(bool)
    s = np.asarray(s, dtype=np.float64)
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    ss = s[order]
    ranks = np.empty(len(s), dtype=np.float64)
    # average (1-based) ranks for ties
    _, idx_start, counts = np.unique(ss, return_index=True, return_counts=True)
    ranks[order] = np.repeat(idx_start + (counts + 1) / 2.0, counts)
    return float((ranks[y].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


class ClusterBootstrap:
    """Pedestrian-clustered bootstrap. `groups` gives the cluster id (pedestrian) of each row.

    Usage: cb = ClusterBootstrap(groups, n=2000, seed=0); dist = cb.run(lambda idx: stat(idx))
    """

    def __init__(self, groups, n=2000, seed=0):
        groups = np.asarray(groups)
        self.uniq, inv = np.unique(groups, return_inverse=True)
        order = np.argsort(inv, kind="mergesort")
        counts = np.bincount(inv, minlength=len(self.uniq))
        starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
        self.members = [order[s : s + c] for s, c in zip(starts, counts)]
        self.n = n
        self.rng = np.random.default_rng(seed)
        self.samples = [self.rng.integers(0, len(self.uniq), len(self.uniq)) for _ in range(n)]

    def indices(self, b):
        return np.concatenate([self.members[g] for g in self.samples[b]])

    def run(self, fn):
        out = np.empty(self.n)
        for b in range(self.n):
            try:
                out[b] = fn(self.indices(b))
            except Exception:
                out[b] = np.nan
        return out


def ci(dist, alpha=0.05):
    d = np.asarray(dist)
    d = d[np.isfinite(d)]
    if len(d) == 0:
        return (float("nan"), float("nan"))
    return (float(np.quantile(d, alpha / 2)), float(np.quantile(d, 1 - alpha / 2)))


def mean_auc_over_runs(y, score_list, idx=None):
    if idx is None:
        idx = np.arange(len(y))
    return float(np.nanmean([auroc(y[idx], s[idx]) for s in score_list]))
