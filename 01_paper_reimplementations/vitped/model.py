"""VIT-Ped reimplementation.   Elkammar, Gamaleldin, Elias, "VIT-Ped: Visionary Intention Transformer for Pedestrian Behavior Analysis",
arXiv 2601.01989 (Jan 2026).  No code is released; written from the paper text, Figure 1 and Tables 1-2.

SPECIFIED BY THE PAPER (and implemented as such)
  * Non-visual data (bbox, centre, pose, ego speed) are concatenated along the last dim, sinusoidal positional encoding (Vaswani eq. 1) is added,
    and the result goes through a *vanilla transformer encoder* with N layers: multi-head attention -> Add & Norm -> FNN -> Add & Norm (post-norm,
    Figure 1, top branch). "Ours 6" = bounding boxes only, 2 layers, 4 heads.
  * Visual data: tubelet embedding (ViViT) + positional encoding, then a ViViT per visual input type (local surround, global context ...). Transformer
    block of the ViViT: Layer Norm -> MH Attention -> add -> Layer Norm -> FNN -> add (pre-norm, Figure 1, bottom branch).
    "Ours 4" = Factorised-Encoder ViViT for local surround and global context + vanilla transformer for (bbox, pose, centre), fused with Global Average Pooling.
  * Branch outputs are fused (concatenation), passed through an FNN and a sigmoid (Figure 1; "Several ways of fusing ... concatenating the outputs ...
    then feeding the result to a feed forward neural network or to a Global Average Pooling layer").
  * Loss: binary cross-entropy with class weights (eq. 3). Images divided by 255. Speed = the 5 JAAD categories.

NOT SPECIFIED BY THE PAPER (choices of this reimplementation; every one is a guess, see docs/VITPED.md)
  * widths: the non-visual transformer works directly on the raw feature dimension (no embedding layer is described); heads 4 (from Ours 6), key_dim 32,
    FNN width 128, dropout 0.1, N = 2 layers for every variant (only Ours 6 is specified: 2 layers / 4 heads);
  * ViViT: tubelet (2, 16, 16) on 112 x 112 frames (16 frames), dim 128, 4 heads, 4 spatial + 2 temporal layers, FNN width 4 x dim, learned
    positional embeddings, class tokens as in ViViT, GAP over the temporal tokens; local surround / global context use separate ViViTs;
  * fusion FNN: Linear(64) + ReLU (+ dropout) then Linear(1); the sigmoid is folded into the BCE-with-logits loss;
  * the composition of "Ours 1" and "Ours 3" (the paper does not describe them): Ours 3 is approximated by Ours 4 with the paper's large-model recipe.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def sinusoidal_pe(length, d):
    """Vaswani et al. positional encoding for any d (odd d: the last cos column is dropped)."""
    pos = torch.arange(length, dtype=torch.float32)[:, None]
    i = torch.arange(d, dtype=torch.float32)[None, :]
    angle = pos / torch.pow(10000.0, 2 * torch.floor(i / 2) / d)
    pe = torch.where(i % 2 == 0, torch.sin(angle), torch.cos(angle))
    return pe[None]


class KerasMHA(nn.Module):
    """Multi-head attention with an explicit per-head size `key_dim` (Keras-style), so the model dimension need not be divisible by the heads
    (the paper applies the encoder directly to the concatenated raw features, e.g. 43-dimensional)."""

    def __init__(self, d_model, heads, key_dim, dropout=0.0):
        super().__init__()
        self.h, self.kd = heads, key_dim
        self.q, self.k, self.v = (nn.Linear(d_model, heads * key_dim) for _ in range(3))
        self.out = nn.Linear(heads * key_dim, d_model)
        self.drop = dropout

    def forward(self, x):
        B, N, _ = x.shape
        q, k, v = (f(x).view(B, N, self.h, self.kd).transpose(1, 2) for f in (self.q, self.k, self.v))
        o = F.scaled_dot_product_attention(q, k, v, dropout_p=self.drop if self.training else 0.0)
        return self.out(o.transpose(1, 2).reshape(B, N, self.h * self.kd))


class PostLNEncoderLayer(nn.Module):
    """Figure 1 (top): MH Attention -> Add & Norm -> FNN -> Add & Norm."""

    def __init__(self, d, heads, key_dim, ff, dropout):
        super().__init__()
        self.attn, self.n1, self.n2 = KerasMHA(d, heads, key_dim, dropout), nn.LayerNorm(d, eps=1e-6), nn.LayerNorm(d, eps=1e-6)
        self.ff = nn.Sequential(nn.Linear(d, ff), nn.ReLU(), nn.Dropout(dropout), nn.Linear(ff, d))
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        x = self.n1(x + self.drop(self.attn(x)))
        return self.n2(x + self.drop(self.ff(x)))


class NonVisualTransformer(nn.Module):
    def __init__(self, d_in, layers=2, heads=4, key_dim=32, ff=128, dropout=0.1, length=15):
        super().__init__()
        self.register_buffer('pe', sinusoidal_pe(length, d_in))
        self.layers = nn.ModuleList([PostLNEncoderLayer(d_in, heads, key_dim, ff, dropout) for _ in range(layers)])
        self.d_out = d_in

    def forward(self, x):                      # [B, T, F] -> [B, T, F]
        x = x + self.pe[:, :x.shape[1]]
        for l in self.layers:
            x = l(x)
        return x


class PreLNBlock(nn.Module):
    """Figure 1 (bottom): Layer Norm -> MH Attention -> add -> Layer Norm -> FNN -> add."""

    def __init__(self, d, heads, ff, dropout):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(d, eps=1e-6), nn.LayerNorm(d, eps=1e-6)
        self.attn = KerasMHA(d, heads, d // heads, dropout)
        self.ff = nn.Sequential(nn.Linear(d, ff), nn.GELU(), nn.Dropout(dropout), nn.Linear(ff, d), nn.Dropout(dropout))

    def forward(self, x):
        x = x + self.attn(self.n1(x))
        return x + self.ff(self.n2(x))


class ViViT(nn.Module):
    """Video Vision Transformer (Arnab et al. 2021) on [B, T, 3, S, S] images in [0, 1].
    arch='factorised': Model 2 (Factorised Encoder): a spatial transformer over the patch tokens of every tubelet time-slice, its class tokens go through a
    temporal transformer. arch='spatiotemporal': Model 1, attention over all tubelet tokens. Output: GAP over the final tokens -> [B, dim]."""

    def __init__(self, size=112, frames=16, tubelet=(2, 16, 16), dim=128, heads=4, spatial_layers=4, temporal_layers=2, dropout=0.1,
                 arch='factorised'):
        super().__init__()
        self.arch, self.dim = arch, dim
        self.embed = nn.Conv3d(3, dim, kernel_size=tubelet, stride=tubelet)          # tubelet embedding
        self.nt, self.np = frames // tubelet[0], (size // tubelet[1]) * (size // tubelet[2])
        ff = 4 * dim
        if arch == 'factorised':
            self.cls_s = nn.Parameter(torch.zeros(1, 1, dim))
            self.pos_s = nn.Parameter(torch.zeros(1, 1 + self.np, dim))
            self.spatial = nn.Sequential(*[PreLNBlock(dim, heads, ff, dropout) for _ in range(spatial_layers)])
            self.cls_t = nn.Parameter(torch.zeros(1, 1, dim))
            self.pos_t = nn.Parameter(torch.zeros(1, 1 + self.nt, dim))
            self.temporal = nn.Sequential(*[PreLNBlock(dim, heads, ff, dropout) for _ in range(temporal_layers)])
            nn.init.trunc_normal_(self.cls_s, std=0.02), nn.init.trunc_normal_(self.pos_s, std=0.02)
            nn.init.trunc_normal_(self.cls_t, std=0.02), nn.init.trunc_normal_(self.pos_t, std=0.02)
        else:
            self.cls_s = nn.Parameter(torch.zeros(1, 1, dim))
            self.pos_s = nn.Parameter(torch.zeros(1, 1 + self.nt * self.np, dim))
            self.spatial = nn.Sequential(*[PreLNBlock(dim, heads, ff, dropout) for _ in range(spatial_layers + temporal_layers)])
            nn.init.trunc_normal_(self.cls_s, std=0.02), nn.init.trunc_normal_(self.pos_s, std=0.02)
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        B = x.shape[0]
        tok = self.embed(x.transpose(1, 2))                                           # [B, dim, nt, h, w]
        tok = tok.flatten(3).permute(0, 2, 3, 1)                                       # [B, nt, np, dim]
        if self.arch == 'factorised':
            tok = tok.reshape(B * self.nt, self.np, self.dim)
            tok = torch.cat([self.cls_s.expand(B * self.nt, -1, -1), tok], 1) + self.pos_s
            tok = self.spatial(self.drop(tok))[:, 0].view(B, self.nt, self.dim)        # class token of every time-slice
            tok = torch.cat([self.cls_t.expand(B, -1, -1), tok], 1) + self.pos_t
            tok = self.temporal(tok)
            return self.norm(tok[:, 1:]).mean(1)                                       # GAP over the temporal tokens
        tok = tok.reshape(B, self.nt * self.np, self.dim)
        tok = torch.cat([self.cls_s.expand(B, -1, -1), tok], 1) + self.pos_s
        tok = self.spatial(self.drop(tok))
        return self.norm(tok).mean(1)


# feature blocks of the non-visual vector (data.py builds them in this order): bbox 4, centre 2, pose 36, speed 1
BLOCKS = {'bbox': 4, 'center': 2, 'pose': 36, 'speed': 1}
VARIANTS = {
    'ours6': dict(nonvis=['bbox'], visual=[]),                                         # bounding boxes only, 2 layers / 4 heads (paper)
    'ours2': dict(nonvis=['bbox', 'center', 'pose', 'speed'], visual=[]),               # non-visual model
    'ours4': dict(nonvis=['bbox', 'pose', 'center'], visual=['surround', 'global']),    # factorised encoder, local surround + global context, GAP
}


class VITPed(nn.Module):
    def __init__(self, variant='ours4', size=112, frames=16, nv_layers=2, nv_heads=4, nv_key_dim=32, nv_ff=128, dropout=0.1,
                 vit_dim=128, vit_heads=4, vit_spatial=4, vit_temporal=2, vit_arch='factorised', head_hidden=64):
        super().__init__()
        spec = VARIANTS[variant]
        self.variant, self.nonvis_blocks, self.visual = variant, spec['nonvis'], spec['visual']
        d_nv = sum(BLOCKS[b] for b in self.nonvis_blocks)
        self.nv = NonVisualTransformer(d_nv, nv_layers, nv_heads, nv_key_dim, nv_ff, dropout, frames - 1)
        self.vit = nn.ModuleDict({v: ViViT(size, frames, (2, 16, 16), vit_dim, vit_heads, vit_spatial, vit_temporal, dropout, vit_arch)
                                  for v in self.visual})
        d_f = d_nv + vit_dim * len(self.visual)
        self.head = nn.Sequential(nn.Linear(d_f, head_hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(head_hidden, 1))

    def forward(self, nonvis, surround=None, global_ctx=None):
        feats = [self.nv(nonvis).mean(1)]                                              # GAP over time of the non-visual encoder
        if 'surround' in self.vit:
            feats.append(self.vit['surround'](surround))
        if 'global' in self.vit:
            feats.append(self.vit['global'](global_ctx))
        return self.head(torch.cat(feats, 1)).squeeze(-1)


def count_params(m):
    return sum(p.numel() for p in m.parameters())
