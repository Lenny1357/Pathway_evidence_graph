"""Relational graph attention over the E. coli gene graph, with a pairwise co-membership head.

One attention block per evidence type (edges of different types are not comparable, so they get their
own attention and their own learned gate), summed into the node update. Edge weights (Pearson r for
co-expression, |log2FC| for perturbation) enter as an additive attention bias.

Readout for a gene pair (a, b) is symmetric by construction: MLP([h_a * h_b, |h_a - h_b|]).
"""
from __future__ import annotations
import math
import torch, torch.nn as nn, torch.nn.functional as F


def segment_softmax(scores, index, n):
    """softmax over groups defined by `index` (destination node), per head. scores [E, H]"""
    m = torch.full((n, scores.shape[1]), -1e30, device=scores.device, dtype=scores.dtype)
    m = m.scatter_reduce(0, index[:, None].expand_as(scores), scores, reduce="amax", include_self=True)
    e = torch.exp(scores - m[index])
    s = torch.zeros((n, scores.shape[1]), device=scores.device, dtype=scores.dtype)
    s.index_add_(0, index, e)
    return e / (s[index] + 1e-16)


class RelAttention(nn.Module):
    """multi-head attention over one edge type"""
    def __init__(self, d_in, d_out, heads, dropout):
        super().__init__()
        self.h, self.dh = heads, d_out // heads
        self.lin = nn.Linear(d_in, d_out, bias=False)
        self.a_src = nn.Parameter(torch.empty(heads, self.dh)); nn.init.xavier_uniform_(self.a_src)
        self.a_dst = nn.Parameter(torch.empty(heads, self.dh)); nn.init.xavier_uniform_(self.a_dst)
        self.w_bias = nn.Parameter(torch.zeros(heads))
        self.drop = nn.Dropout(dropout)

    def forward(self, x, ei, ew, n):
        if ei.shape[1] == 0:
            return torch.zeros(n, self.h * self.dh, device=x.device, dtype=x.dtype)
        z = self.lin(x).view(n, self.h, self.dh)
        s, d = ei[0], ei[1]
        sc = (z[s] * self.a_src).sum(-1) + (z[d] * self.a_dst).sum(-1)       # [E, H]
        sc = F.leaky_relu(sc, 0.2) + self.w_bias[None] * torch.log1p(ew)[:, None]
        al = self.drop(segment_softmax(sc, d, n))
        out = torch.zeros(n, self.h, self.dh, device=x.device, dtype=x.dtype)
        out.index_add_(0, d, z[s] * al[..., None])
        return out.reshape(n, self.h * self.dh)


class RelGATLayer(nn.Module):
    def __init__(self, types, d_in, d_out, heads, dropout):
        super().__init__()
        self.types = list(types)
        self.att = nn.ModuleDict({t: RelAttention(d_in, d_out, heads, dropout) for t in self.types})
        self.gate = nn.Parameter(torch.ones(len(self.types)))
        self.self_lin = nn.Linear(d_in, d_out)
        self.norm = nn.LayerNorm(d_out)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, edges, n):
        out = self.self_lin(x)
        g = torch.softmax(self.gate, 0)
        for i, t in enumerate(self.types):
            ei, ew = edges[t]
            out = out + g[i] * self.att[t](x, ei, ew, n)
        return self.drop(F.elu(self.norm(out)))

    def type_weights(self):
        return dict(zip(self.types, torch.softmax(self.gate, 0).detach().cpu().tolist()))


class PathwayGAT(nn.Module):
    def __init__(self, types, d_feat, d=64, heads=4, layers=2, dropout=0.2):
        super().__init__()
        self.types = list(types)
        dims = [d_feat] + [d] * layers
        self.layers = nn.ModuleList([RelGATLayer(self.types, dims[i], dims[i + 1], heads, dropout)
                                     for i in range(layers)])
        self.head = nn.Sequential(nn.Linear(2 * d, d), nn.ReLU(), nn.Dropout(dropout), nn.Linear(d, 1))

    def embed(self, x, edges):
        n = x.shape[0]
        for l in self.layers:
            x = l(x, edges, n)
        return x

    def pair_logits(self, h, pairs):
        a, b = h[pairs[:, 0]], h[pairs[:, 1]]
        return self.head(torch.cat([a * b, (a - b).abs()], -1)).squeeze(-1)

    def forward(self, x, edges, pairs):
        return self.pair_logits(self.embed(x, edges), pairs)

    def gate_report(self):
        return [l.type_weights() for l in self.layers]
