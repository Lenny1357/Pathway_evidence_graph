"""GAT variants for the methodology audit. Reuses the attention block from gat.py.

  EarlyFusion  every layer mixes all edge types (the original architecture): a message can travel
               an operon edge, then a co-expression edge, then a GPR edge
  LateFusion   one independent stack per edge type, combined only after the last layer: every path
               the model can see stays inside a single source
  gate         'softmax'  per-type weights non-negative and summing to 1 (original)
               'sigmoid'  each type weighted independently
  inputs       'random'          frozen random vector per gene (identity-free, the design-(c) setting)
               'measured'        essentiality, expression, proteomics, length (no curated columns)
               'random+labels'   label trick: training genes' pathway memberships as extra input
"""
from __future__ import annotations
import os, sys
import torch, torch.nn as nn, torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gat import RelAttention  # noqa: E402


class Layer(nn.Module):
    def __init__(self, types, d_in, d_out, heads, dropout, gate="softmax"):
        super().__init__()
        self.types, self.gate_mode = list(types), gate
        self.att = nn.ModuleDict({t: RelAttention(d_in, d_out, heads, dropout) for t in self.types})
        init = torch.ones(len(self.types)) if gate == "softmax" else torch.zeros(len(self.types))
        self.gate = nn.Parameter(init)
        self.self_lin = nn.Linear(d_in, d_out)
        self.norm = nn.LayerNorm(d_out)
        self.drop = nn.Dropout(dropout)

    def weights(self):
        return torch.softmax(self.gate, 0) if self.gate_mode == "softmax" else torch.sigmoid(self.gate)

    def forward(self, x, edges, n):
        out = self.self_lin(x)
        g = self.weights()
        for i, t in enumerate(self.types):
            ei, ew = edges[t]
            out = out + g[i] * self.att[t](x, ei, ew, n)
        return self.drop(F.elu(self.norm(out)))


class EarlyFusion(nn.Module):
    def __init__(self, types, d_in, d=64, heads=4, layers=3, dropout=0.2, gate="softmax"):
        super().__init__()
        dims = [d_in] + [d] * layers
        self.layers = nn.ModuleList([Layer(types, dims[i], dims[i + 1], heads, dropout, gate)
                                     for i in range(layers)])

    def forward(self, x, edges):
        n = x.shape[0]
        for l in self.layers:
            x = l(x, edges, n)
        return x

    def report(self):
        return [dict(zip(l.types, l.weights().detach().cpu().numpy().round(3).tolist())) for l in self.layers]


class LateFusion(nn.Module):
    def __init__(self, types, d_in, d=64, heads=4, layers=3, dropout=0.2, gate="softmax"):
        super().__init__()
        self.types, self.gate_mode = list(types), gate
        dims = [d_in] + [d] * layers
        self.streams = nn.ModuleDict({
            t: nn.ModuleList([Layer([t], dims[i], dims[i + 1], heads, dropout, gate) for i in range(layers)])
            for t in self.types})
        init = torch.ones(len(self.types)) if gate == "softmax" else torch.zeros(len(self.types))
        self.mix = nn.Parameter(init)

    def weights(self):
        return torch.softmax(self.mix, 0) if self.gate_mode == "softmax" else torch.sigmoid(self.mix)

    def forward(self, x, edges):
        n = x.shape[0]
        g = self.weights()
        out = 0
        for i, t in enumerate(self.types):
            h = x
            for l in self.streams[t]:
                h = l(h, {t: edges[t]}, n)
            out = out + g[i] * h
        return out

    def report(self):
        return [dict(zip(self.types, self.weights().detach().cpu().numpy().round(3).tolist()))]


class Net(nn.Module):
    def __init__(self, arch, types, n, input_mode="random", X_measured=None, n_paths=0,
                 d_id=64, d=64, heads=4, layers=3, dropout=0.2, gate="softmax", seed=0):
        super().__init__()
        self.input_mode = input_mode
        d_in = 0
        if "random" in input_mode:
            g = torch.Generator().manual_seed(seed)
            self.register_buffer("emb", torch.randn(n, d_id, generator=g) / d_id ** 0.5)
            d_in += d_id
        if "measured" in input_mode:
            self.register_buffer("Xm", torch.tensor(X_measured))
            d_in += X_measured.shape[1]
        if "labels" in input_mode:
            d_in += n_paths
        Arch = EarlyFusion if arch == "early" else LateFusion
        self.gnn = Arch(types, d_in, d=d, heads=heads, layers=layers, dropout=dropout, gate=gate)
        self.head = nn.Sequential(nn.Linear(2 * d, d), nn.ReLU(), nn.Dropout(dropout), nn.Linear(d, 1))

    def x(self, label_mat=None):
        parts = []
        if "random" in self.input_mode:
            parts.append(self.emb)
        if "measured" in self.input_mode:
            parts.append(self.Xm)
        if "labels" in self.input_mode:
            parts.append(label_mat)
        return torch.cat(parts, 1)

    def embed(self, edges, label_mat=None):
        return self.gnn(self.x(label_mat), edges)

    def pair_logits(self, h, pairs):
        a, b = h[pairs[:, 0]], h[pairs[:, 1]]
        return self.head(torch.cat([a * b, (a - b).abs()], -1)).squeeze(-1)
