"""Revised relational GAT (architecture fixes after the first audit sweep).

Changes against gat.py / gat2.py, each switchable so it can be ablated:

  attn='v2'     GATv2 scoring  a . LeakyReLU(W_s x_j + W_d x_i)  -- dynamic attention: the neighbour
                ranking depends on the receiving node (gat.py's v1 ranks neighbours identically for all)
  count=True    degree-scaled SUM channel next to the attention mean. Attention weights sum to 1, so v1
                cannot tell one shared neighbour from twenty; the sum channel keeps counts, scaled by the
                source's mean in-degree so layers of very different density stay comparable
  residual=True x <- x + f(x) from the second layer on, so depth 4-6 is trainable
  appnp=K       after the encoder, K steps of personalised-PageRank propagation of the embeddings over the
                union graph (h <- (1-a) S h + a h0), reaching beyond the encoder's depth
  head='pair'   symmetric MLP on [h_a*h_b, |h_a-h_b|]  (as before)
  head='node'   per-gene multi-label pathway logits; a pair is scored by P(share >= 1 pathway)
                = 1 - prod_p (1 - p_a,p p_b,p). Enables post-hoc Correct & Smooth (see correct_and_smooth)

Edge weights enter attention as  w_bias * log(w)  (gat.py used log1p(w), which is ~constant for the
binary layers and for co-expression |r| in 0.85..1) and multiply the messages of the sum channel.
"""
from __future__ import annotations
import math
import torch, torch.nn as nn, torch.nn.functional as F

from gat import segment_softmax


class RelAttn(nn.Module):
    def __init__(self, d_in, d_out, heads, dropout, attn="v2", count=True):
        super().__init__()
        self.h, self.dh, self.attn, self.count = heads, d_out // heads, attn, count
        self.lin_s = nn.Linear(d_in, d_out, bias=False)
        if attn == "v2":
            self.lin_d = nn.Linear(d_in, d_out, bias=False)
            self.a = nn.Parameter(torch.empty(heads, self.dh)); nn.init.xavier_uniform_(self.a)
        else:
            self.a_src = nn.Parameter(torch.empty(heads, self.dh)); nn.init.xavier_uniform_(self.a_src)
            self.a_dst = nn.Parameter(torch.empty(heads, self.dh)); nn.init.xavier_uniform_(self.a_dst)
        self.w_bias = nn.Parameter(torch.zeros(heads))
        if count:
            self.c_gate = nn.Parameter(torch.zeros(heads))      # zero-init: starts as plain attention
        self.drop = nn.Dropout(dropout)

    def forward(self, x, ei, ew, n):
        if ei.shape[1] == 0:
            return torch.zeros(n, self.h * self.dh, device=x.device, dtype=x.dtype)
        s, d = ei[0], ei[1]
        zs = self.lin_s(x).view(n, self.h, self.dh)
        if self.attn == "v2":
            zd = self.lin_d(x).view(n, self.h, self.dh)
            sc = (F.leaky_relu(zs[s] + zd[d], 0.2) * self.a).sum(-1)
        else:
            sc = F.leaky_relu((zs[s] * self.a_src).sum(-1) + (zs[d] * self.a_dst).sum(-1), 0.2)
        sc = sc + self.w_bias[None] * torch.log(ew.clamp_min(1e-6))[:, None]
        al = self.drop(segment_softmax(sc, d, n))
        out = torch.zeros(n, self.h, self.dh, device=x.device, dtype=x.dtype)
        out.index_add_(0, d, zs[s] * al[..., None])
        if self.count:
            deg = torch.zeros(n, device=x.device, dtype=x.dtype).index_add_(0, d, ew)
            scale = deg[deg > 0].mean().clamp_min(1e-6)
            summ = torch.zeros_like(out).index_add_(0, d, zs[s] * ew[:, None, None]) / scale
            out = out + self.c_gate[None, :, None] * summ
        return out.reshape(n, self.h * self.dh)


class Layer(nn.Module):
    def __init__(self, types, d_in, d_out, heads, dropout, gate, attn, count, residual):
        super().__init__()
        self.types, self.gate_mode = list(types), gate
        self.att = nn.ModuleDict({t: RelAttn(d_in, d_out, heads, dropout, attn, count) for t in self.types})
        self.gate = nn.Parameter(torch.ones(len(types)) if gate == "softmax" else torch.zeros(len(types)))
        self.self_lin = nn.Linear(d_in, d_out)
        self.norm = nn.LayerNorm(d_out)
        self.drop = nn.Dropout(dropout)
        self.residual = residual and d_in == d_out

    def weights(self):
        return torch.softmax(self.gate, 0) if self.gate_mode == "softmax" else torch.sigmoid(self.gate)

    def forward(self, x, edges, n):
        out = self.self_lin(x)
        g = self.weights()
        for i, t in enumerate(self.types):
            ei, ew = edges[t]
            out = out + g[i] * self.att[t](x, ei, ew, n)
        h = self.drop(F.elu(self.norm(out)))
        return x + h if self.residual else h


class Encoder(nn.Module):
    def __init__(self, arch, types, d_in, d, heads, layers, dropout, gate, attn, count, residual):
        super().__init__()
        self.arch, self.types, self.gate_mode = arch, list(types), gate
        dims = [d_in] + [d] * layers
        mk = lambda ts, i: Layer(ts, dims[i], dims[i + 1], heads, dropout, gate, attn, count, residual)
        if arch == "early":
            self.layers = nn.ModuleList([mk(self.types, i) for i in range(layers)])
        else:
            self.streams = nn.ModuleDict({t: nn.ModuleList([mk([t], i) for i in range(layers)]) for t in self.types})
            self.mix = nn.Parameter(torch.ones(len(types)) if gate == "softmax" else torch.zeros(len(types)))

    def forward(self, x, edges):
        n = x.shape[0]
        if self.arch == "early":
            for l in self.layers:
                x = l(x, edges, n)
            return x
        g = torch.softmax(self.mix, 0) if self.gate_mode == "softmax" else torch.sigmoid(self.mix)
        out = 0
        for i, t in enumerate(self.types):
            h = x
            for l in self.streams[t]:
                h = l(h, {t: edges[t]}, n)
            out = out + g[i] * h
        return out

    def report(self):
        if self.arch == "early":
            return [dict(zip(l.types, l.weights().detach().cpu().numpy().round(3).tolist())) for l in self.layers]
        g = torch.softmax(self.mix, 0) if self.gate_mode == "softmax" else torch.sigmoid(self.mix)
        return [dict(zip(self.types, g.detach().cpu().numpy().round(3).tolist()))]


def norm_adj(edges, n, device):
    """symmetric-normalised binary union adjacency D^-1/2 A D^-1/2 (sparse), over all given edge types"""
    eis = [ei for ei, _ in edges.values() if ei.shape[1]]
    if not eis:
        return torch.sparse_coo_tensor(torch.zeros((2, 0), dtype=torch.long, device=device),
                                       torch.zeros(0, device=device), (n, n)).coalesce()
    ei = torch.cat(eis, 1)
    ei = torch.cat([ei, ei.flip(0)], 1)
    ei = ei[:, ei[0] != ei[1]]
    key = torch.unique(ei[0] * n + ei[1])
    s, d = key // n, key % n
    deg = torch.zeros(n, device=device).index_add_(0, s, torch.ones_like(s, dtype=torch.float))
    dm = deg.clamp_min(1).rsqrt()
    return torch.sparse_coo_tensor(torch.stack([s, d]), dm[s] * dm[d], (n, n)).coalesce()


def propagate(S, X0, alpha, iters):
    """X <- alpha * S X + (1 - alpha) * X0  (label-propagation / personalised-PageRank form)"""
    X = X0
    for _ in range(iters):
        X = alpha * torch.sparse.mm(S, X) + (1 - alpha) * X0
    return X


def correct_and_smooth(P0, Y, train_mask, S, alpha_c, alpha_s, iters=40):
    """Huang et al. 2021 (C&S), multi-label form.
    Correct: spread the training residuals Y - P0 over the graph, autoscaled to the training error size.
    Smooth:  clamp training genes to their true labels and label-propagate the corrected predictions."""
    E = torch.zeros_like(P0)
    E[train_mask] = Y[train_mask] - P0[train_mask]
    Eh = propagate(S, E, alpha_c, iters)
    sigma = E[train_mask].abs().sum(1).mean()
    Eh = Eh / Eh.abs().sum(1, keepdim=True).clamp_min(1e-12) * sigma
    G = (P0 + Eh).clamp(0, 1)
    G[train_mask] = Y[train_mask]
    return propagate(S, G, alpha_s, iters).clamp(0, 1)


def pair_from_probs(Pm, pairs):
    """monotone in P(share >= 1 pathway) = 1 - prod(1 - p_a p_b); returned as -sum log(1 - p_a p_b)"""
    pa, pb = Pm[pairs[:, 0]], Pm[pairs[:, 1]]
    return -torch.log1p(-(pa * pb).clamp(max=1 - 1e-6)).sum(-1)


class Net3(nn.Module):
    def __init__(self, types, n, n_paths, arch="early", input_mode="random", X_extra=None, d_id=64, d=64,
                 heads=4, layers=3, dropout=0.2, gate="sigmoid", attn="v2", count=True, residual=True,
                 appnp=0, head="pair", seed=0):
        super().__init__()
        self.input_mode, self.head_mode, self.appnp = input_mode, head, appnp
        g = torch.Generator().manual_seed(seed)
        self.register_buffer("emb", torch.randn(n, d_id, generator=g) / d_id ** 0.5)
        d_in = d_id
        if X_extra is not None:
            self.register_buffer("Xe", torch.tensor(X_extra))
            d_in += X_extra.shape[1]
        else:
            self.Xe = None
        if "labels" in input_mode:
            d_in += n_paths
        self.gnn = Encoder(arch, types, d_in, d, heads, layers, dropout, gate, attn, count, residual)
        if head == "pair":
            self.head = nn.Sequential(nn.Linear(2 * d, d), nn.ReLU(), nn.Dropout(dropout), nn.Linear(d, 1))
        else:
            self.head = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Dropout(dropout), nn.Linear(d, n_paths))
        self.S = None

    def embed(self, edges, label_mat=None):
        parts = [self.emb] + ([self.Xe] if self.Xe is not None else []) + \
                ([label_mat] if "labels" in self.input_mode else [])
        h = self.gnn(torch.cat(parts, 1), edges)
        if self.appnp:
            if self.S is None:
                self.S = norm_adj(edges, h.shape[0], h.device)
            h = propagate(self.S, h, 0.9, self.appnp)
        return h

    def node_logits(self, h):
        return self.head(h)

    def pair_logits(self, h, pairs):
        if self.head_mode == "pair":
            a, b = h[pairs[:, 0]], h[pairs[:, 1]]
            return self.head(torch.cat([a * b, (a - b).abs()], -1)).squeeze(-1)
        return pair_from_probs(torch.sigmoid(self.head(h)), pairs)

    def report(self):
        return self.gnn.report()
