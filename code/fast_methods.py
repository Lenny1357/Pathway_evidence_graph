"""Fast, non-GAT methods across every source combination, several splits, both label sets.

  CN     common neighbours on the union graph (non-learned)
  LP     label propagation (Zhou et al. 2004 label spreading) of TRAINING genes' pathway labels;
         pair score = cosine of propagated pathway profiles; alpha tuned on validation genes.
         Uses the same information as the GAT (graph + training labels), but uses the labels
         at prediction time rather than only through gradients.
  LPw    as LP, each layer weighted by log of its co-membership enrichment, measured on
         training-gene pairs only (GeneMANIA-style layer weighting)
  MP*    meta-path logistic regression — the cleanest test of cross-source reasoning:
           MP0   direct edge per layer + degree features
           MP1   + same-layer 2-hop path counts           (a -t- c -t- b)
           MP1u  + total 2-hop count on the UNION graph    (cross-layer paths, but untyped)
           MP2   + typed cross-layer 2-hop path counts     (a -t1- c -t2- b, t1 != t2)
         MP1 -> MP1u asks whether paths that cross layers carry signal at all;
         MP1u -> MP2 asks whether WHICH layers they cross matters.

All pair features are computed on the labelled-gene block only, with intermediates ranging over
every gene in the graph.
"""
from __future__ import annotations
import os, sys, json, time, itertools, argparse
import numpy as np, scipy.sparse as sp
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from harness import (Data, ALL6, E5, GPR, SHORT, GROUPS, NONCUR, XALL, ALLV2, NEW_TYPES, node_split, evaluate, val_auprc,  # noqa: E402
                     degree_preserving_shuffle, comember_matrix, within_pairs)

ALPHAS = [0.5, 0.8, 0.9, 0.95, 0.99]


class Block:
    """Dense labelled-block features for one edge set (real or shuffled)."""

    def __init__(self, data: Data, edges, L, types=ALL6):
        self.L = np.asarray(L); self.loc = {int(g): i for i, g in enumerate(self.L)}
        self.A = {t: data.adj(t, edges) for t in types}
        self.deg = {t: np.asarray(self.A[t].sum(1)).ravel() for t in types}
        AL = {t: self.A[t][self.L] for t in types}                         # [|L|, n]
        self.direct = {t: AL[t][:, self.L].toarray() for t in types}
        self.hop = {}
        for t1, t2 in itertools.combinations_with_replacement(types, 2):
            H = (AL[t1] @ AL[t2].T).toarray()
            if t1 != t2:
                H = H + H.T                                                 # a-t1-c-t2-b or a-t2-c-t1-b
            self.hop[(t1, t2)] = H.astype(np.float32)

    def union_cn(self, types):
        Au = sum(self.A[t] for t in types); Au = (Au > 0).astype(np.float32)
        AuL = Au[self.L]
        return (AuL @ AuL.T).toarray().astype(np.float32)

    def idx(self, pairs):
        return (np.array([self.loc[int(a)] for a in pairs[:, 0]]),
                np.array([self.loc[int(b)] for b in pairs[:, 1]]))

    def feats(self, pairs, types, level, ucn=None):
        ia, ib = self.idx(pairs)
        cols = []
        for t in types:
            cols.append(self.direct[t][ia, ib])
            da, db = np.log1p(self.deg[t][self.L[ia]]), np.log1p(self.deg[t][self.L[ib]])
            cols += [da + db, np.abs(da - db)]
        if level in ("MP1", "MP1u", "MP2"):
            for t in types:
                cols.append(np.log1p(self.hop[(t, t)][ia, ib]))
        if level == "MP1u":
            cols.append(np.log1p(ucn[ia, ib]))
        if level == "MP2":
            for t1, t2 in itertools.combinations(types, 2):
                key = (t1, t2) if (t1, t2) in self.hop else (t2, t1)
                cols.append(np.log1p(self.hop[key][ia, ib]))
        return np.stack(cols, 1).astype(np.float32)

    def feat_names(self, types, level):
        names = []
        for t in types:
            names += ["direct:" + SHORT[t], "degsum:" + SHORT[t], "degdiff:" + SHORT[t]]
        if level in ("MP1", "MP1u", "MP2"):
            names += ["2hop:%s-%s" % (SHORT[t], SHORT[t]) for t in types]
        if level == "MP1u":
            names.append("2hop:union")
        if level == "MP2":
            names += ["2hop:%s-%s" % (SHORT[a], SHORT[b]) for a, b in itertools.combinations(types, 2)]
        return names


# ------------------------------------------------------------------ methods
def cn_scorer(block: Block, types):
    H = block.union_cn(types)
    def f(pairs):
        ia, ib = block.idx(pairs); return H[ia, ib]
    return f


def lp_profiles(data: Data, A_list, w, train, alpha, iters=40):
    A = sum(wi * Ai for wi, Ai in zip(w, A_list))
    deg = np.asarray(A.sum(1)).ravel()
    dm = np.where(deg > 0, 1.0 / np.sqrt(np.maximum(deg, 1e-12)), 0.0)
    S = sp.diags(dm) @ A @ sp.diags(dm)
    P = {p: i for i, p in enumerate(data.paths)}
    Y = np.zeros((data.n, len(P)), np.float32)
    for g in train:
        for p in data.gene_paths[int(g)]:
            Y[int(g), P[p]] = 1.0
    F = Y.copy()
    for _ in range(iters):
        F = alpha * (S @ F) + (1 - alpha) * Y
    nrm = np.linalg.norm(F, axis=1, keepdims=True)
    return np.where(nrm > 0, F / np.maximum(nrm, 1e-12), 0.0)


def lp_scorer(Fn):
    return lambda pairs: np.einsum("ij,ij->i", Fn[pairs[:, 0]], Fn[pairs[:, 1]])


def layer_enrichment(data: Data, block: Block, split, types):
    """co-membership enrichment of each layer's edges among TRAINING-gene pairs only"""
    tr = split["train"]
    T = comember_matrix(data, tr, tr); iu = np.triu_indices(len(tr), 1); y = T[iu]
    ia = np.array([block.loc[int(g)] for g in tr])
    base = y.mean(); out = {}
    for t in types:
        D = block.direct[t][np.ix_(ia, ia)][iu] > 0
        out[t] = float(y[D].mean() / base) if D.sum() >= 5 else 1.0
    return out


def best_lp(data, A_list, w, split):
    best = (-1, None, None)
    for a in ALPHAS:
        Fn = lp_profiles(data, A_list, w, split["train"], a)
        v = val_auprc(lp_scorer(Fn), data, split)
        if v > best[0]:
            best = (v, a, Fn)
    return best


def mp_fit(block, data, split, types, level, ucn=None, seed=0):
    tr = split["train"]
    pr = within_pairs(tr)
    y = comember_matrix(data, tr, tr)[np.triu_indices(len(tr), 1)]
    X = block.feats(pr, types, level, ucn)
    sc = StandardScaler().fit(X)
    lr = LogisticRegression(C=1.0, max_iter=3000, random_state=seed).fit(sc.transform(X), y)
    def f(pairs):
        return lr.decision_function(sc.transform(block.feats(pairs, types, level, ucn)))
    return f, dict(zip(block.feat_names(types, level), lr.coef_[0].round(4).tolist()))


# ------------------------------------------------------------------ driver
def configs():
    c = [("single:" + SHORT[t], [t]) for t in ALL6]
    c += [("E5", list(E5)), ("A6", list(ALL6))]
    c += [("A6-minus:" + SHORT[t], [x for x in ALL6 if x != t]) for t in ALL6]
    return c


def configs_v2():
    """data/ecoli_v2: every layer alone, the evidence groups, each new layer added to the original E5,
    and leave-one-out from the curation-free set"""
    c = [("single:" + SHORT[t], [t]) for t in ALLV2]
    c += [(g, list(ts)) for g, ts in GROUPS.items()]
    c += [("E5+" + SHORT[t], list(GROUPS["E5"]) + [t]) for t in NEW_TYPES]
    c += [("NONCUR-minus:" + SHORT[t], [x for x in NONCUR if x != t]) for t in NONCUR]
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", type=int, default=5)
    ap.add_argument("--labels", nargs="+", default=["all", "metabolic"])
    ap.add_argument("--suite", default="audit", choices=["audit", "v2"],
                    help="audit = original six layers; v2 = data/ecoli_v2 with the new layers (set PATHWAY_DATA)")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "fast_results.json"))
    a = ap.parse_args()
    data_all = Data("all")
    L = data_all.labelled
    t0 = time.time()
    TYPES = ALL6 if a.suite == "audit" else ALLV2
    CFGS = configs() + [("A6-shuffled", list(ALL6)), ("E5-shuffled", list(E5))] if a.suite == "audit" else \
        configs_v2() + [("NONCUR-shuffled", list(NONCUR)), ("XALL-shuffled", list(XALL)), ("ALLV2-shuffled", list(ALLV2))]
    LADDER = ("E5", "A6", "A6-shuffled", "E5-shuffled") if a.suite == "audit" else \
        ("MEAS", "NONCUR", "XALL", "ALLV2", "NONCUR-shuffled", "XALL-shuffled", "ALLV2-shuffled")
    COEF = ("E5", "A6") if a.suite == "audit" else ("MEAS", "NONCUR", "XALL", "ALLV2")
    real = Block(data_all, data_all.edges, L, TYPES)
    print("real feature block built (%.0fs)" % (time.time() - t0), flush=True)
    recs = []

    for split_seed in range(a.splits):
        shuf_edges = degree_preserving_shuffle(data_all, TYPES, seed=500 + split_seed)
        shuf = Block(data_all, shuf_edges, L, TYPES)
        for lab in a.labels:
            data = data_all if lab == "all" else Data(lab)
            split = node_split(data, split_seed)
            def rec(method, cfg, ev, **extra):
                r = {"method": method, "config": cfg, "labels": lab, "split": split_seed, **ev, **extra}
                recs.append(r)
                print("  s%d %-9s %-6s %-22s tt AUPRC %.3f P@10 %.3f | tr AUPRC %.3f P@10 %.3f MRR %.3f" % (
                    split_seed, lab, method, cfg, ev["tt"]["auprc"], ev["tt"]["p@10"],
                    ev["tr"]["auprc"], ev["tr"]["p@10"], ev["tr"]["mrr"]), flush=True)

            for name, types in CFGS:
                blk = shuf if name.endswith("shuffled") else real
                # CN
                rec("CN", name, evaluate(cn_scorer(blk, types), data, split, seed=split_seed))
                # LP equal weights
                A_list = [blk.A[t] for t in types]
                v, al, Fn = best_lp(data, A_list, [1.0] * len(types), split)
                rec("LP", name, evaluate(lp_scorer(Fn), data, split, seed=split_seed), alpha=al, val=v)
                # LP enrichment-weighted (only meaningful with >1 layer)
                if len(types) > 1:
                    enr = layer_enrichment(data, blk, split, types)
                    w = [max(np.log(enr[t]), 0.05) for t in types]
                    v, al, Fn = best_lp(data, A_list, w, split)
                    rec("LPw", name, evaluate(lp_scorer(Fn), data, split, seed=split_seed),
                        alpha=al, val=v, weights=dict(zip([SHORT[t] for t in types], np.round(w, 3).tolist())),
                        enrichment={SHORT[t]: round(enr[t], 2) for t in types})
                # meta-path LR: singles get MP0/MP1; combined sets get the full ladder
                if name.startswith("single:"):
                    levels = ["MP0", "MP1"]
                elif name in LADDER:
                    levels = ["MP0", "MP1", "MP1u", "MP2"]
                else:
                    levels = ["MP2"]
                ucn = blk.union_cn(types) if "MP1u" in levels else None
                for lv in levels:
                    f, coef = mp_fit(blk, data, split, types, lv, ucn, seed=split_seed)
                    rec(lv, name, evaluate(f, data, split, seed=split_seed),
                        coef=coef if (lv == "MP2" and name in COEF) else None)
            json.dump(recs, open(a.out, "w"))
        print("split %d done (%.0fs)" % (split_seed, time.time() - t0), flush=True)
    json.dump(recs, open(a.out, "w"))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
