"""Shared harness for the methodology-audit experiments.

Fixes relative to run_random_id.py:
  * global torch / numpy / random RNGs seeded per run (earlier runs depended on process history)
  * several node splits, so variance across splits is measured rather than assumed
  * two evaluations:
      test-test   each held-out gene ranked against the other held-out genes (as before)
      test-train  each held-out gene ranked against every training gene — the realistic use
                  ("which known genes is this new gene a pathway-mate of?"), and it removes the
                  small-candidate-pool ceiling on P@10
  * ranking metrics break ties with a seeded random jitter (argsort tie order is otherwise
    arbitrary, which matters for integer scorers such as common neighbours)
  * optional metabolic-only label set: 27 of 105 KEGG maps are non-metabolic (ribosome,
    flagella, secretion, and eukaryotic disease maps assigned to E. coli genes by orthology)
  * extra edge views: signed sub-types and reverse edges for the two directed layers
  * degree-preserving shuffle control (stub matching), stronger than random endpoints
"""
from __future__ import annotations
import os, sys, re, collections, random
import numpy as np, pandas as pd, torch
import scipy.sparse as sp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from ecoli_data import EcoliPathwayData, EVIDENCE, LEAKY, EVIDENCE_V2   # noqa: E402
from metrics import auroc, auprc                           # noqa: E402

ROOT = os.environ.get("PATHWAY_DATA", os.path.join(HERE, "..", "data", "ecoli_raw"))
GPR = "gpr_shared_metabolite"
ALL6 = EVIDENCE + LEAKY
E5 = list(EVIDENCE)
DIRECTED = ["regulates", "perturbation_affects"]
SHORT = {"co_expressed": "co-expr", "same_operon": "operon", "regulates": "regulation",
         "perturbation_affects": "knockout", "complex_subunit": "complex", GPR: "GPR",
         "cofitness": "cofitness", "metabolome_sim": "metabolome", "ppi_physical": "PPI",
         "genetic_interaction": "genetic", "coabundance": "coabundance", "srna_cotarget": "sRNA",
         "gc_neighborhood": "neighbourhood", "gc_fusion": "fusion", "gc_cooccurrence": "cooccurrence",
         "cofit_loose": "cofit-loose", "cofit_all": "cofit-all"}

# ---- evidence groups for data/ecoli_v2 (see build_graph_v2.py)
MEAS_OLD = ["co_expressed", "perturbation_affects"]                       # measured, in the original graph
MEAS_NEW = ["cofitness", "metabolome_sim", "ppi_physical", "genetic_interaction", "coabundance", "srna_cotarget"]
MEAS = MEAS_OLD + MEAS_NEW                                                 # every directly measured layer
GENOMIC = ["same_operon", "gc_neighborhood", "gc_fusion", "gc_cooccurrence"]   # genome organisation / evolution
NONCUR = MEAS + GENOMIC                                                    # all evidence without human curation
XALL = NONCUR + ["regulates", "complex_subunit"]                           # everything except GPR (= E5 + new)
ALLV2 = XALL + [GPR]
NEW_TYPES = MEAS_NEW + ["gc_neighborhood", "gc_fusion", "gc_cooccurrence"]
# ---- round 4 (data/ecoli_v3): sRNA and knockout-metabolome dropped, co-fitness threshold variants
MEAS_C = ["co_expressed", "perturbation_affects", "cofitness", "ppi_physical", "genetic_interaction", "coabundance"]
NONCUR_C = MEAS_C + GENOMIC
GROUPS_V5 = {"MEAS_C": MEAS_C, "GENOMIC": GENOMIC, "NONCUR_C": NONCUR_C,
             "XALL_C": NONCUR_C + ["regulates", "complex_subunit"],
             "ALL_C": NONCUR_C + ["regulates", "complex_subunit", GPR],
             "NONCUR_v2": NONCUR,                                                 # before dropping sRNA/metabolome
             "NONCUR_C-cooc": [t for t in NONCUR_C if t != "gc_cooccurrence"],
             "NONCUR_C+cofit_loose": [t if t != "cofitness" else "cofit_loose" for t in NONCUR_C],
             "NONCUR_C+cofit_all": [t if t != "cofitness" else "cofit_all" for t in NONCUR_C],
             "MEAS_C+cofit_loose": [t if t != "cofitness" else "cofit_loose" for t in MEAS_C],
             "MEAS_C+cofit_all": [t if t != "cofitness" else "cofit_all" for t in MEAS_C]}
GROUPS = {"MEAS_OLD": MEAS_OLD, "MEAS": MEAS, "GENOMIC": GENOMIC, "NONCUR": NONCUR,
          "E5": list(EVIDENCE), "XALL": XALL, "ALLV2": ALLV2}


def seed_all(s: int):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)


def is_metabolic(p) -> bool:
    digits = "".join(ch for ch in str(p) if ch.isdigit())
    return digits[:2] in ("00", "01")


class Data:
    """Graph + labels. `labels` = 'all' (105 maps) or 'metabolic' (00xxx/01xxx only)."""

    def __init__(self, labels: str = "all"):
        d = EcoliPathwayData(ROOT)
        self.n, self.gene_ids, self.gi = d.n, d.gene_ids, d.gi
        self.edges = dict(d.edges)                      # type -> (ei [2,E], w [E]) as before
        if labels == "go":      # GO biological process, experimental evidence only (data/ecoli_v3, build_graph_v3.py)
            go = pd.read_csv(f"{ROOT}/labels_go_bp.csv")
            pg = {}
            for t, grp in go.groupby("term"):
                gs = sorted({self.gi[g] for g in grp.gene_id if g in self.gi})
                if 5 <= len(gs) <= 100:
                    pg[t] = gs
        else:
            pg = {p: g for p, g in d.path_genes.items() if labels == "all" or is_metabolic(p)}
        self.path_genes, self.paths = pg, sorted(pg)
        self.gene_paths = collections.defaultdict(set)
        for p, gs in pg.items():
            for g in gs:
                self.gene_paths[g].add(p)
        self.labelled = sorted(self.gene_paths)
        self.labels = labels
        # poorly characterised genes: still carry a placeholder y-name (yaaA, ygdL, ...)
        nm = pd.read_csv(f"{ROOT}/nodes.csv", usecols=["id", "type", "name"])
        nm = nm[nm.type == "gene"]
        self.ygenes = {self.gi[i] for i, n in zip(nm.id, nm.name)
                       if isinstance(n, str) and re.fullmatch(r"y[a-z]{2}[A-Z0-9]", n) and i in self.gi}
        self._signed_and_reverse()
        self._measured_features()

    # ---------------------------------------------------------------- edge views
    def _signed_and_reverse(self):
        """Signed sub-types for the directed layers, plus a reverse copy of each so that
        sources (knocked-out genes, regulators) also receive messages from their targets."""
        e = pd.read_csv(f"{ROOT}/edges.csv", usecols=["src", "dst", "type", "sign"])
        sub = {"perturbation_affects": {1.0: "knockout_up", -1.0: "knockout_down"},
               "regulates": {1.0: "reg_activates", -1.0: "reg_represses", 0.0: "reg_unsigned"}}
        self.signed = {}
        for t, m in sub.items():
            et = e[(e.type == t) & e.src.isin(self.gi) & e.dst.isin(self.gi)]
            for sgn, name in m.items():
                es = et[et.sign.fillna(0.0) == sgn]
                ei = np.array([[self.gi[s] for s in es.src], [self.gi[d] for d in es.dst]], dtype=np.int64)
                if ei.size == 0:
                    ei = np.zeros((2, 0), np.int64)
                w = np.ones(ei.shape[1], np.float32)
                self.signed[name] = (ei, w)
                self.signed[name + "_rev"] = (ei[::-1].copy(), w.copy())

    def view(self, types, signed_bidir: bool = False):
        """edge dict for a list of base types. With signed_bidir, the directed layers are replaced
        by their signed sub-types and reverse copies."""
        out = {}
        for t in types:
            if signed_bidir and t in DIRECTED:
                pre = "knockout_" if t == "perturbation_affects" else "reg_"
                for k, v in self.signed.items():
                    if k.startswith(pre) and v[0].shape[1] > 0:
                        out[k] = v
            else:
                out[t] = self.edges[t]
        return out

    def ko_normalise(self, edges):
        """Reweight every knockout edge type in `edges` by 1 / (number of genes that knockout affects),
        so each deletion spreads unit mass instead of turning hundreds of unrelated targets into
        neighbours of one hub. Works on the base type and on the signed/reverse sub-types."""
        ko_src = self.edges["perturbation_affects"][0][0]
        nko = np.bincount(ko_src, minlength=self.n).astype(np.float32)
        out = {}
        for t, (ei, w) in edges.items():
            if (t == "perturbation_affects" or t.startswith("knockout_")) and ei.shape[1]:
                ko = ei[1] if t.endswith("_rev") else ei[0]       # the deleted gene's end of the edge
                w = (1.0 / np.maximum(nko[ko], 1.0)).astype(np.float32)
            out[t] = (ei, w)
        return out

    def ko_signature(self):
        """Per-gene knockout response signature [n, n_knockouts]: signed log2FC where the edge passed the
        build threshold (|log2FC| >= 1.5), 0 otherwise, scaled by 1/3. Replaces knockout edges with
        node features, so 'responds alike across deletions' is learnable without hub edges."""
        e = pd.read_csv(f"{ROOT}/edges.csv", usecols=["src", "dst", "type", "weight", "sign"])
        e = e[(e.type == "perturbation_affects") & e.src.isin(self.gi) & e.dst.isin(self.gi)]
        kos = sorted(e.src.unique())
        col = {k: i for i, k in enumerate(kos)}
        X = np.zeros((self.n, len(kos)), np.float32)
        val = e.weight.abs().values * e.sign.fillna(0).values
        X[[self.gi[d] for d in e.dst], [col[s] for s in e.src]] = val / 3.0
        return X

    def untyped(self, types):
        eis = [self.edges[t][0] for t in types if self.edges[t][0].size]
        ei = np.concatenate(eis, 1) if eis else np.zeros((2, 0), np.int64)
        return {"any": (ei, np.ones(ei.shape[1], np.float32))}

    # ---------------------------------------------------------------- features
    def _measured_features(self):
        """Measured properties only: Keio essentiality, expression, proteomics, length.
        Deliberately excludes COG, metabolic-model membership, regulator flag and graph degree,
        which are curation- or graph-derived."""
        nodes = pd.read_csv(f"{ROOT}/nodes.csv")
        g = nodes[nodes["type"] == "gene"].set_index("id").loc[self.gene_ids]

        def num(s, log=False):
            v = pd.to_numeric(s, errors="coerce").values.astype(np.float32)
            miss = np.isnan(v).astype(np.float32)
            v = np.nan_to_num(v, nan=0.0)
            if log:
                v = np.log1p(np.clip(v, 0, None))
            sd = v[miss == 0].std() if (miss == 0).any() else 1.0
            mu = v[miss == 0].mean() if (miss == 0).any() else 0.0
            v = np.where(miss == 1, 0.0, (v - mu) / (sd + 1e-6))
            return np.stack([v, miss], 1)
        ess = g.essential.astype(str).str.lower().isin(["true", "1", "yes"]).values.astype(np.float32)[:, None]
        self.X_measured = np.concatenate([ess, num(g.median_log_tpm), num(g.proteomics_schmidt, log=True),
                                          num(g.length, log=True)], 1).astype(np.float32)

    # ---------------------------------------------------------------- sparse adjacency
    def adj(self, t, edges=None) -> sp.csr_matrix:
        """symmetric binary gene-gene adjacency for one layer, no self loops"""
        ei = (edges or self.edges)[t][0]
        if ei.size == 0:
            return sp.csr_matrix((self.n, self.n), dtype=np.float32)
        A = sp.coo_matrix((np.ones(ei.shape[1], np.float32), (ei[0], ei[1])), shape=(self.n, self.n)).tocsr()
        A = ((A + A.T) > 0).astype(np.float32)
        A.setdiag(0); A.eliminate_zeros()
        return A.tocsr()


# -------------------------------------------------------------------- controls
def degree_preserving_shuffle(data: Data, types, seed: int):
    """Stub matching per layer: every node keeps its degree, endpoints are re-paired at random.
    Self-loops dropped. Directed layers keep out-degree of sources and in-degree of targets."""
    rng = np.random.default_rng(seed)
    out = {}
    for t in types:
        ei, w = data.edges[t]
        if ei.size == 0:
            out[t] = (ei, w); continue
        if t in DIRECTED:
            ued = np.unique(ei.T, axis=0).T                 # duplicates removed first
            dst = rng.permutation(ued[1])
            nei = np.stack([ued[0], dst])
        else:
            und = np.unique(np.sort(ei, 0).T, axis=0).T    # each undirected pair once
            und = und[:, und[0] != und[1]]
            stubs = rng.permutation(und.reshape(-1, order="F"))
            nei = stubs.reshape(2, -1, order="F")
            nei = np.concatenate([nei, nei[::-1]], 1)
        keep = nei[0] != nei[1]
        out[t] = (nei[:, keep].astype(np.int64), np.ones(keep.sum(), np.float32))
    return out


# -------------------------------------------------------------------- splits
def node_split(data: Data, seed: int, frac_test=0.25, frac_val=0.15):
    rng = np.random.default_rng(1000 + seed)
    g = np.array(data.labelled); rng.shuffle(g)
    nt, nv = int(len(g) * frac_test), int(len(g) * frac_val)
    return {"test": np.sort(g[:nt]), "val": np.sort(g[nt:nt + nv]), "train": np.sort(g[nt + nv:])}


def comember_matrix(data: Data, rows, cols) -> np.ndarray:
    """boolean [len(rows), len(cols)] — do they share a pathway"""
    P = {p: i for i, p in enumerate(data.paths)}
    def onehot(gs):
        M = np.zeros((len(gs), len(P)), np.float32)
        for i, g in enumerate(gs):
            for p in data.gene_paths.get(int(g), ()):
                M[i, P[p]] = 1
        return M
    return (onehot(rows) @ onehot(cols).T) > 0


def within_pairs(genes):
    gs = np.asarray(genes)
    i, j = np.triu_indices(len(gs), 1)
    return np.stack([gs[i], gs[j]], 1)


# -------------------------------------------------------------------- evaluation
def _rank_metrics(M, T, k=10, seed=0):
    """M scores [Q,C], T truth [Q,C]; rows with no positive are skipped. Ties broken by jitter."""
    rng = np.random.default_rng(seed)
    scale = np.nanmax(np.abs(M[np.isfinite(M)])) if np.isfinite(M).any() else 1.0
    J = M + rng.random(M.shape) * 1e-9 * (scale + 1e-12)
    J[~np.isfinite(M)] = -np.inf
    P, RR, hit = [], [], []
    for q in range(M.shape[0]):
        if not T[q].any():
            continue
        order = np.argsort(-J[q], kind="stable")
        top = order[:k]
        P.append(T[q, top].sum() / k)
        RR.append(1.0 / (1 + np.argmax(T[q, order])))
        hit.append(T[q, top].any())
    return float(np.mean(P)), float(np.mean(RR)), float(np.mean(hit)), len(P)


def evaluate(score_fn, data: Data, split, which=("tt", "tr"), seed=0):
    """score_fn(pairs [m,2] int) -> scores [m]. Must be symmetric in the pair."""
    res = {}
    test, train = split["test"], split["train"]
    if "tt" in which:
        pr = within_pairs(test)
        s = np.asarray(score_fn(pr), float)
        T = comember_matrix(data, test, test)
        y = T[np.triu_indices(len(test), 1)]
        M = np.full((len(test), len(test)), -np.inf)
        iu = np.triu_indices(len(test), 1)
        M[iu] = s; M[(iu[1], iu[0])] = s
        np.fill_diagonal(T, False)
        p10, mrr, hit, nq = _rank_metrics(M, T, seed=seed)
        res["tt"] = {"auroc": auroc(s[y], s[~y]), "auprc": auprc(s[y], s[~y]), "base": float(y.mean()),
                     "p@10": p10, "mrr": mrr, "hit@10": hit, "n_query": nq,
                     "n_pos": int(y.sum()), "n_neg": int((~y).sum())}
    if "tr" in which:
        qi, ci = np.meshgrid(np.arange(len(test)), np.arange(len(train)), indexing="ij")
        pr = np.stack([test[qi.ravel()], train[ci.ravel()]], 1)
        s = np.asarray(score_fn(pr), float).reshape(len(test), len(train))
        T = comember_matrix(data, test, train)
        p10, mrr, hit, nq = _rank_metrics(s, T, seed=seed)
        sv, yv = s.ravel(), T.ravel()
        res["tr"] = {"auroc": auroc(sv[yv], sv[~yv]), "auprc": auprc(sv[yv], sv[~yv]), "base": float(yv.mean()),
                     "p@10": p10, "mrr": mrr, "hit@10": hit, "n_query": nq,
                     "n_pos": int(yv.sum()), "n_neg": int((~yv).sum())}
        # the same, with queries restricted to poorly characterised (y-named) test genes
        ym = np.array([int(g) in getattr(data, "ygenes", ()) for g in test])
        if ym.sum() >= 5:
            sy, Ty = s[ym], T[ym]
            p10, mrr, hit, nq = _rank_metrics(sy, Ty, seed=seed)
            sv, yv = sy.ravel(), Ty.ravel()
            if yv.any():
                res["tr_y"] = {"auprc": auprc(sv[yv], sv[~yv]), "auroc": auroc(sv[yv], sv[~yv]), "base": float(yv.mean()),
                               "p@10": p10, "mrr": mrr, "n_query": nq, "n_ygenes_test": int(ym.sum())}
    return res


def val_auprc(score_fn, data: Data, split):
    v = split["val"]
    pr = within_pairs(v)
    T = comember_matrix(data, v, v)[np.triu_indices(len(v), 1)]
    s = np.asarray(score_fn(pr), float)
    return auprc(s[T], s[~T])
