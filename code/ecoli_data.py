"""Pathway co-membership dataset from the E. coli K-12 heterogeneous graph.

Question: which experimental evidence types, alone or combined, predict that two genes belong to the
same KEGG pathway?

Leakage controls, which dominate the design:
  * pathway-disjoint splits — test pairs come from pathways never seen in training, and any pair that
    also co-occurs in a TRAINING pathway is dropped from the test positives.
  * global KEGG maps (map01100 "Metabolic pathways", map01110, map02010 ...) are excluded: they are
    aggregates of everything and make co-membership trivially true. Keeps pathways of 5-100 genes.
  * the GPR layer (produces/consumes, projected gene-gene through shared metabolites) is kept SEPARATE
    and flagged leaky: iJO1366 and KEGG descend from the same curation, so it is not experimental
    evidence and its score is an upper reference, not a result.
  * hard negatives: gene pairs joined by at least one evidence edge that share no pathway. Random
    negatives are reported too, but they are easy and inflate every number.
"""
from __future__ import annotations
import os
import collections, json
import numpy as np, pandas as pd

EVIDENCE = ["co_expressed", "same_operon", "regulates", "perturbation_affects", "complex_subunit"]
LEAKY = ["gpr_shared_metabolite"]
# added in data/ecoli_v2 (build_graph_v2.py); loaded only when present in edges.csv
EVIDENCE_V2 = ["cofitness", "metabolome_sim", "ppi_physical", "genetic_interaction", "coabundance",
               "srna_cotarget", "gc_neighborhood", "gc_fusion", "gc_cooccurrence",
               "cofit_loose", "cofit_all"]   # the last two only in data/ecoli_v3
ALL_TYPES = EVIDENCE + LEAKY


class EcoliPathwayData:
    def __init__(self, root=None, min_path=5, max_path=100,
                 max_met_degree=40, seed=0):
        root = root or os.environ.get("PATHWAY_DATA", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "ecoli_raw"))
        self.rng = np.random.default_rng(seed)
        nodes = pd.read_csv(f"{root}/nodes.csv")
        edges = pd.read_csv(f"{root}/edges.csv")
        genes = nodes[nodes["type"] == "gene"].reset_index(drop=True)
        self.gene_ids = list(genes.id)
        self.gi = {g: i for i, g in enumerate(self.gene_ids)}
        self.n = len(self.gene_ids)

        # ---------------- node features
        def tb(s): return s.astype(str).str.lower().isin(["true", "1", "yes"]).values.astype(np.float32)
        def num(s, log=False):
            v = pd.to_numeric(s, errors="coerce").values.astype(np.float32)
            miss = np.isnan(v).astype(np.float32)
            v = np.nan_to_num(v, nan=0.0)
            if log: v = np.log1p(np.clip(v, 0, None))
            sd = v[v != 0].std() if (v != 0).any() else 1.0
            return np.stack([(v - v.mean()) / (sd + 1e-6), miss], 1)
        cog = genes.cog.fillna("none")
        top = [c for c, _ in collections.Counter(cog).most_common(18)]
        cog1h = np.stack([(cog == c).values.astype(np.float32) for c in top], 1)
        self.X = np.concatenate([
            tb(genes.essential)[:, None], tb(genes.in_metabolic_model)[:, None],
            tb(genes.in_iML1515)[:, None], genes.is_regulator.notna().values.astype(np.float32)[:, None],
            num(genes.median_log_tpm), num(genes.proteomics_schmidt, log=True),
            num(genes.length, log=True), num(genes.degree, log=True), cog1h], 1).astype(np.float32)

        # ---------------- edge index per type
        self.edges = {}
        present = set(edges["type"].unique())
        for t in EVIDENCE + [x for x in EVIDENCE_V2 if x in present]:
            e = edges[edges["type"] == t]
            src = [self.gi[s] for s in e.src if s in self.gi]
            dst = [self.gi[d] for d in e.dst if d in self.gi]
            m = min(len(src), len(dst))
            keep = [(s, d) for s, d in zip(e.src, e.dst) if s in self.gi and d in self.gi]
            ei = np.array([[self.gi[s] for s, d in keep], [self.gi[d] for s, d in keep]], dtype=np.int64)
            w = e[[s in self.gi and d in self.gi for s, d in zip(e.src, e.dst)]].weight.fillna(1.0).values.astype(np.float32)
            directed = str(e.directed.iloc[0]).lower() == "true" if len(e) else False
            if not directed and ei.size:
                ei = np.concatenate([ei, ei[::-1]], 1); w = np.concatenate([w, w])
            self.edges[t] = (ei, np.abs(w))

        # ---------------- GPR projected to gene-gene through shared metabolites (flagged leaky)
        pc = edges[edges["type"].isin(["produces", "consumes"])]
        met2g = collections.defaultdict(set)
        for s, d in zip(pc.src, pc.dst):
            if s in self.gi: met2g[d].add(self.gi[s])
        pairs = set()
        for met, gs in met2g.items():
            if len(gs) > max_met_degree: continue          # skip hub metabolites
            gs = sorted(gs)
            for a in range(len(gs)):
                for b in range(a + 1, len(gs)):
                    pairs.add((gs[a], gs[b]))
        if pairs:
            ei = np.array(sorted(pairs), dtype=np.int64).T
            ei = np.concatenate([ei, ei[::-1]], 1)
            self.edges["gpr_shared_metabolite"] = (ei, np.ones(ei.shape[1], dtype=np.float32))
        else:
            self.edges["gpr_shared_metabolite"] = (np.zeros((2, 0), np.int64), np.zeros(0, np.float32))

        # ---------------- labels: KEGG pathways, global maps removed
        kg = pd.read_csv(f"{root}/labels_kegg.csv")
        mp = kg[kg.database == "KEGG_pathway"]
        sz = mp.groupby("kegg_id").gene_id.nunique()
        keep_p = set(sz[(sz >= min_path) & (sz <= max_path)].index)
        self.path_genes = {p: sorted({self.gi[g] for g in grp.gene_id if g in self.gi})
                           for p, grp in mp[mp.kegg_id.isin(keep_p)].groupby("kegg_id")}
        self.path_genes = {p: g for p, g in self.path_genes.items() if len(g) >= min_path}
        self.gene_paths = collections.defaultdict(set)
        for p, gs in self.path_genes.items():
            for g in gs: self.gene_paths[g].add(p)
        self.labelled = sorted(self.gene_paths)

    # ------------------------------------------------------------------ splits
    def split_pathways(self, frac_test=0.2, frac_val=0.1):
        ps = sorted(self.path_genes); self.rng.shuffle(ps)
        nt = int(len(ps) * frac_test); nv = int(len(ps) * frac_val)
        return {"test": set(ps[:nt]), "val": set(ps[nt:nt + nv]), "train": set(ps[nt + nv:])}

    def _pairs_in(self, paths):
        out = set()
        for p in paths:
            gs = self.path_genes[p]
            for i in range(len(gs)):
                for j in range(i + 1, len(gs)):
                    out.add((gs[i], gs[j]))
        return out

    def make_pairs(self, split, n_neg_per_pos=1, hard_frac=0.5):
        """Positives from this split's pathways, minus any pair that co-occurs in a TRAIN pathway.
        Negatives: hard (joined by an evidence edge, no shared pathway) and random."""
        tr = self._pairs_in(split["train"])
        data = {}
        # adjacency over evidence types only, for hard negatives
        adj = set()
        for t in EVIDENCE:
            ei, _ = self.edges[t]
            for s, d in zip(ei[0], ei[1]):
                adj.add((int(min(s, d)), int(max(s, d))))
        for name in ("train", "val", "test"):
            pos = self._pairs_in(split[name])
            if name != "train":
                pos = pos - tr                               # never score a pair the model saw as positive
            pos = sorted(pos)
            genes = sorted({g for p in split[name] for g in self.path_genes[p]})
            def shares(a, b): return bool(self.gene_paths[a] & self.gene_paths[b])
            n_hard = int(len(pos) * n_neg_per_pos * hard_frac)
            cand = [p for p in adj if p[0] in self.gene_paths and p[1] in self.gene_paths and not shares(*p)]
            self.rng.shuffle(cand); hard = cand[:n_hard]
            n_rand = len(pos) * n_neg_per_pos - len(hard); rnd = []
            tries = 0
            while len(rnd) < n_rand and tries < n_rand * 60:
                a, b = int(self.rng.choice(genes)), int(self.rng.choice(genes)); tries += 1
                if a != b and not shares(a, b): rnd.append((min(a, b), max(a, b)))
            data[name] = {"pos": pos, "neg_hard": hard, "neg_random": rnd}
        return data

    def summary(self):
        print("genes %d | node features %d | labelled genes %d | pathways %d" % (
            self.n, self.X.shape[1], len(self.labelled), len(self.path_genes)))
        for t in ALL_TYPES:
            ei, _ = self.edges[t]
            print("   %-24s %7d directed edges (%s)" % (t, ei.shape[1], "LEAKY" if t in LEAKY else "evidence"))
