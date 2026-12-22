"""Build data/ecoli_v3 = data/ecoli_v2 + looser co-fitness layers + GO biological-process labels.

Edges added (same columns as edges.csv):
  cofit_loose   genes with |fit| > 0.7 and |t| > 3.5 somewhere; top 10 partners with r >= 0.4
  cofit_all     every gene with fitness data (no phenotype filter); top 10 partners with r >= 0.4
  (`cofitness` from v2 = |fit| > 1, |t| > 4, r >= 0.5 is kept unchanged)

Labels added: labels_go_bp.csv (gene_id, term, name, n_genes) — GO biological process from GOA
(18.E_coli_MG1655.goa) with EXPERIMENTAL or author/curator evidence only, propagated to ancestors
(is_a, part_of) and restricted to terms with 5-100 genes, like the KEGG maps.
  kept      EXP, IDA, IMP, TAS, IC
  excluded  IEA, IBA, ISS, ISO, ISA, ISM, IGC, RCA   inferred from sequence/orthology/phylogeny, which
                                                     would share a basis with the genomic-context layers
            IEP, HEP                                 inferred from expression (circular with co-expression)
            IGI, HGI, IPI                            inferred from genetic / physical interactions
                                                     (circular with those layers)
            NAS                                      non-traceable author statement

    python -I build_graph_v3.py --raw ../data/raw_v2 --base ../data/ecoli_v2 --out ../data/ecoli_v3
"""
from __future__ import annotations
import argparse, collections, json, os, shutil, sys
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_graph_v2 import Ids, knn_corr, COLS, log   # noqa: E402

KEEP_EV = {"EXP", "IDA", "IMP", "TAS", "IC"}


def cofit_variant(raw, ids, fit_thr, t_thr, rmin, typ):
    d = os.path.join(raw, "fitness")
    fit = pd.read_csv(os.path.join(d, "fit_logratios_good.tab"), sep="\t")
    t = pd.read_csv(os.path.join(d, "fit_t.tab"), sep="\t")
    exps = [c for c in fit.columns[4:] if c in t.columns]
    T = t.set_index("locusId").loc[fit.locusId, exps].values.astype(float)
    F = fit[exps].values.astype(float)
    keep = ((np.abs(F) > fit_thr) & (np.abs(T) > t_thr)).any(1) if fit_thr is not None else np.ones(len(F), bool)
    b = np.array([ids.resolve(s) for s in fit.sysName])
    keep &= np.array([x is not None for x in b])
    log("  %s: %d genes kept (phenotype filter %s)" % (typ, keep.sum(), "|fit|>%s,|t|>%s" % (fit_thr, t_thr) if fit_thr else "none"))
    return knn_corr(np.nan_to_num(F[keep]), list(b[keep]), 10, rmin, "Price2018 Fitness Browser (Keio RB-TnSeq)", typ)


def go_labels(raw, nodes):
    # ontology: is_a + part_of parents, biological_process only
    parents, name, ns, cur = collections.defaultdict(set), {}, {}, None
    for line in open(os.path.join(raw, "go", "go-basic.obo")):
        line = line.rstrip("\n")
        if line == "[Term]":
            cur = None
        elif line.startswith("id: GO:"):
            cur = line[4:]
        elif cur and line.startswith("name: "):
            name[cur] = line[6:]
        elif cur and line.startswith("namespace: "):
            ns[cur] = line[11:]
        elif cur and line.startswith("is_a: "):
            parents[cur].add(line[6:16])
        elif cur and line.startswith("relationship: part_of "):
            parents[cur].add(line[22:32])
        elif line.startswith("[Typedef]"):
            cur = None
    anc_cache = {}

    def anc(t):
        if t not in anc_cache:
            s = {t}
            for p in parents.get(t, ()):
                s |= anc(p)
            anc_cache[t] = s
        return anc_cache[t]

    g = nodes[nodes.type == "gene"]
    uni = {u: i for i, u in zip(g.id, g.uniprot) if isinstance(u, str)}
    gaf = pd.read_csv(os.path.join(raw, "go", "18.E_coli_MG1655.goa"), sep="\t", comment="!", header=None, dtype=str)
    gaf = gaf[(gaf[8] == "P") & gaf[6].isin(KEEP_EV) & ~gaf[3].fillna("").str.contains("NOT")]
    gene_terms = collections.defaultdict(set)
    for acc, term in zip(gaf[1], gaf[4]):
        b = uni.get(acc)
        if b:
            gene_terms[b] |= {x for x in anc(term) if ns.get(x) == "biological_process"}
    term_genes = collections.defaultdict(set)
    for b, ts in gene_terms.items():
        for t in ts:
            term_genes[t].add(b)
    rows = [(b, t, name.get(t, ""), len(gs)) for t, gs in term_genes.items() if 5 <= len(gs) <= 100 for b in sorted(gs)]
    df = pd.DataFrame(rows, columns=["gene_id", "term", "name", "n_genes"])
    log("  GO-BP (experimental evidence): %d genes annotated, %d terms of 5-100 genes, %d labelled genes" % (
        len(gene_terms), df.term.nunique(), df.gene_id.nunique()))
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True); ap.add_argument("--base", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    nodes = pd.read_csv(os.path.join(a.base, "nodes.csv"))
    edges = pd.read_csv(os.path.join(a.base, "edges.csv"), low_memory=False)
    ids = Ids(nodes)
    new = cofit_variant(a.raw, ids, 0.7, 3.5, 0.4, "cofit_loose") + cofit_variant(a.raw, ids, None, None, 0.4, "cofit_all")
    edges = pd.concat([edges, pd.DataFrame(new).reindex(columns=COLS)], ignore_index=True)
    edges.to_csv(os.path.join(a.out, "edges.csv"), index=False)
    for f in ("nodes.csv", "labels_kegg.csv", "README.md"):
        shutil.copy(os.path.join(a.base, f), os.path.join(a.out, f))
    go = go_labels(a.raw, nodes)
    go.to_csv(os.path.join(a.out, "labels_go_bp.csv"), index=False)
    summ = json.load(open(os.path.join(a.base, "summary.json")))
    for t in ("cofit_loose", "cofit_all"):
        g = edges[edges.type == t]
        summ["edges_by_type"][t] = int(len(g)); summ["genes_touched"][t] = len(set(g.src) | set(g.dst))
    summ["go_bp_labels"] = {"terms": int(go.term.nunique()), "genes": int(go.gene_id.nunique()), "evidence": sorted(KEEP_EV)}
    json.dump(summ, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    with open(os.path.join(a.out, "README.md"), "a") as f:
        f.write("\n## v3 additions (build_graph_v3.py)\n\n" + __doc__.split("\n", 1)[1])
    log("wrote", a.out)


if __name__ == "__main__":
    main()
