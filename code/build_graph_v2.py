"""Build data/ecoli_v2: the E. coli K-12 evidence graph extended with eight new evidence layers.

Reads   data/ecoli_raw/{nodes,edges,labels_kegg}.csv      the original graph (copied unchanged)
        data/raw_v2/...                                    raw downloads (see README written below)
Writes  data/ecoli_v2/{nodes,edges,labels_kegg}.csv, summary.json, README.md

New edge types (all gene-gene, undirected; `evidence` column = measured | genomic):

  cofitness           RB-TnSeq mutant fitness, Keio library (Price et al. 2018, Fitness Browser
                      supplement). Pearson r of fitness profiles across experiments, genes with at least
                      one significant phenotype (|fit| > 1 and |t| > 4); each gene keeps its 10 best
                      partners with r >= 0.5.                                              measured
  metabolome_sim      Knockout metabolomics (Fuhrer et al. 2017, Dataset EV4): for ~1,275 mostly
                      uncharacterised genes, the partner genes whose knockout metabolome is most similar
                      (CLR index). Kept: CLR >= 4.0, top 20 per query.                    measured
  ppi_physical        Physical protein interactions: BioGRID 4.4.246 physical systems (AP-MS, Y2H,
                      co-fractionation, ...) for MG1655/W3110/K-12, union STRING v12 `experimental`
                      channel >= 400.                                                      measured
  genetic_interaction BioGRID genetic systems (eSGA / GIANT-coli: synthetic lethality, suppression,
                      positive/negative genetic). sign: -1 aggravating, +1 alleviating.   measured
  coabundance         Protein co-abundance (Schmidt et al. 2016, Table S6): Pearson r of log10
                      copies/cell over 22 conditions; top 10 partners with r >= 0.9.      measured
  srna_cotarget       RIL-seq sRNA-mRNA chimeras (Melamed et al. 2016, summary table, 3 conditions):
                      sRNAs are not gene nodes, so two mRNAs targeted by the same sRNA are linked,
                      weight 1/(targets of that sRNA - 1) so hub sRNAs do not dominate.  measured
  gc_neighborhood     STRING v12 genomic-context channels, score >= 400. Computed from conserved
  gc_fusion           gene order, gene fusions and phylogenetic co-occurrence across genomes
  gc_cooccurrence     (eggNOG orthology, not KEGG).                                       genomic

Deliberately NOT added (see README): LiP-MS protein-metabolite binding (Piazza 2018, not open access),
AlphaFold-Multimer complexes (no curated proteome-wide release), 13C fluxomics (reaction-level: mapping
to genes needs the curated GPR rules, the leakage we are trying to avoid).

    python -I build_graph_v2.py --raw ../data/raw_v2 --base ../data/ecoli_raw --out ../data/ecoli_v2
"""
from __future__ import annotations
import argparse, collections, glob, gzip, html, json, os, re, shutil, zipfile
import numpy as np, pandas as pd

COLS = ["src", "dst", "type", "directed", "weight", "sign", "source", "evidence", "regulator", "reaction"]


def log(*a):
    print(*a, flush=True)


class Ids:
    """b-number resolution from names, synonyms and UniProt accessions (gene nodes only)"""
    def __init__(self, nodes):
        g = nodes[nodes.type == "gene"]
        self.genes = set(g.id)
        self.name = {}
        for i, n in zip(g.id, g.name):
            if isinstance(n, str):
                self.name.setdefault(n.lower(), i)
        self.uni = {u: i for i, u in zip(g.id, g.uniprot) if isinstance(u, str)}
        self.jw = {}

    def add_jw(self, raw):
        """Keio JW id -> b-number from Fuhrer 2017 Table EV1A (BioGRID synonyms carry JW ids, and
        BioGRID symbols are often outdated names: dipZ = dsbD, yaeT = bamA, rfaC = waaC)"""
        import openpyxl
        p = glob.glob(os.path.join(raw, "fuhrer", "x", "*-s002.xlsx"))[0]
        ws = openpyxl.load_workbook(p, read_only=True, data_only=True)["Table EV1A"]
        for r in ws.iter_rows(min_row=5, values_only=True):
            if r and r[1] and r[2] and re.fullmatch(r"b\d{4}", str(r[2])) and str(r[2]) in self.genes:
                for jw in re.split(r"[^A-Za-z0-9]+", str(r[1])):
                    if jw.startswith("JW"):
                        self.jw[jw] = str(r[2])
        log("  JW -> b-number map: %d entries" % len(self.jw))

    def resolve(self, *cands):
        for c in cands:
            if not isinstance(c, str) or not c or c == "-":
                continue
            for tok in re.split(r"[|;,]", c):
                tok = tok.strip()
                if re.fullmatch(r"b\d{4}", tok) and tok in self.genes:
                    return tok
                if tok.lower() in self.name:
                    return self.name[tok.lower()]
                if tok in self.jw:
                    return self.jw[tok]
        return None


def knn_corr(X, ids, k, rmin, src, typ):
    """Pearson r between rows of X; each row keeps its k best partners with r >= rmin. Undirected pairs."""
    X = X - X.mean(1, keepdims=True)
    X = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
    C = X @ X.T
    np.fill_diagonal(C, -np.inf)
    pairs = {}
    for i in range(len(ids)):
        top = np.argpartition(-C[i], min(k, len(ids) - 1))[:k]
        for j in top:
            r = C[i, j]
            if r >= rmin:
                a, b = sorted((ids[i], ids[j]))
                pairs[(a, b)] = max(pairs.get((a, b), -1), float(r))
    return [dict(src=a, dst=b, type=typ, directed=False, weight=round(r, 4), sign=1.0, source=src,
                 evidence="measured") for (a, b), r in pairs.items()]


# ---------------------------------------------------------------------------------------------- 1
def cofitness(raw, ids):
    d = os.path.join(raw, "fitness")
    fit = pd.read_csv(os.path.join(d, "fit_logratios_good.tab"), sep="\t")
    t = pd.read_csv(os.path.join(d, "fit_t.tab"), sep="\t")
    exps = [c for c in fit.columns[4:] if c in t.columns]
    t = t.set_index("locusId").loc[fit.locusId, exps]
    F, T = fit[exps].values.astype(float), t.values.astype(float)
    keep = ((np.abs(F) > 1) & (np.abs(T) > 4)).any(1)
    b = np.array([ids.resolve(s) for s in fit.sysName])
    keep &= np.array([x is not None for x in b])
    log("  cofitness: %d genes x %d experiments; %d genes with a significant phenotype" % (len(F), len(exps), keep.sum()))
    return knn_corr(np.nan_to_num(F[keep]), list(b[keep]), 10, 0.5, "Price2018 Fitness Browser (Keio RB-TnSeq)", "cofitness")


# ---------------------------------------------------------------------------------------------- 2
def metabolome(raw, ids):
    z = zipfile.ZipFile(glob.glob(os.path.join(raw, "fuhrer", "x", "*-s004.zip"))[0])
    rows, nq = {}, 0
    for n in z.namelist():
        m = re.fullmatch(r"details/data_(.+)\.html", n)
        if not m:
            continue
        q = ids.resolve(html.unescape(m.group(1)))
        if q is None:
            continue
        txt = z.read(n).decode("latin-1")
        blk = txt.split('name="clr"', 1)[-1].split("<H3>", 1)[0]
        hits = re.findall(r"<TR><TD>([^<]+)<TD>([-\d.]+)", blk)
        nq += 1
        for name, s in hits[:20]:
            s = float(s); p = ids.resolve(name.strip())
            if p is None or p == q or s < 4.0:
                continue
            a, b = sorted((q, p))
            rows[(a, b)] = max(rows.get((a, b), 0), s)
    log("  metabolome_sim: %d query genes, %d pairs (CLR >= 4)" % (nq, len(rows)))
    return [dict(src=a, dst=b, type="metabolome_sim", directed=False, weight=round(s / 10, 3), sign=1.0,
                 source="Fuhrer2017 Keio metabolomics (EV4 CLR)", evidence="measured") for (a, b), s in rows.items()]


# ---------------------------------------------------------------------------------------------- 3,4
ECOLI_TAX = {"511145", "316407", "83333", "562"}


def biogrid(raw, ids):
    phys, gen, unres = {}, {}, 0
    # BioGRID's W3110 rows carry only (often outdated) symbols and no synonyms; its MG1655 rows pair each
    # b-number with its symbol and synonyms. Harvest an alias -> b-number map from those, unambiguous only.
    alias = collections.defaultdict(set)
    for f in glob.glob(os.path.join(raw, "biogrid", "x", "*Escherichia_coli_K12_MG1655*.tab3.txt")):
        df = pd.read_csv(f, sep="\t", dtype=str, low_memory=False)
        for s_ in "AB":
            for sysn, sym, syn in zip(df["Systematic Name Interactor " + s_], df["Official Symbol Interactor " + s_],
                                      df["Synonyms Interactor " + s_]):
                if isinstance(sysn, str) and re.fullmatch(r"b\d{4}", sysn) and sysn in ids.genes:
                    for tok in [sym] + (syn.split("|") if isinstance(syn, str) else []):
                        if isinstance(tok, str) and tok and tok != "-":
                            alias[tok.lower()].add(sysn)
    # NCBI gene_info (MG1655): LocusTag = b-number, Symbol + Synonyms carry the historical names
    for f in glob.glob(os.path.join(raw, "ncbi", "*MG1655*.gene_info.gz")):
        gi_ = pd.read_csv(f, sep="\t", dtype=str)
        for lt, sym, syn in zip(gi_["LocusTag"], gi_["Symbol"], gi_["Synonyms"]):
            if isinstance(lt, str) and lt in ids.genes:
                for tok in [sym] + (syn.split("|") if isinstance(syn, str) else []):
                    if isinstance(tok, str) and tok and tok != "-":
                        alias[tok.lower()].add(lt)
    added = 0
    for k, v in alias.items():
        if len(v) == 1 and k not in ids.name:
            ids.name[k] = next(iter(v)); added += 1
    log("  BioGRID alias map: %d outdated names / synonyms added" % added)
    for f in sorted(glob.glob(os.path.join(raw, "biogrid", "x", "*Escherichia_coli_K12*.tab3.txt"))):
        if "MC4100" in f:
            continue
        df = pd.read_csv(f, sep="\t", dtype=str, low_memory=False)
        ok = df["Organism ID Interactor A"].isin(ECOLI_TAX) & df["Organism ID Interactor B"].isin(ECOLI_TAX)
        for _, r in df[ok].iterrows():
            a = ids.resolve(r["Systematic Name Interactor A"], r["Official Symbol Interactor A"], r["Synonyms Interactor A"])
            b = ids.resolve(r["Systematic Name Interactor B"], r["Official Symbol Interactor B"], r["Synonyms Interactor B"])
            if a is None or b is None:
                unres += 1; continue
            if a == b:
                continue
            a, b = sorted((a, b)); sysn = r["Experimental System"]
            if r["Experimental System Type"] == "physical":
                phys.setdefault((a, b), set()).add(sysn)
            else:
                s = -1.0 if re.search(r"Negative|Lethality|Growth Defect|Enhancement", sysn) else 1.0
                gen.setdefault((a, b), []).append(s)
    log("  BioGRID: %d physical pairs, %d genetic pairs, %d rows unresolved" % (len(phys), len(gen), unres))
    return phys, gen


def string_channels(raw, ids, thr=400):
    out = collections.defaultdict(dict)
    with gzip.open(os.path.join(raw, "string", "string_links.txt.gz"), "rt") as f:
        head = f.readline().split(); ci = {c: i for i, c in enumerate(head)}
        for line in f:
            p = line.split()
            a, b = p[0].split(".", 1)[1], p[1].split(".", 1)[1]
            if a >= b or a not in ids.genes or b not in ids.genes:      # each pair listed twice
                continue
            for ch in ("experimental", "neighborhood", "fusion", "cooccurence"):
                s = int(p[ci[ch]])
                if s >= thr:
                    out[ch][(a, b)] = s / 1000
    log("  STRING (>= %d): %s" % (thr, {k: len(v) for k, v in out.items()}))
    return out


# ---------------------------------------------------------------------------------------------- 6
def coabundance(raw, ids):
    import openpyxl
    p = glob.glob(os.path.join(raw, "schmidt", "x", "*Supplementary_tables.xlsx"))[0]
    ws = openpyxl.load_workbook(p, read_only=True, data_only=True)["Table S6"]
    rows = list(ws.iter_rows(min_row=4, values_only=True))
    X, b = [], []
    for r in rows:
        g = ids.resolve(r[74] if len(r) > 74 else None, r[2], ids.uni.get(r[0]) if r[0] else None)
        v = r[7:29]
        if g is None or any(x is None or not isinstance(x, (int, float)) for x in v):
            continue
        X.append(np.log10(np.maximum(np.array(v, float), 1.0))); b.append(g)
    X = np.array(X)
    good = X.std(1) > 0.05
    log("  coabundance: %d proteins x 22 conditions (%d varying)" % (len(b), good.sum()))
    return knn_corr(X[good], [g for g, k in zip(b, good) if k], 10, 0.9, "Schmidt2016 proteome (Table S6)", "coabundance")


# ---------------------------------------------------------------------------------------------- 7
def rilseq(raw, ids):
    import openpyxl
    ws = openpyxl.load_workbook(os.path.join(raw, "rilseq", "x", "mmc3.xlsx"), read_only=True, data_only=True)["Summary table"]
    tg = collections.defaultdict(set)
    for r in ws.iter_rows(min_row=4, values_only=True):
        if not r or r[0] is None:
            continue
        n1, n2, a1, a2 = str(r[0]), str(r[1]), str(r[2]), str(r[3])
        for s, sa, t, ta in ((n1, a1, n2, a2), (n2, a2, n1, a1)):
            if sa == "sRNA" and (ta == "CDS" or ta.endswith("UTR")):
                g = ids.resolve(t.split(".")[0])
                if g is not None:
                    tg[s.split(".")[0]].add(g)
    pairs = {}
    big = sorted((len(v), k) for k, v in tg.items() if len(v) > 50)
    log("  RIL-seq: dropping %d hub sRNAs with > 50 targets (cliques carry no pathway-specific signal): %s" % (len(big), big))
    for s, gs in tg.items():
        gs = sorted(gs)
        if len(gs) < 2 or len(gs) > 50:
            continue
        w = 1.0 / (len(gs) - 1)
        for i in range(len(gs)):
            for j in range(i + 1, len(gs)):
                pairs[(gs[i], gs[j])] = pairs.get((gs[i], gs[j]), 0) + w
    log("  RIL-seq: %d sRNAs with >= 2 mRNA targets, %d target-target pairs" % (sum(len(v) > 1 for v in tg.values()), len(pairs)))
    return [dict(src=a, dst=b, type="srna_cotarget", directed=False, weight=round(min(w, 1.0), 4), sign=1.0,
                 source="Melamed2016 RIL-seq (shared sRNA)", evidence="measured") for (a, b), w in pairs.items()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True); ap.add_argument("--base", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    nodes = pd.read_csv(os.path.join(a.base, "nodes.csv"))
    base = pd.read_csv(os.path.join(a.base, "edges.csv"))
    ids = Ids(nodes)
    ids.add_jw(a.raw)
    new = []
    log("building new layers")
    new += cofitness(a.raw, ids)
    new += metabolome(a.raw, ids)
    phys, gen = biogrid(a.raw, ids)
    st = string_channels(a.raw, ids)
    ppi = {k: 1.0 for k in phys}
    for k, s in st["experimental"].items():
        ppi[k] = max(ppi.get(k, 0), s)
    src = lambda k: "+".join(x for x, c in (("BioGRID", k in phys), ("STRING-exp", k in st["experimental"])) if c)
    new += [dict(src=a_, dst=b_, type="ppi_physical", directed=False, weight=round(w, 3), sign=1.0, source=src((a_, b_)),
                 evidence="measured", reaction=";".join(sorted(phys.get((a_, b_), [])))) for (a_, b_), w in ppi.items()]
    new += [dict(src=a_, dst=b_, type="genetic_interaction", directed=False, weight=1.0,
                 sign=float(np.sign(np.mean(s)) or 0.0), source="BioGRID genetic", evidence="measured") for (a_, b_), s in gen.items()]
    for ch, typ in (("neighborhood", "gc_neighborhood"), ("fusion", "gc_fusion"), ("cooccurence", "gc_cooccurrence")):
        new += [dict(src=a_, dst=b_, type=typ, directed=False, weight=s, sign=1.0, source="STRING12 " + ch,
                     evidence="genomic") for (a_, b_), s in st[ch].items()]
    new += coabundance(a.raw, ids)
    new += rilseq(a.raw, ids)

    new = pd.DataFrame(new).reindex(columns=COLS)
    edges = pd.concat([base, new], ignore_index=True)
    edges.to_csv(os.path.join(a.out, "edges.csv"), index=False)
    for f in ("nodes.csv", "labels_kegg.csv"):
        shutil.copy(os.path.join(a.base, f), os.path.join(a.out, f))

    labelled = set(pd.read_csv(os.path.join(a.base, "labels_kegg.csv")).gene_id)
    summ = {"edges_by_type": {}, "genes_touched": {}, "labelled_genes_touched": {}}
    for t, g in edges.groupby("type"):
        touched = (set(g.src) | set(g.dst)) & ids.genes
        summ["edges_by_type"][t] = int(len(g))
        summ["genes_touched"][t] = len(touched)
        summ["labelled_genes_touched"][t] = len(touched & labelled)
    summ["evidence_class"] = {
        "measured": ["co_expressed", "perturbation_affects", "cofitness", "metabolome_sim", "ppi_physical",
                     "genetic_interaction", "coabundance", "srna_cotarget"],
        "genomic": ["same_operon", "gc_neighborhood", "gc_fusion", "gc_cooccurrence"],
        "curated": ["regulates", "complex_subunit", "produces", "consumes"]}
    json.dump(summ, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    log("\nedge type              edges   genes  labelled genes")
    for t in summ["edges_by_type"]:
        log("  %-20s %7d %7d %7d" % (t, summ["edges_by_type"][t], summ["genes_touched"][t], summ["labelled_genes_touched"][t]))
    log("wrote", a.out)


if __name__ == "__main__":
    main()
