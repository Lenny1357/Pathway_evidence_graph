"""Report for round 4 (data/ecoli_v3): the three follow-up steps.

  1  drop sRNA co-targets and knockout-metabolome similarity        NONCUR_v2 vs NONCUR_C
  2  looser co-fitness cut-offs                                     cofitness vs cofit_loose vs cofit_all
  3  does co-occurrence hold up with non-KEGG labels and on poorly characterised genes?
       GO-BP (experimental evidence) labels, and `tr_y`: test-train queries restricted to y-named genes

Reads results/fast_results_v5.json, results/gat_v5/*.json; writes results/report_v5.txt.
    PATHWAY_DATA=../data/ecoli_v3 python compare_v5.py --results ../results
"""
from __future__ import annotations
import os, sys, json, glob, argparse, collections
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from harness import Data, SHORT, GROUPS_V5   # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--results", default=os.path.join(HERE, "..", "results"))
a = ap.parse_args()
RES, OUT = a.results, []
LABS = (("all", "kegg", "KEGG maps"), ("go", "go", "GO-BP, experimental evidence"))


def say(s=""):
    print(s); OUT.append(s)


FAST = collections.defaultdict(dict)
for r in json.load(open(os.path.join(RES, "fast_results_v5.json"))):
    FAST[(r["labels"], r["method"], r["config"])][r["split"]] = r
GAT = collections.defaultdict(dict)
for f in glob.glob(os.path.join(RES, "gat_v5", "*.json")):
    if not os.path.basename(f).startswith("_"):
        r = json.load(open(f)); GAT[r["name"]][r["split"]] = r


def v(runs, key, ev="tt", m="auprc"):
    return {s: r[ev][m] for s, r in runs.get(key, {}).items() if ev in r}


def ms(d, w=5):
    x = np.array(list(d.values()), float)
    return ("%.3f±%.3f" % (x.mean(), x.std())) if len(x) else "  -  "


def pdiff(x, y):
    ks = sorted(set(x) & set(y))
    if not ks:
        return "        n/a          "
    d = np.array([y[k] - x[k] for k in ks])
    return "%+.3f±%.3f (%d/%d up)" % (d.mean(), d.std(), int((d > 0).sum()), len(ks))


def F(lab, m, cfg):
    return FAST, (lab, m, cfg)


def G(tag, cfg):
    return GAT, "v5 %s %s" % (tag, cfg)


say("=" * 118)
say("ROUND 4 — data/ecoli_v3: cleaned evidence set, co-fitness cut-offs, co-occurrence check (5 node splits)")
say("GAT configs loaded: %d | fast configs: %d" % (len(GAT), len({k[2] for k in FAST})))

# ------------------------------------------------------------------------------------------ 1
say("\n1  DROP sRNA CO-TARGETS AND KNOCKOUT-METABOLOME — NONCUR_v2 (with them) -> NONCUR_C (without), paired AUPRC")
for lab, tag, nice in LABS:
    for ev in ("tt", "tr"):
        say("   %-5s %s  LPw %s -> %s  %s | GAT %s -> %s  %s" % (
            tag, ev, ms(v(*F(lab, "LPw", "NONCUR_v2"), ev)), ms(v(*F(lab, "LPw", "NONCUR_C"), ev)),
            pdiff(v(*F(lab, "LPw", "NONCUR_v2"), ev), v(*F(lab, "LPw", "NONCUR_C"), ev)),
            ms(v(*G(tag, "NONCUR_v2"), ev)), ms(v(*G(tag, "NONCUR_C"), ev)),
            pdiff(v(*G(tag, "NONCUR_v2"), ev), v(*G(tag, "NONCUR_C"), ev))))

# ------------------------------------------------------------------------------------------ 0 (layer precision per label set)
DATA = {lab: Data(lab) for lab, _, _ in LABS}


def precision(data, t):
    ei, _ = data.edges[t]; lab_ = set(data.labelled); gp = data.gene_paths
    pr = {(min(x, y), max(x, y)) for x, y in zip(ei[0].tolist(), ei[1].tolist()) if x != y and x in lab_ and y in lab_}
    genes = set(ei[0].tolist()) | set(ei[1].tolist())
    return (np.mean([bool(gp[x] & gp[y]) for x, y in pr]) if pr else float("nan")), len(pr), len(genes), len(genes & lab_)


BASE = {}
for lab, data in DATA.items():
    rng = np.random.default_rng(0); L = np.array(data.labelled)
    i, j = rng.integers(0, len(L), 200000), rng.integers(0, len(L), 200000); m = i != j
    BASE[lab] = np.mean([bool(data.gene_paths[int(x)] & data.gene_paths[int(y)]) for x, y in zip(L[i[m]], L[j[m]])])

# ------------------------------------------------------------------------------------------ 2
say("\n2  CO-FITNESS CUT-OFFS — coverage, edge precision (enrichment over base rate) and value alone / in groups")
say("   %-12s %7s %10s | %-28s | %-28s | %-12s %-12s" % ("layer", "genes", "lab.genes", "KEGG: lab.pairs prec enr", "GO: lab.pairs prec enr",
                                                  "LP kegg tt", "LP go tt"))
for t in ("cofitness", "cofit_loose", "cofit_all"):
    pk, nk, ng, lk = precision(DATA["all"], t); pg, ngo, _, lg = precision(DATA["go"], t)
    say("   %-12s %7d %5d/%-4d | %8d %.3f %5.1fx       | %8d %.3f %5.1fx       | %-12s %-12s" % (
        SHORT[t], ng, lk, lg, nk, pk, pk / BASE["all"], ngo, pg, pg / BASE["go"],
        ms(v(*F("all", "LP", "single:" + SHORT[t]))), ms(v(*F("go", "LP", "single:" + SHORT[t])))))
say("   (lab.genes = KEGG-labelled / GO-labelled genes touched)")
for lab, tag, nice in LABS:
    for grp in ("MEAS_C", "NONCUR_C"):
        for var in ("cofit_loose", "cofit_all"):
            x, y = grp, "%s+%s" % (grp, var)
            say("   %-5s %-9s cofitness -> %-12s LPw tt %s tr %s | GAT tt %s tr %s" % (
                tag, grp, var, pdiff(v(*F(lab, "LPw", x)), v(*F(lab, "LPw", y))),
                pdiff(v(*F(lab, "LPw", x), "tr"), v(*F(lab, "LPw", y), "tr")),
                pdiff(v(*G(tag, x)), v(*G(tag, y))), pdiff(v(*G(tag, x), "tr"), v(*G(tag, y), "tr"))))

# ------------------------------------------------------------------------------------------ 3
say("\n3  CO-OCCURRENCE AND THE OTHER LAYERS UNDER GO LABELS")
say("   base rate (random labelled pair shares a term): KEGG %.3f  GO %.3f" % (BASE["all"], BASE["go"]))
say("   labelled genes: KEGG %d, GO %d; y-named among them: KEGG %d, GO %d" % (
    len(DATA["all"].labelled), len(DATA["go"].labelled), len(set(DATA["all"].labelled) & DATA["all"].ygenes),
    len(set(DATA["go"].labelled) & DATA["go"].ygenes)))
say("\n   a) each layer alone: edge enrichment and LP AUPRC test-test, KEGG vs GO (sorted by GO enrichment)")
say("   %-14s %-10s %-10s %-12s %-12s" % ("layer", "enr KEGG", "enr GO", "LP tt KEGG", "LP tt GO"))
rows = []
for t in [x for x in DATA["all"].edges if x in SHORT and x not in ("cofit_loose", "cofit_all")]:
    pk = precision(DATA["all"], t)[0]; pg = precision(DATA["go"], t)[0]
    rows.append((pg / BASE["go"], t, pk / BASE["all"]))
for eg, t, ek in sorted(rows, key=lambda z: -np.nan_to_num(z[0])):
    say("   %-14s %8.1fx %8.1fx  %-12s %-12s" % (SHORT[t], ek, eg, ms(v(*F("all", "LP", "single:" + SHORT[t]))),
                                              ms(v(*F("go", "LP", "single:" + SHORT[t])))))

say("\n   b) groups, AUPRC tt | tr — KEGG vs GO")
say("   %-22s %-26s %-26s %-26s %-26s" % ("group", "LPw KEGG", "LPw GO", "GAT KEGG", "GAT GO"))
for g in ("MEAS_C", "GENOMIC", "NONCUR_C", "NONCUR_C-cooc", "XALL_C", "ALL_C"):
    cell = lambda runs, key: "%s | %s" % (ms(v(runs, key))[:5], ms(v(runs, key, "tr"))[:5]) if v(runs, key) else "-"
    say("   %-22s %-26s %-26s %-26s %-26s" % (g, cell(*F("all", "LPw", g)), cell(*F("go", "LPw", g)),
                                           cell(*G("kegg", g)), cell(*G("go", g))))
say("\n   c) what co-occurrence contributes: NONCUR_C minus (NONCUR_C without co-occurrence), paired")
for lab, tag, nice in LABS:
    for ev in ("tt", "tr", "tr_y"):
        say("   %-5s %-5s LPw %s | GAT %s" % (tag, ev, pdiff(v(*F(lab, "LPw", "NONCUR_C-cooc"), ev), v(*F(lab, "LPw", "NONCUR_C"), ev)),
                                          pdiff(v(*G(tag, "NONCUR_C-cooc"), ev), v(*G(tag, "NONCUR_C"), ev))))
say("   and what the curated layers add on top of curation-free evidence (XALL_C - NONCUR_C; ALL_C - XALL_C = GPR):")
for lab, tag, nice in LABS:
    say("   %-5s regulation+complex: LPw tt %s GAT tt %s | GPR: LPw tt %s GAT tt %s" % (
        tag, pdiff(v(*F(lab, "LPw", "NONCUR_C")), v(*F(lab, "LPw", "XALL_C"))), pdiff(v(*G(tag, "NONCUR_C")), v(*G(tag, "XALL_C"))),
        pdiff(v(*F(lab, "LPw", "XALL_C")), v(*F(lab, "LPw", "ALL_C"))), pdiff(v(*G(tag, "XALL_C")), v(*G(tag, "ALL_C")))))

say("\n   d) POORLY CHARACTERISED GENES — test-train with y-named query genes only (AUPRC, P@10; base rate in brackets)")
say("   %-22s %-38s %-38s" % ("group / method", "KEGG", "GO"))
for g in ("MEAS_C", "GENOMIC", "NONCUR_C", "NONCUR_C-cooc", "XALL_C", "ALL_C"):
    for meth, runs, key_k, key_g in (("LPw", FAST, ("all", "LPw", g), ("go", "LPw", g)),
                                     ("GAT", GAT, "v5 kegg " + g, "v5 go " + g)):
        def cell(key):
            au, p10, b = v(runs, key, "tr_y"), v(runs, key, "tr_y", "p@10"), v(runs, key, "tr_y", "base")
            nq = v(runs, key, "tr_y", "n_query")
            if not au:
                return "-"
            return "%s P@10 %s (%.3f, n=%d)" % (ms(au)[:5], ms(p10)[:5], np.mean(list(b.values())), int(np.mean(list(nq.values()))))
        say("   %-22s %-38s %-38s" % ("%s %s" % (g, meth), cell(key_k), cell(key_g)))
say("   all genes, for comparison (test-train AUPRC): NONCUR_C GAT KEGG %s GO %s" % (
    ms(v(*G("kegg", "NONCUR_C"), "tr")), ms(v(*G("go", "NONCUR_C"), "tr"))))

# ------------------------------------------------------------------------------------------ 4
say("\n4  CONTROLS — degree-preserving shuffle of NONCUR_C")
for lab, tag, nice in LABS:
    say("   %-5s base tt %.3f | LPw tt %s tr %s | GAT tt %s tr %s" % (
        tag, BASE[lab], ms(v(*F(lab, "LPw", "NONCUR_C-shuffled"))), ms(v(*F(lab, "LPw", "NONCUR_C-shuffled"), "tr")),
        ms(v(*G(tag, "NONCUR_C shuffled"))), ms(v(*G(tag, "NONCUR_C shuffled"), "tr"))))

open(os.path.join(RES, "report_v5.txt"), "w").write("\n".join(OUT) + "\n")
print("\nwrote", os.path.join(RES, "report_v5.txt"))
