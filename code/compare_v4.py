"""Report for round 3: the extended evidence graph (data/ecoli_v2, build_graph_v2.py).

Reads   results/fast_results_v2.json   CN / LP / LPw / meta-path LR on ecoli_v2
        results/gat_v4/*.json          revised GAT (round-2 best architecture) on ecoli_v2
        $PATHWAY_DATA (ecoli_v2)       for per-layer coverage and edge precision
Writes  results/report_v4.txt

All comparisons paired by split (mean ± sd of the per-split difference, n splits up).

    PATHWAY_DATA=../data/ecoli_v2 python compare_v4.py --results ../results
"""
from __future__ import annotations
import os, sys, json, glob, argparse, collections
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from harness import Data, SHORT, GROUPS, NONCUR, NEW_TYPES, ALLV2, GPR   # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--results", default=os.path.join(HERE, "..", "results"))
a = ap.parse_args()
RES, OUT = a.results, []


def say(s=""):
    print(s); OUT.append(s)


FAST = collections.defaultdict(dict)
for r in json.load(open(os.path.join(RES, "fast_results_v2.json"))):
    FAST[(r["method"], r["config"])][r["split"]] = r
GAT = collections.defaultdict(dict)
for f in glob.glob(os.path.join(RES, "gat_v4", "*.json")):
    if not os.path.basename(f).startswith("_"):
        r = json.load(open(f)); GAT[r["name"]][r["split"]] = r


def v(runs, key, ev="tt", m="auprc", sub=None):
    out = {}
    for s, r in runs.get(key, {}).items():
        blk = r.get(sub, {}) if sub else r
        if ev in blk:
            out[s] = blk[ev][m]
    return out


def ms(d):
    x = np.array(list(d.values()), float)
    return "%.3f±%.3f" % (x.mean(), x.std()) if len(x) else "    -      "


def pd_(x, y):
    ks = sorted(set(x) & set(y))
    if not ks:
        return "        n/a           "
    d = np.array([y[k] - x[k] for k in ks])
    return "%+.3f±%.3f (%d/%d up)" % (d.mean(), d.std(), int((d > 0).sum()), len(ks))


say("=" * 120)
say("ROUND 3 — extended evidence graph (data/ecoli_v2): 9 new layers, KEGG all 105 maps, 5 node splits")
say("loaded %d fast configs, %d GAT configs" % (len({k[1] for k in FAST}), len(GAT)))

# ------------------------------------------------------------------------------------------ 0
data = Data("all")
lab = set(data.labelled)
CLASS = {t: "measured" for t in GROUPS["MEAS"]}
CLASS.update({t: "genomic" for t in GROUPS["GENOMIC"]})
CLASS.update({"regulates": "curated", "complex_subunit": "curated", GPR: "curated"})
pairs_lab = len(lab) * (len(lab) - 1) / 2
base = None
say("\n0  LAYERS — coverage and edge precision among labelled genes (precision = share a KEGG map | edge)")
say("   %-14s %-9s %8s %7s %9s %10s %9s %10s" % ("layer", "class", "edges", "genes", "lab.genes", "lab.pairs", "precision", "enrichment"))
rows0 = []
gp = data.gene_paths
tot_pos = sum(1 for _ in [])
# base rate over labelled pairs
P = collections.Counter()
for g in lab:
    for p in gp[g]:
        P[p] += 1
# exact base rate would need all pairs; estimate by sampling
rng = np.random.default_rng(0); L = np.array(sorted(lab))
i, j = rng.integers(0, len(L), 200000), rng.integers(0, len(L), 200000)
m = i != j
base = np.mean([bool(gp[int(x)] & gp[int(y)]) for x, y in zip(L[i[m]], L[j[m]])])
for t in ALLV2:
    ei, _ = data.edges[t]
    genes = set(ei[0].tolist()) | set(ei[1].tolist())
    pr = {(min(x, y), max(x, y)) for x, y in zip(ei[0].tolist(), ei[1].tolist()) if x != y}
    pl = [(x, y) for x, y in pr if x in lab and y in lab]
    prec = np.mean([bool(gp[x] & gp[y]) for x, y in pl]) if pl else float("nan")
    rows0.append((prec / base, t))
    say("   %-14s %-9s %8d %7d %9d %10d %9.3f %9.1fx" % (SHORT[t], CLASS[t], len(pr), len(genes), len(genes & lab),
                                                       len(pl), prec, prec / base))
say("   base rate (random labelled pair shares a map): %.3f" % base)

# ------------------------------------------------------------------------------------------ 1
say("\n1  EACH LAYER ALONE — AUPRC test-test | test-train (fast methods), sorted by LP test-test")
say("   %-14s %-9s %-12s %-12s %-12s %-12s %-12s %-12s" % ("layer", "class", "CN tt", "CN tr", "LP tt", "LP tr", "MP1 tt", "MP1 tr"))
singles = sorted(ALLV2, key=lambda t: -np.mean(list(v(FAST, ("LP", "single:" + SHORT[t])).values()) or [0]))
for t in singles:
    k = "single:" + SHORT[t]
    say("   %-14s %-9s %-12s %-12s %-12s %-12s %-12s %-12s" % (
        SHORT[t], CLASS[t], ms(v(FAST, ("CN", k))), ms(v(FAST, ("CN", k), "tr")), ms(v(FAST, ("LP", k))),
        ms(v(FAST, ("LP", k), "tr")), ms(v(FAST, ("MP1", k))), ms(v(FAST, ("MP1", k), "tr"))))

# ------------------------------------------------------------------------------------------ 2
say("\n2  EVIDENCE GROUPS — AUPRC (tt | tr) and test-train P@10")
say("   MEAS_OLD = co-expression + knockout | MEAS = all 8 measured | GENOMIC = operon + 3 STRING genomic-context")
say("   NONCUR = MEAS + GENOMIC (no curation) | E5 = original five | XALL = everything but GPR | ALLV2 = + GPR")
say("   %-9s %-24s %-24s %-24s %-24s %-24s" % ("group", "LP", "LPw", "MP2", "GAT pair", "GAT node + C&S"))
for g in GROUPS:
    cells = []
    for runs, key, sub in ((FAST, ("LP", g), None), (FAST, ("LPw", g), None), (FAST, ("MP2", g), None),
                           (GAT, "v4 " + g, None), (GAT, "v4 %s node" % g, "cs")):
        tt, tr = v(runs, key, "tt", "auprc", sub), v(runs, key, "tr", "auprc", sub)
        cells.append("%s|%s" % (ms(tt)[:5], ms(tr)[:5]) if tt else "    -")
    say("   %-9s %-24s %-24s %-24s %-24s %-24s" % (g, *cells))
say("   test-train P@10:  " + "  ".join("%s LPw %s GAT %s" % (g, ms(v(FAST, ("LPw", g), "tr", "p@10"))[:5],
                                                        ms(v(GAT, "v4 " + g, "tr", "p@10"))[:5]) for g in GROUPS))
say("\n   paired gains (AUPRC tt | tr):")
for lab_, x, y in (("measured: new layers on top of co-expr+knockout", "MEAS_OLD", "MEAS"),
                   ("curation-free vs original E5", "E5", "NONCUR"),
                   ("original E5 + all new layers", "E5", "XALL"),
                   ("what GPR still adds on top of everything", "XALL", "ALLV2"),
                   ("what curation (regulation, complex) adds to NONCUR", "NONCUR", "XALL")):
    say("   %-52s LPw tt %s tr %s | GAT tt %s tr %s" % (
        lab_, pd_(v(FAST, ("LPw", x)), v(FAST, ("LPw", y))), pd_(v(FAST, ("LPw", x), "tr"), v(FAST, ("LPw", y), "tr")),
        pd_(v(GAT, "v4 " + x), v(GAT, "v4 " + y)), pd_(v(GAT, "v4 " + x, "tr"), v(GAT, "v4 " + y, "tr"))))

# ------------------------------------------------------------------------------------------ 3
say("\n3  ADD ONE NEW LAYER TO THE ORIGINAL E5 — paired AUPRC gain over E5")
say("   %-14s %-24s %-24s %-24s %-24s" % ("added", "LPw tt", "LPw tr", "GAT tt", "GAT tr"))
for t in NEW_TYPES:
    k = "E5+" + SHORT[t]
    say("   %-14s %-24s %-24s %-24s %-24s" % (
        SHORT[t], pd_(v(FAST, ("LPw", "E5")), v(FAST, ("LPw", k))), pd_(v(FAST, ("LPw", "E5"), "tr"), v(FAST, ("LPw", k), "tr")),
        pd_(v(GAT, "v4 E5"), v(GAT, "v4 " + k)), pd_(v(GAT, "v4 E5", "tr"), v(GAT, "v4 " + k, "tr"))))

# ------------------------------------------------------------------------------------------ 4
say("\n4  LEAVE ONE OUT FROM NONCUR — paired AUPRC change when the layer is removed (negative = it was helping)")
say("   %-14s %-24s %-24s %-24s %-24s" % ("removed", "LPw tt", "LPw tr", "GAT tt", "GAT tr"))
for t in NONCUR:
    k = "NONCUR-minus:" + SHORT[t]
    say("   %-14s %-24s %-24s %-24s %-24s" % (
        SHORT[t], pd_(v(FAST, ("LPw", "NONCUR")), v(FAST, ("LPw", k))), pd_(v(FAST, ("LPw", "NONCUR"), "tr"), v(FAST, ("LPw", k), "tr")),
        pd_(v(GAT, "v4 NONCUR"), v(GAT, "v4 " + k)), pd_(v(GAT, "v4 NONCUR", "tr"), v(GAT, "v4 " + k, "tr"))))
w = collections.defaultdict(list)
for r in FAST.get(("LPw", "NONCUR"), {}).values():
    for k_, x in (r.get("enrichment") or {}).items():
        w[k_].append(x)
if w:
    say("   LPw co-membership enrichment per layer on training pairs (NONCUR): " +
        ", ".join("%s %.1fx" % (k_, np.mean(x)) for k_, x in sorted(w.items(), key=lambda z: -np.mean(z[1]))))

# ------------------------------------------------------------------------------------------ 5
say("\n5  CROSS-SOURCE REASONING ON THE CURATION-FREE SET (GAT, NONCUR)")
for ev in ("tt", "tr"):
    e1, l1 = v(GAT, "v4 NONCUR early L1", ev), v(GAT, "v4 NONCUR late L1", ev)
    e3, l3 = v(GAT, "v4 NONCUR", ev), v(GAT, "v4 NONCUR late L3", ev)
    ks = sorted(set(e1) & set(l1) & set(e3) & set(l3))
    if ks:
        d = np.array([(e3[k] - l3[k]) - (e1[k] - l1[k]) for k in ks])
        say("   %s  L1 early %s late %s | L3 early %s late %s | DiD %+.3f±%.3f (%d/%d up)" % (
            ev, ms(e1), ms(l1), ms(e3), ms(l3), d.mean(), d.std(), int((d > 0).sum()), len(ks)))
for g in ("NONCUR", "ALLV2"):
    for lv_a, lv_b in (("MP0", "MP1"), ("MP1", "MP1u"), ("MP1u", "MP2")):
        say("   meta-path %-7s %-4s -> %-4s  tt %s  tr %s" % (g, lv_a, lv_b, pd_(v(FAST, (lv_a, g)), v(FAST, (lv_b, g))),
                                                        pd_(v(FAST, (lv_a, g), "tr"), v(FAST, (lv_b, g), "tr"))))
coefs = collections.defaultdict(list)
for r in FAST.get(("MP2", "NONCUR"), {}).values():
    for k_, x in (r.get("coef") or {}).items():
        if k_.startswith("2hop:") and "-" in k_[5:]:
            coefs[k_].append(x)
top = sorted(coefs.items(), key=lambda z: -abs(np.mean(z[1])))[:12]
if top:
    say("   top two-step path coefficients in MP2 (NONCUR):")
    for k_, x in top:
        say("      %-32s %+.3f ±%.3f" % (k_, np.mean(x), np.std(x)))

# ------------------------------------------------------------------------------------------ 6
say("\n6  CONTROLS — degree-preserving shuffle (chance ≈ 0.04 test-test)")
for g in ("NONCUR", "XALL", "ALLV2"):
    say("   %-8s LPw tt %s tr %s | GAT tt %s tr %s" % (g, ms(v(FAST, ("LPw", g + "-shuffled"))), ms(v(FAST, ("LPw", g + "-shuffled"), "tr")),
                                                    ms(v(GAT, "v4 %s shuffled" % g)), ms(v(GAT, "v4 %s shuffled" % g, "tr"))))

open(os.path.join(RES, "report_v4.txt"), "w").write("\n".join(OUT) + "\n")
print("\nwrote", os.path.join(RES, "report_v4.txt"))
