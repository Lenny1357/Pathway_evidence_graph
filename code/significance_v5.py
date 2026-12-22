"""Significance tests and the main results table for the final model (revised relational GAT on the final
evidence graph, data/ecoli_v3), as reported in results/paper.tex.

Same test as significance.py: Nadeau & Bengio corrected resampled t-test over J = 5 paired splits,
n_test/n_train = 0.25/0.60, df = 4; a Welch version for KEGG-vs-GO contrasts (unpaired splits); two-sided p,
Holm-adjusted within each family. Layer leave-one-out, the fusion contrast and the architecture components
come from gat_v6 (suite v6 of run_gat_sweep.py), which re-runs the full model as its own paired reference.

Writes results/significance_v5.json, results/table_significance_v5.tex, results/table_methods_v5.tex

    python significance_v5.py --results ../results
"""
from __future__ import annotations
import os, json, glob, argparse, collections
import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--results", default=os.path.join(HERE, "..", "results"))
a = ap.parse_args()
RES = a.results
J, RHO = 5, 0.25 / 0.60


def load_gat(d):
    runs = collections.defaultdict(dict)
    for f in glob.glob(os.path.join(RES, d, "*.json")):
        if not os.path.basename(f).startswith("_"):
            r = json.load(open(f)); runs[r["name"]][r["split"]] = r
    return runs


def load_fast(p, labels="all"):
    runs = collections.defaultdict(dict)
    for r in json.load(open(os.path.join(RES, p))):
        if r.get("labels", "all") == labels:
            runs[(r["method"], r["config"])][r["split"]] = r
    return runs


def v(runs, key, ev="tt", m="auprc", sub=None):
    out = {}
    for s, r in runs.get(key, {}).items():
        b = r.get(sub, {}) if sub else r
        if ev in b:
            out[s] = b[ev][m]
    return out


GV5, GV6 = load_gat("gat_v5"), load_gat("gat_v6")
F5 = {"kegg": load_fast("fast_results_v5.json", "all"), "go": load_fast("fast_results_v5.json", "go")}


def paired_d(x, y):
    ks = sorted(set(x) & set(y))
    return np.array([y[k] - x[k] for k in ks])


def nb_test(d):
    d = np.asarray(d, float); n = len(d)
    m, s2 = d.mean(), d.var(ddof=1)
    se = np.sqrt((1 / n + RHO) * s2)
    t = m / se if se > 0 else np.inf * np.sign(m)
    return dict(n=int(n), mean=float(m), sd=float(np.sqrt(s2)), t=float(t), p=float(2 * stats.t.sf(abs(t), n - 1)),
                up=int((d > 0).sum()))


def nb_welch(d1, d2):
    d1, d2 = np.asarray(d1, float), np.asarray(d2, float)
    v1 = (1 / len(d1) + RHO) * d1.var(ddof=1); v2 = (1 / len(d2) + RHO) * d2.var(ddof=1)
    t = (d1.mean() - d2.mean()) / np.sqrt(v1 + v2)
    df = (v1 + v2) ** 2 / (v1 ** 2 / (len(d1) - 1) + v2 ** 2 / (len(d2) - 1))
    return dict(n=int(len(d1)), mean=float(d1.mean() - d2.mean()), sd=float("nan"), t=float(t),
                p=float(2 * stats.t.sf(abs(t), df)), up=None)


ROWS = []


def add(fam, label, d=None, test=None):
    r = test if test is not None else nb_test(d)
    r.update(family=fam, label=label); ROWS.append(r)


LAB = {"kegg": "KEGG", "go": "GO"}
EVL = {"tt": "test-test", "tr": "test-train", "tr_y": "y-genes"}
gat = lambda tag, cfg, ev="tt", m="auprc": v(GV5, "v5 %s %s" % (tag, cfg), ev, m)
fast = lambda tag, meth, cfg, ev="tt", m="auprc": v(F5[tag], (meth, cfg), ev, m)

# ---------------------------------------------------------------- 1 model versus baselines
F = "Final model versus baselines (GAT minus baseline, AUPRC)"
for tag in ("kegg", "go"):
    for cfg, cn in (("XALL_C", "all except GPR"), ("NONCUR_C", "curation-free")):
        for meth in ("LPw", "MP2"):
            add(F, "%s, %s, vs %s, test-test" % (LAB[tag], cn, meth), paired_d(fast(tag, meth, cfg), gat(tag, cfg)))
    add(F, "%s, all except GPR, vs LPw, test-train" % LAB[tag], paired_d(fast(tag, "LPw", "XALL_C", "tr"), gat(tag, "XALL_C", "tr")))

# ---------------------------------------------------------------- 2 evidence groups and controls
F = "Evidence groups and controls (GAT, test-test AUPRC)"
gain = {}
for tag in ("kegg", "go"):
    add(F, "%s: measured layers on top of genomic context" % LAB[tag], paired_d(gat(tag, "GENOMIC"), gat(tag, "NONCUR_C")))
    add(F, "%s: genomic context on top of measured layers" % LAB[tag], paired_d(gat(tag, "MEAS_C"), gat(tag, "NONCUR_C")))
    add(F, "%s: regulation + complex on top of curation-free" % LAB[tag], paired_d(gat(tag, "NONCUR_C"), gat(tag, "XALL_C")))
    add(F, "%s: curation-free minus degree-preserving shuffle" % LAB[tag], paired_d(gat(tag, "NONCUR_C shuffled"), gat(tag, "NONCUR_C")))
    sh, base = gat(tag, "NONCUR_C shuffled"), gat(tag, "NONCUR_C shuffled", "tt", "base")
    add(F, "%s: shuffled control above chance" % LAB[tag], np.array([sh[k] - base[k] for k in sorted(sh)]))

# ---------------------------------------------------------------- 3 label dependence
F = "Label dependence (GAT, AUPRC)"
for tag in ("kegg", "go"):
    for ev in ("tt", "tr", "tr_y"):
        d = paired_d(gat(tag, "NONCUR_C-cooc", ev), gat(tag, "NONCUR_C", ev)); gain[(tag, "cooc", ev)] = d
        add(F, "Co-occurrence gain, %s, %s" % (LAB[tag], EVL[ev]), d)
    d = paired_d(gat(tag, "XALL_C"), gat(tag, "ALL_C")); gain[(tag, "gpr", "tt")] = d
    add(F, "GPR gain, %s, test-test" % LAB[tag], d)
add(F, "Co-occurrence gain, KEGG minus GO, test-test", test=nb_welch(gain[("kegg", "cooc", "tt")], gain[("go", "cooc", "tt")]))
add(F, "Co-occurrence gain, KEGG minus GO, y-genes", test=nb_welch(gain[("kegg", "cooc", "tr_y")], gain[("go", "cooc", "tr_y")]))
add(F, "GPR gain, KEGG minus GO, test-test", test=nb_welch(gain[("kegg", "gpr", "tt")], gain[("go", "gpr", "tt")]))

# ---------------------------------------------------------------- 4 leave one layer out of the full model (gat_v6)
F = "Leave one layer out of the full model (GAT, test-test)"
LOO = ["co-expr", "knockout", "cofitness", "PPI", "genetic", "coabundance", "operon", "neighbourhood", "fusion",
       "cooccurrence", "regulation", "complex"]
g6 = lambda name, ev="tt", m="auprc", sub=None: v(GV6, "v6 " + name, ev, m, sub)
for tag in ("kegg", "go"):
    for s_ in LOO:
        add(F, "%s: remove %s" % (LAB[tag], s_), paired_d(g6("%s full" % tag), g6("%s minus:%s" % (tag, s_))))

# ---------------------------------------------------------------- 5 layer construction
F = "Layer construction (GAT, test-test)"
for tag in ("kegg", "go"):
    add(F, "Drop sRNA + metabolome, %s" % LAB[tag], paired_d(gat(tag, "NONCUR_v2"), gat(tag, "NONCUR_C")))
    for var in ("cofit_loose", "cofit_all"):
        add(F, "Co-fitness -> %s in curation-free, %s" % (var.replace("_", "-"), LAB[tag]),
            paired_d(gat(tag, "NONCUR_C"), gat(tag, "NONCUR_C+" + var)))


# ---------------------------------------------------------------- 6 architecture (gat_v6, full model, KEGG)
def did(e1, l1, e3, l3, ev="tt"):
    a1, b1, a3, b3 = (g6(k, ev) for k in (e1, l1, e3, l3))
    ks = sorted(set(a1) & set(b1) & set(a3) & set(b3))
    return np.array([(a3[k] - b3[k]) - (a1[k] - b1[k]) for k in ks])


F = "Architecture of the full model (KEGG, test-test; variant minus full model)"
ARCH = [("comp:static_attention", "Static attention instead of GATv2"),
        ("comp:no_sum_channel", "Without the degree-scaled sum channel"),
        ("comp:unsigned_oneway", "Unsigned, one-way directed edges"),
        ("comp:ko_unnormalised", "Knockout edges not normalised"),
        ("comp:ko_as_features", "Knockout response as node features"),
        ("comp:softmax_gates", "Softmax instead of sigmoid gates"),
        ("edges:untyped", "All layers merged into one untyped graph"),
        ("depth:L2", "Two message-passing layers"),
        ("depth:L4", "Four message-passing layers"),
        ("depth:res_L3", "Residual connections, three layers"),
        ("depth:res_L6", "Residual connections, six layers"),
        ("depth:appnp10", "Output propagation (APPNP, 10 steps)")]
for k, nm in ARCH:
    add(F, nm, paired_d(g6("kegg full"), g6("kegg " + k)))
add(F, "Per-gene head + C&S instead of pair head", paired_d(g6("kegg full"), g6("kegg head:node", sub="cs")))
add(F, "Early-late fusion gain, 3 minus 1 layers", did("kegg fusion:early_L1", "kegg fusion:late_L1", "kegg full", "kegg fusion:late_L3"))

# ---------------------------------------------------------------- Holm
fams = collections.OrderedDict()
for r in ROWS:
    fams.setdefault(r["family"], []).append(r)
for fam, rs in fams.items():
    order = sorted(range(len(rs)), key=lambda i: rs[i]["p"]); m, run = len(rs), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * rs[i]["p"])); rs[i]["p_holm"] = run

# ---------------------------------------------------------------- main methods table
CFGS = [("MEAS_C", "Measured"), ("GENOMIC", "Genomic context"), ("NONCUR_C", "Curation-free"),
        ("XALL_C", "All except GPR"), ("ALL_C", "All incl.\\ GPR"), ("NONCUR_C-shuffled", "Curation-free, shuffled")]
METH = [("CN", "CN"), ("LP", "LP"), ("LPw", "LPw"), ("MP2", "MP2"), ("GAT", "GAT")]
MT = {}
for tag in ("kegg", "go"):
    for cfg, _ in CFGS:
        for meth, _ in METH:
            for ev in ("tt", "tr"):
                if meth == "GAT":
                    x = gat(tag, cfg.replace("-shuffled", " shuffled"), ev)
                else:
                    x = fast(tag, meth, cfg, ev)
                MT[(tag, cfg, meth, ev)] = (float(np.mean(list(x.values()))), float(np.std(list(x.values())))) if x else None

json.dump(dict(rows=ROWS, methods={"|".join(k): val for k, val in MT.items()},
               method="Nadeau-Bengio corrected resampled t-test, J=5, n_test/n_train=%.3f, Holm within family" % RHO),
          open(os.path.join(RES, "significance_v5.json"), "w"), indent=1)


def fp(p):
    return "$<$0.001" if p < 0.001 else "%.3f" % p


def esc(s):
    return s.replace("&", "\\&").replace("%", "\\%").replace("_", "\\_").replace("->", "$\\rightarrow$")


out = []
for fi, (fam, rs) in enumerate(fams.items(), 1):
    out.append("\\begin{table}[htbp]\n\\centering\n\\footnotesize\n\\caption{%s. Mean paired difference over five "
               "splits, corrected resampled $t$ (df = 4), two-sided $p$, Holm-adjusted within this table.}\\label{tab:sig%d}\n"
               "\\begin{tabular}{@{}lrrrrr@{}}\n\\toprule\n\\textbf{Comparison} & \\textbf{Mean $\\Delta$} & "
               "\\textbf{Up} & $t$ & $p$ & $p_{\\text{Holm}}$ \\\\\n\\midrule" % (esc(fam), fi))
    for r in rs:
        out.append("%s & %+.3f & %s & %.2f & %s & %s \\\\" % (
            esc(r["label"]), r["mean"], "%d/%d" % (r["up"], r["n"]) if r["up"] is not None else "\\dsh",
            r["t"], fp(r["p"]), "\\textbf{%s}" % fp(r["p_holm"]) if r["p_holm"] < 0.05 else fp(r["p_holm"])))
    out.append("\\bottomrule\n\\end{tabular}\n\\end{table}\n")
open(os.path.join(RES, "table_significance_v5.tex"), "w").write("\n".join(out))

# methods table: AUPRC test-test / test-train, best per row in bold
lines = ["\\begin{tabular}{@{}l" + "c" * len(METH) + "@{}}", "\\toprule",
         "\\textbf{Evidence} & " + " & ".join("\\textbf{%s}" % n for _, n in METH) + " \\\\"]
for tag in ("kegg", "go"):
    lines.append("\\midrule\n\\multicolumn{%d}{@{}l}{\\textit{%s labels} (chance %s)} \\\\" % (
        len(METH) + 1, "KEGG maps" if tag == "kegg" else "GO-BP, experimental evidence", "0.038" if tag == "kegg" else "0.044"))
    for cfg, cn in CFGS:
        vals = [MT[(tag, cfg, m, "tt")] for m, _ in METH]
        best = max(x[0] for x in vals if x)
        cells = []
        for (m, _), x in zip(METH, vals):
            tr = MT[(tag, cfg, m, "tr")]
            s = "%.3f / %.3f" % (x[0], tr[0]) if x and tr else "\\dsh"
            cells.append("\\textbf{%s}" % s if x and x[0] == best and "shuffled" not in cfg else s)
        lines.append("%s & %s \\\\" % (cn, " & ".join(cells)))
lines += ["\\bottomrule", "\\end{tabular}"]
open(os.path.join(RES, "table_methods_v5.tex"), "w").write("\n".join(lines) + "\n")

for r in ROWS:
    print("%-40s %-62s %+.4f %s t=%6.2f p=%.4f holm=%.4f" % (r["family"][:40], r["label"][:62], r["mean"],
          "%d/5" % r["up"] if r["up"] is not None else " -  ", r["t"], r["p"], r["p_holm"]))
print("\n".join(lines))
