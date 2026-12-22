"""Report for the second round: training to convergence and the revised architecture (gat3.py).

Reads   results/gat        original sweep (600 steps)
        results/gat_long   same 40 configs, 3000 steps, patience 20
        results/gat_v3     revised architecture, 3000 steps, patience 20
        results/fast_results.json   LP / LPw on the same splits
Writes  results/report_v3.txt  (and prints it)

Every comparison is paired by split: mean ± sd of the per-split difference and how many splits went up.

    python compare_v3.py --results ../results
"""
from __future__ import annotations
import os, json, glob, argparse, collections
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--results", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results"))
ap.add_argument("--cap", type=int, default=3000)
a = ap.parse_args()
RES = a.results
OUT = []


def say(s=""):
    print(s); OUT.append(s)


def load_dir(d):
    runs = collections.defaultdict(dict)                 # name -> split -> record
    for f in glob.glob(os.path.join(RES, d, "*.json")):
        if os.path.basename(f).startswith("_"):
            continue
        r = json.load(open(f))
        runs[r["name"]][r["split"]] = r
    return runs


G600, GLONG, GV3 = load_dir("gat"), load_dir("gat_long"), load_dir("gat_v3")
FAST = collections.defaultdict(dict)
fp = os.path.join(RES, "fast_results.json")
if os.path.exists(fp):
    for r in json.load(open(fp)):
        if r.get("labels", "all") == "all":
            FAST[(r["method"], r["config"])][r["split"]] = r


def vals(runs, name, ev="tt", m="auprc", sub=None):
    """split -> value; sub='cs' reads the Correct & Smooth block of a node-head run"""
    out = {}
    for s, r in runs.get(name, {}).items():
        blk = r.get(sub, {}) if sub else r
        if ev in blk:
            out[s] = blk[ev][m]
    return out


def ms(d):
    v = np.array(list(d.values()), float)
    return "%.3f±%.3f" % (v.mean(), v.std()) if len(v) else "   -       "


def paired(x, y):
    """y - x over shared splits"""
    ks = sorted(set(x) & set(y))
    if not ks:
        return "   n/a"
    d = np.array([y[k] - x[k] for k in ks])
    return "%+.3f±%.3f (%d/%d up)" % (d.mean(), d.std(), int((d > 0).sum()), len(ks))


def capped(runs, name, cap):
    rs = runs.get(name, {}).values()
    return "%d/%d" % (sum(r["best_step"] >= cap - 45 for r in rs), len(rs)) if rs else "-"


def steps(runs, name):
    rs = list(runs.get(name, {}).values())
    return "%4.0f" % np.mean([r["best_step"] for r in rs]) if rs else "   -"


say("=" * 118)
say("ROUND 2 — training to convergence and the revised architecture (KEGG, all 105 maps)")
say("loaded: %d configs @600 steps, %d @%d steps, %d revised, %d fast-method configs" % (
    len(G600), len(GLONG), a.cap, len(GV3), len(FAST)))

# ------------------------------------------------------------------------------------------ 1
say("\n1  TRAINING LENGTH — same configs, 600 vs %d steps (AUPRC; 'cap' = best step within 45 of the limit)" % a.cap)
say("   %-38s %-12s %-12s %-22s %-12s %-12s %-22s %8s %9s %10s" % (
    "config", "tt @600", "tt @long", "tt long-600", "tr @600", "tr @long", "tr long-600",
    "cap@600", "cap@long", "best step"))
for name in sorted(GLONG):
    say("   %-38s %-12s %-12s %-22s %-12s %-12s %-22s %8s %9s %10s" % (
        name, ms(vals(G600, name)), ms(vals(GLONG, name)), paired(vals(G600, name), vals(GLONG, name)),
        ms(vals(G600, name, "tr")), ms(vals(GLONG, name, "tr")),
        paired(vals(G600, name, "tr"), vals(GLONG, name, "tr")),
        capped(G600, name, 600), capped(GLONG, name, a.cap), steps(GLONG, name)))


def did(runs, nm, ev, early_fmt, late_fmt):
    e1, l1 = vals(runs, early_fmt % (nm, 1), ev), vals(runs, late_fmt % (nm, 1), ev)
    e3, l3 = vals(runs, early_fmt % (nm, 3), ev), vals(runs, late_fmt % (nm, 3), ev)
    ks = sorted(set(e1) & set(l1) & set(e3) & set(l3))
    if not ks:
        return "n/a"
    d = np.array([(e3[k] - l3[k]) - (e1[k] - l1[k]) for k in ks])
    g1 = np.array([e1[k] - l1[k] for k in ks]); g3 = np.array([e3[k] - l3[k] for k in ks])
    return "gap L1 %+.3f  gap L3 %+.3f  DiD %+.3f±%.3f (%d/%d up)" % (
        g1.mean(), g3.mean(), d.mean(), d.std(), int((d > 0).sum()), len(ks))


say("\n   Key audit conclusions re-checked at %d steps:" % a.cap)
for ev in ("tt", "tr"):
    for nm in ("A6", "E5"):
        say("   fusion %s %s  @600: %s" % (nm, ev, did(G600, nm, ev, "%s early L%d", "%s late L%d")))
        say("   fusion %s %s  @long: %s" % (nm, ev, did(GLONG, nm, ev, "%s early L%d", "%s late L%d")))
for nm in ("A6", "E5"):
    for ev in ("tt", "tr"):
        lpw = vals(FAST, ("LPw", nm), ev)
        say("   %s %s  LPw %s | GAT@600 %s  GAT-LPw %s | GAT@long %s  GAT-LPw %s" % (
            nm, ev, ms(lpw), ms(vals(G600, nm + " early L3", ev)), paired(lpw, vals(G600, nm + " early L3", ev)),
            ms(vals(GLONG, nm + " early L3", ev)), paired(lpw, vals(GLONG, nm + " early L3", ev))))

# ------------------------------------------------------------------------------------------ 2
REF = vals(GLONG, "A6 early L3"), vals(GLONG, "A6 early L3", "tr")
say("\n2  REVISED ARCHITECTURE — cumulative ladder, each row vs the row above and vs the original A6 early L3 @%d" % a.cap)
say("   %-38s %-12s %-22s %-22s %-12s %-22s %-22s %5s" % (
    "config", "tt AUPRC", "vs previous", "vs original@long", "tr AUPRC", "vs previous", "vs original@long", "cap"))
ladder = ["v3 A6 base v1", "v3 A6 +v2", "v3 A6 +v2+count", "v3 A6 +v2+count+signed",
          "v3 A6 +v2+count+signed+konorm", "v3 A6 full res L3"]
prev = None
for name in ladder:
    tt, tr = vals(GV3, name), vals(GV3, name, "tr")
    say("   %-38s %-12s %-22s %-22s %-12s %-22s %-22s %5s" % (
        name, ms(tt), paired(prev[0], tt) if prev else "", paired(REF[0], tt),
        ms(tr), paired(prev[1], tr) if prev else "", paired(REF[1], tr), capped(GV3, name, a.cap)))
    prev = (tt, tr)
say("   knockout handling, from 'v3 A6 +v2+count+signed' (knockout as plain signed edges):")
base = vals(GV3, "v3 A6 +v2+count+signed"), vals(GV3, "v3 A6 +v2+count+signed", "tr")
for name in ("v3 A6 +v2+count+signed+konorm", "v3 A6 +v2+count+signed+kosig"):
    say("   %-38s tt %s %s   tr %s %s" % (name, ms(vals(GV3, name)), paired(base[0], vals(GV3, name)),
                                          ms(vals(GV3, name, "tr")), paired(base[1], vals(GV3, name, "tr"))))

say("\n3  DEPTH AND PROPAGATION (all with v2+count+signed+konorm), vs 'v3 A6 full res L3'")
b = vals(GV3, "v3 A6 full res L3"), vals(GV3, "v3 A6 full res L3", "tr")
for name in ("v3 A6 full res L3", "v3 A6 full res L4", "v3 A6 full res L6", "v3 A6 full nores L6",
             "v3 A6 full res L3 appnp10"):
    say("   %-38s tt %s %-22s tr %s %-22s cap %s" % (
        name, ms(vals(GV3, name)), paired(b[0], vals(GV3, name)), ms(vals(GV3, name, "tr")),
        paired(b[1], vals(GV3, name, "tr")), capped(GV3, name, a.cap)))

# ------------------------------------------------------------------------------------------ 4
say("\n4  LABELS AT PREDICTION TIME — pair head vs per-gene head vs per-gene + Correct & Smooth vs label propagation")
say("   %-6s %-26s %-12s %-12s %-12s %-12s %-12s" % ("set", "method", "tt AUPRC", "tt P@10", "tr AUPRC", "tr P@10", "tr MRR"))
for nm in ("A6", "E5"):
    rows = [("GAT pair (v3 full)", GV3, "v3 %s full res L3" % nm, None),
            ("GAT node (v3 full)", GV3, "v3 %s full res L3 node" % nm, None),
            ("GAT node + C&S", GV3, "v3 %s full res L3 node" % nm, "cs"),
            ("GAT original @long", GLONG, "%s early L3" % nm, None),
            ("LP", FAST, ("LP", nm), None), ("LPw", FAST, ("LPw", nm), None)]
    for lab, runs, name, sub in rows:
        say("   %-6s %-26s %-12s %-12s %-12s %-12s %-12s" % (
            nm, lab, ms(vals(runs, name, "tt", "auprc", sub)), ms(vals(runs, name, "tt", "p@10", sub)),
            ms(vals(runs, name, "tr", "auprc", sub)), ms(vals(runs, name, "tr", "p@10", sub)),
            ms(vals(runs, name, "tr", "mrr", sub))))
    cs_tt, cs_tr = vals(GV3, "v3 %s full res L3 node" % nm, "tt", "auprc", "cs"), vals(GV3, "v3 %s full res L3 node" % nm, "tr", "auprc", "cs")
    for ref_lab, runs, ref in (("LPw", FAST, ("LPw", nm)), ("GAT pair v3", GV3, "v3 %s full res L3" % nm)):
        say("   %-6s node+C&S minus %-12s tt %s   tr %s" % (
            nm, ref_lab, paired(vals(runs, ref), cs_tt), paired(vals(runs, ref, "tr"), cs_tr)))
alphas = [(r["cs"]["alpha_c"], r["cs"]["alpha_s"]) for n in GV3 if n.endswith("node")
          for r in GV3[n].values() if "cs" in r]
if alphas:
    say("   C&S alphas chosen on validation (correct, smooth): %s" % dict(collections.Counter(alphas)))

# ------------------------------------------------------------------------------------------ 5
say("\n5  FUSION TEST WITH THE REVISED LAYERS — does mixing sources per layer still beat merging at the end?")
for nm in ("A6", "E5"):
    for ev in ("tt", "tr"):
        e1, l1 = vals(GV3, "v3 %s full early L1" % nm, ev), vals(GV3, "v3 %s full late L1" % nm, ev)
        e3, l3 = vals(GV3, "v3 %s full res L3" % nm, ev), vals(GV3, "v3 %s full late L3" % nm, ev)
        ks = sorted(set(e1) & set(l1) & set(e3) & set(l3))
        if not ks:
            say("   %s %s n/a" % (nm, ev)); continue
        d = np.array([(e3[k] - l3[k]) - (e1[k] - l1[k]) for k in ks])
        say("   %s %s  L1 early %s late %s | L3 early %s late %s | DiD %+.3f±%.3f (%d/%d up)" % (
            nm, ev, ms(e1), ms(l1), ms(e3), ms(l3), d.mean(), d.std(), int((d > 0).sum()), len(ks)))

# ------------------------------------------------------------------------------------------ 6
say("\n6  CONTROLS — degree-preserving shuffle (should sit near the base rate, ~0.04 tt)")
for name in ("v3 A6 full res L3 shuffled", "v3 E5 full res L3 shuffled", "v3 A6 full res L3 node shuffled"):
    line = "   %-38s tt %s  tr %s" % (name, ms(vals(GV3, name)), ms(vals(GV3, name, "tr")))
    if name.endswith("node shuffled"):
        line += "   | + C&S tt %s  tr %s" % (ms(vals(GV3, name, "tt", "auprc", "cs")), ms(vals(GV3, name, "tr", "auprc", "cs")))
    say(line)
say("   (C&S on a shuffled graph still uses the true training labels; compare it with LPw on the shuffled graph:"
    " tt %s  tr %s)" % (ms(vals(FAST, ("LPw", "A6-shuffled"))), ms(vals(FAST, ("LPw", "A6-shuffled"), "tr"))))

open(os.path.join(RES, "report_v3.txt"), "w").write("\n".join(OUT) + "\n")
print("\nwrote", os.path.join(RES, "report_v3.txt"))
