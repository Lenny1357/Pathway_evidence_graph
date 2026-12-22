"""Round 4 fast methods on data/ecoli_v3, for two label sets (KEGG maps, GO-BP experimental).

Per label set: every layer alone (CN, LP, MP1), the cleaned groups and variants in harness.GROUPS_V5
(LP, LPw, MP2), and a degree-preserving shuffle of NONCUR_C. Every evaluation also reports `tr_y`:
test-train metrics with queries restricted to poorly characterised (y-named) test genes.

    PATHWAY_DATA=../data/ecoli_v3 python fast_v5.py --splits 5 --out ../results/fast_results_v5.json
"""
from __future__ import annotations
import os, sys, json, time, argparse
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from harness import Data, SHORT, GROUPS_V5, NONCUR_C, ALLV2, node_split, evaluate, degree_preserving_shuffle  # noqa: E402
from fast_methods import Block, cn_scorer, best_lp, lp_scorer, layer_enrichment, mp_fit  # noqa: E402

TYPES = ALLV2 + ["cofit_loose", "cofit_all"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", type=int, default=5)
    ap.add_argument("--labels", nargs="+", default=["all", "go"])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    recs = []
    for lab in a.labels:
        data = Data(lab)
        t0 = time.time()
        real = Block(data, data.edges, data.labelled, TYPES)
        print("[%s] %d labelled genes, %d terms, %d y-genes labelled; block %.0fs" % (
            lab, len(data.labelled), len(data.paths), len(set(data.labelled) & data.ygenes), time.time() - t0), flush=True)
        for s in range(a.splits):
            split = node_split(data, s)
            shuf = Block(data, degree_preserving_shuffle(data, NONCUR_C, seed=500 + s), data.labelled, NONCUR_C)

            def rec(method, cfg, ev, **extra):
                recs.append({"method": method, "config": cfg, "labels": lab, "split": s, **ev, **extra})
                y = ev.get("tr_y", {})
                print("  %-4s s%d %-5s %-22s tt %.3f | tr %.3f P@10 %.3f | y-genes tr %s" % (
                    lab, s, method, cfg, ev["tt"]["auprc"], ev["tr"]["auprc"], ev["tr"]["p@10"],
                    "%.3f P@10 %.3f (n=%d)" % (y["auprc"], y["p@10"], y["n_query"]) if y else "-"), flush=True)

            cfgs = [("single:" + SHORT[t], [t], real) for t in TYPES]
            cfgs += [(g, ts, real) for g, ts in GROUPS_V5.items()] + [("NONCUR_C-shuffled", NONCUR_C, shuf)]
            for name, types, blk in cfgs:
                rec("CN", name, evaluate(cn_scorer(blk, types), data, split, seed=s))
                A_list = [blk.A[t] for t in types]
                v, al, Fn = best_lp(data, A_list, [1.0] * len(types), split)
                rec("LP", name, evaluate(lp_scorer(Fn), data, split, seed=s), alpha=al)
                if len(types) > 1:
                    enr = layer_enrichment(data, blk, split, types)
                    w = [max(np.log(max(enr[t], 1e-9)), 0.05) for t in types]
                    v, al, Fn = best_lp(data, A_list, w, split)
                    rec("LPw", name, evaluate(lp_scorer(Fn), data, split, seed=s), alpha=al,
                        enrichment={SHORT[t]: round(enr[t], 2) for t in types})
                    f, coef = mp_fit(blk, data, split, types, "MP2", None, seed=s)
                    rec("MP2", name, evaluate(f, data, split, seed=s))
                else:
                    f, coef = mp_fit(blk, data, split, types, "MP1", None, seed=s)
                    rec("MP1", name, evaluate(f, data, split, seed=s))
            json.dump(recs, open(a.out, "w"))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
