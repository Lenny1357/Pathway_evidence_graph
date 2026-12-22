# Pathway co-membership audit — HPC bundle

Tests, on the *E. coli* K-12 evidence graph, (Q1) which data source best predicts KEGG pathway
co-membership, (Q2) whether combining sources enables reasoning *across* connections rather than
just pooling evidence, and (Q3) whether better methods exist than the frozen-random-ID GAT.

## Run

```bash
tar xzf pathway_audit_hpc.tar.gz -C /scratch/users/k2368694/     # -> /scratch/users/k2368694/pathway_audit
cd /scratch/users/k2368694/pathway_audit
# edit PROJECT= and the CPU partition name in slurm/*.sh if needed, then:
bash slurm/submit_all.sh
```

That submits a 4-task A100 array (200 GAT jobs = 40 configs × 5 splits), a CPU job for the fast
methods, and an analysis job that runs once both succeed. If an array task hits its time limit,
resubmit `slurm/gat_sweep_a100.sh` — finished jobs are skipped. Re-run analysis any time, even on
partial results: `cd code && python analyse.py --results ../results`.

Quick sanity check on a login/interactive node before submitting:
```bash
cd code && python check_env.py
python run_gat_sweep.py --list | tail -3
python run_gat_sweep.py --only "A6 early L1" --splits 1 --max_steps 30 --out /tmp/gat_check
```

Runtime on GPU is unmeasured. On one CPU core a 3-layer, six-source job took ~0.5 s/step
(≤600 steps with early stopping); the graph is small (4,355 genes), so A100 jobs should be
seconds-to-minutes each. 8 h per shard is a generous ceiling.

Requires numpy, pandas, scipy, scikit-learn, matplotlib, torch (any CUDA build).

## Outputs (`results/`)
| file | content |
|---|---|
| `gat/*.json` | one per (config, split): test-test and test-train metrics, best step, learned gates |
| `fast_results.json` | common neighbours, label propagation, meta-path LR — all source subsets |
| `report.txt` | every table below, paired by split |
| `summary.csv` | mean and sd per method × config |
| `fig_q1_sources.png`, `fig_q2_higher_order.png`, `fig_q3_methods.png` | figures |

## What is compared

**Sources** (`A6` = all six, `E5` = five experimental): co-expression, operon, regulation (incl.
sigma factors), knockout response, protein complex, and GPR shared-metabolite (curated — shares
provenance with KEGG, so always read results with and without it).

**Methods**, all given the same information (graph + training genes' labels):
- *CN* — common neighbours on the union graph
- *LP / LPw* — label propagation of training labels; LPw weights each source by its co-membership
  enrichment measured on training pairs only
- *MP0→MP2* — meta-path logistic regression (see Q2)
- *GAT* — relational GAT with frozen random node vectors, plus variants below

**Q2 — higher-order reasoning across sources**, tested two independent ways:
1. Meta-path ladder: `MP0` direct edges → `MP1` + same-source 2-hop paths → `MP1u` + total 2-hop
   count on the union graph (cross-source, untyped) → `MP2` + typed cross-source 2-hop paths
   (e.g. co-expression→operon). Each step is compared against the same step on a
   degree-preserving shuffled graph.
2. GAT early fusion (each layer mixes sources, so messages travel cross-source paths) vs late
   fusion (one stack per source, merged at the end — paths stay within a source), at depth 1, 2, 3.
   Depth 1 cannot use cross-source paths, so *(L3 gap − L1 gap)* isolates multi-hop cross-source
   reasoning from architectural differences. Plus typed vs untyped (edge types collapsed).

**Q3 — alternatives**: sigmoid gates (sources weighted independently instead of summing to 1);
signed + bidirectional directed edges (activation/repression and knockout up/down as separate
types, plus reverse edges so regulators and knocked-out genes hear from their targets); label trick
(training labels as input, half hidden per step); measured node features (essentiality, expression,
proteomics, length — no COG or curated flags); the best combination.

## Methodology fixes vs. earlier runs
- global RNG seeded per run (earlier results depended on process history)
- 5 node splits; every comparison paired by split and reported as mean ± sd with n-up counts
- test-train evaluation (held-out gene vs all training genes) alongside test-test
- ranking metrics break ties randomly (seeded), not by gene index
- degree-preserving shuffle control (stub matching) instead of random endpoints
- duplicate edges removed before shuffling (`complex_subunit` has 1,839 rows but 803 unique pairs)
- checkpoint selected on validation AUPRC with early stopping
- metabolic-only label set (78 maps) as a robustness check — 27 of the 105 maps are
  non-metabolic (ribosome, flagella, secretion, and orthology-assigned eukaryotic disease maps)

## Caveats to keep in mind when reading results
- Meta-path LR is above chance on shuffled graphs (degree features survive shuffling by
  construction): judge it against its shuffled control, not the base rate.
- Pair-pooled AUPRC is dominated by large pathways (15 of 105 hold 55% of positive pairs);
  P@10 and MRR are per-gene and less affected.
- CUDA scatter/index_add are non-deterministic, so GPU reruns differ slightly. `A6 minus GPR`
  and `E5 early L3` are the same config on purpose — their difference is printed as a check.
- 5 splits: "5/5 splits up" means consistent, not statistically significant.
