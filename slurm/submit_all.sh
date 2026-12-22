#!/bin/bash
# Submit everything from the bundle root:   bash slurm/submit_all.sh
# The analysis job waits for both the GAT array and the fast-methods job to finish successfully.
set -e
cd "$(dirname "$0")/.."            # logs/ in the #SBATCH lines resolve against this dir
export PROJECT=$PWD
mkdir -p logs results/gat
GAT=$(sbatch --parsable slurm/gat_sweep_a100.sh)
FAST=$(sbatch --parsable slurm/fast_methods_cpu.sh)
ANA=$(sbatch --parsable --dependency=afterok:${GAT}:${FAST} slurm/analyse.sh)
echo "GAT array $GAT | fast $FAST | analyse $ANA (runs after both)"
echo "progress:   ls results/gat/*.json | wc -l     (200 when complete)"
