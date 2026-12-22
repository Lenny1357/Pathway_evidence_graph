#!/bin/bash
#SBATCH --job-name=pathway_fast
#SBATCH --nodes=1
#SBATCH --gpus=1                               # workq only has GPU nodes; the methods themselves are CPU (~10-20 min)
#SBATCH --cpus-per-task=8
#SBATCH --time=02:00:00
#SBATCH --output=logs/fast_%j.txt
#SBATCH --error=logs/fast_%j.err
#
# Submit from the bundle root (logs/ is relative to it):   sbatch slurm/fast_methods_cpu.sh

set --
source ~/miniforge3/bin/activate
conda activate graph_gen
set -euo pipefail

PROJECT=${PROJECT:-$HOME/pathway_audit}
cd "$PROJECT/code"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export PYTHONUNBUFFERED=1
export PATHWAY_DATA=$PROJECT/data/ecoli_raw
mkdir -p "$PROJECT/results"

# label propagation, meta-path logistic regression, common neighbours: 5 splits x 2 label sets
python -u fast_methods.py --splits 5 --labels all metabolic --out "$PROJECT/results/fast_results.json"
