#!/bin/bash
#SBATCH --job-name=pathway_curves
#SBATCH --nodes=1
#SBATCH --gpus=1                               # workq only has GPU nodes
#SBATCH --cpus-per-task=4
#SBATCH --time=00:15:00
#SBATCH --output=logs/curves_%j.txt
#SBATCH --error=logs/curves_%j.err
#
# Submit from the bundle root. Plots training curves from a sweep that recorded `history`:
#   GAT_OUT=$PWD/results/gat_curves sbatch slurm/plot_curves.sh

set --
source ~/miniforge3/bin/activate
conda activate graph_gen
set -euo pipefail

PROJECT=${PROJECT:-$HOME/pathway_audit}
GAT_OUT=${GAT_OUT:-$PROJECT/results/gat_curves}
cd "$PROJECT/code"
export MPLBACKEND=Agg
python -u plot_curves.py --runs "$GAT_OUT" --out "$PROJECT/results" "$@"
