#!/bin/bash
#SBATCH --job-name=pathway_prcurve
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:15:00
#SBATCH --output=logs/prcurve_%j.txt
#SBATCH --error=logs/prcurve_%j.err
set --
source ~/miniforge3/bin/activate
conda activate graph_gen
set -euo pipefail
PROJECT=${PROJECT:-$HOME/pathway_audit}
cd "$PROJECT/code"
export MPLBACKEND=Agg
python -u plot_pr_curves.py --scores "$PROJECT/results/scores_xall" --name v5_kegg_XALL_C
