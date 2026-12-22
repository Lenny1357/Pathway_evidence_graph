#!/bin/bash
#SBATCH --job-name=pathway_prabund
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:15:00
#SBATCH --output=logs/prabund_%j.txt
#SBATCH --error=logs/prabund_%j.err
set --
source ~/miniforge3/bin/activate
conda activate graph_gen
set -euo pipefail
PROJECT=${PROJECT:-$HOME/pathway_audit}
cd "$PROJECT/code"
export MPLBACKEND=Agg PATHWAY_DATA=$PROJECT/data/ecoli_v3
python -u pr_by_abundance.py --scores "$PROJECT/results/scores_xall" --name v5_kegg_XALL_C
