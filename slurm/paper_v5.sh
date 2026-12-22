#!/bin/bash
#SBATCH --job-name=pathway_paper_v5
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:20:00
#SBATCH --output=logs/paper_v5_%j.txt
#SBATCH --error=logs/paper_v5_%j.err
# significance tests + methods table for the final model, and the abundance-stratified PR figure
set --
source ~/miniforge3/bin/activate
conda activate graph_gen
set -euo pipefail
PROJECT=${PROJECT:-$HOME/pathway_audit}
cd "$PROJECT/code"
export MPLBACKEND=Agg PATHWAY_DATA=$PROJECT/data/ecoli_v3 PYTHONUNBUFFERED=1
python significance_v5.py --results "$PROJECT/results"
python pr_by_abundance.py --scores "$PROJECT/results/scores_xall" --name v5_kegg_XALL_C | tail -3
