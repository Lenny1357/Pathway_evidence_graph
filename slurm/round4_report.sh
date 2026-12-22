#!/bin/bash
#SBATCH --job-name=pathway_round4
#SBATCH --nodes=1
#SBATCH --gpus=1                               # workq only has GPU nodes
#SBATCH --cpus-per-task=4
#SBATCH --time=00:30:00
#SBATCH --output=logs/round4_%j.txt
#SBATCH --error=logs/round4_%j.err
#
# After results/fast_results_v5.json and results/gat_v5 are complete:   sbatch slurm/round4_report.sh

set --
source ~/miniforge3/bin/activate
conda activate graph_gen
set -euo pipefail

PROJECT=${PROJECT:-$HOME/pathway_audit}
cd "$PROJECT/code"
export MPLBACKEND=Agg PYTHONUNBUFFERED=1 PATHWAY_DATA=$PROJECT/data/ecoli_v3
python -u compare_v5.py --results "$PROJECT/results"
python -u plot_curves.py --runs "$PROJECT/results/gat_v5" --out "$PROJECT/results" --max_steps 3000 --tag _v5 \
    --key "v5 kegg NONCUR_C,v5 go NONCUR_C,v5 kegg NONCUR_C-cooc,v5 go NONCUR_C-cooc,v5 kegg MEAS_C,v5 go NONCUR_C shuffled"
