#!/bin/bash
#SBATCH --job-name=pathway_round3
#SBATCH --nodes=1
#SBATCH --gpus=1                               # workq only has GPU nodes
#SBATCH --cpus-per-task=4
#SBATCH --time=00:30:00
#SBATCH --output=logs/round3_%j.txt
#SBATCH --error=logs/round3_%j.err
#
# After results/fast_results_v2.json and results/gat_v4 are complete:   sbatch slurm/round3_report.sh

set --
source ~/miniforge3/bin/activate
conda activate graph_gen
set -euo pipefail

PROJECT=${PROJECT:-$HOME/pathway_audit}
cd "$PROJECT/code"
export MPLBACKEND=Agg PYTHONUNBUFFERED=1 PATHWAY_DATA=$PROJECT/data/ecoli_v2
python -u compare_v4.py --results "$PROJECT/results"
python -u plot_curves.py --runs "$PROJECT/results/gat_v4" --out "$PROJECT/results" --max_steps 3000 --tag _v4 \
    --key "v4 MEAS_OLD,v4 MEAS,v4 NONCUR,v4 E5,v4 XALL,v4 NONCUR shuffled"
