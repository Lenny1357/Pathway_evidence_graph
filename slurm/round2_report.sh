#!/bin/bash
#SBATCH --job-name=pathway_round2
#SBATCH --nodes=1
#SBATCH --gpus=1                               # workq only has GPU nodes
#SBATCH --cpus-per-task=4
#SBATCH --time=00:20:00
#SBATCH --output=logs/round2_%j.txt
#SBATCH --error=logs/round2_%j.err
#
# After results/gat_long and results/gat_v3 are complete:   sbatch slurm/round2_report.sh
# Writes results/report_v3.txt and training-curve figures for both sweeps.

set --
source ~/miniforge3/bin/activate
conda activate graph_gen
set -euo pipefail

PROJECT=${PROJECT:-$HOME/pathway_audit}
cd "$PROJECT/code"
export MPLBACKEND=Agg PYTHONUNBUFFERED=1
python -u compare_v3.py --results "$PROJECT/results" --cap 3000
python -u plot_curves.py --runs "$PROJECT/results/gat_long" --out "$PROJECT/results" --max_steps 3000 --tag _long
python -u plot_curves.py --runs "$PROJECT/results/gat_v3" --out "$PROJECT/results" --max_steps 3000 --tag _v3 \
    --key "v3 A6 base v1,v3 A6 +v2+count+signed,v3 A6 full res L3,v3 A6 full res L6,v3 A6 full res L3 node,v3 A6 full res L3 shuffled"
