#!/bin/bash
#SBATCH --job-name=pathway_analyse
#SBATCH --nodes=1
#SBATCH --gpus=1                               # workq only has GPU nodes
#SBATCH --cpus-per-task=4
#SBATCH --time=00:20:00
#SBATCH --output=logs/analyse_%j.txt
#SBATCH --error=logs/analyse_%j.err
#
# Submit from the bundle root (logs/ is relative to it):   sbatch slurm/analyse.sh

set --
source ~/miniforge3/bin/activate
conda activate graph_gen
set -euo pipefail

PROJECT=${PROJECT:-$HOME/pathway_audit}
cd "$PROJECT/code"
export PYTHONUNBUFFERED=1
export MPLBACKEND=Agg
export PATHWAY_DATA=$PROJECT/data/ecoli_raw
python -u analyse.py --results "$PROJECT/results"
