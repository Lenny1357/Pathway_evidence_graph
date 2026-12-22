#!/bin/bash
#SBATCH --job-name=pathway_gat
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --array=0-3                            # 4 shards; each runs every 4th job of the 200 (resubmission skips finished jobs)
#SBATCH --time=08:00:00
#SBATCH --output=logs/gat_%A_%a.txt
#SBATCH --error=logs/gat_%A_%a.err
#
# Submit from the bundle root (logs/ is relative to it):   sbatch slurm/gat_sweep_a100.sh
# (file name kept for submit_all.sh; on this cluster it runs on a GH200, not an A100)

set --
source ~/miniforge3/bin/activate
conda activate graph_gen
nvidia-smi --query-gpu=name,memory.total --format=csv || true
set -euo pipefail

PROJECT=${PROJECT:-$HOME/pathway_audit}        # the unpacked bundle: code/ data/ slurm/ results/
cd "$PROJECT/code"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export PYTHONUNBUFFERED=1
export PATHWAY_DATA=${PATHWAY_DATA:-$PROJECT/data/ecoli_raw}   # ecoli_v2 for the extended graph
GAT_OUT=${GAT_OUT:-$PROJECT/results/gat}  # override to write a separate sweep, e.g. results/gat_curves
mkdir -p "$GAT_OUT"
python check_env.py

# SUITE=audit (original 40 configs) | v3 (revised architecture); MAX_STEPS / PATIENCE override training length
python -u run_gat_sweep.py --out "$GAT_OUT" --splits 5 --suite "${SUITE:-audit}" \
    --shard "$SLURM_ARRAY_TASK_ID" --nshards "$SLURM_ARRAY_TASK_COUNT" \
    --max_steps "${MAX_STEPS:-600}" --patience "${PATIENCE:-10}"
