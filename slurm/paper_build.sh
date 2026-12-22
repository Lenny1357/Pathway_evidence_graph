#!/bin/bash
#SBATCH --job-name=pathway_paper_build
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:15:00
#SBATCH --output=logs/paper_build_%j.txt
#SBATCH --error=logs/paper_build_%j.err
set --
source ~/miniforge3/bin/activate
conda activate graph_gen
set -euo pipefail
PROJECT=${PROJECT:-$HOME/pathway_audit}
cd "$PROJECT/code"
export MPLBACKEND=Agg PATHWAY_DATA=$PROJECT/data/ecoli_v3
python plot_ablations.py --results "$PROJECT/results" > /dev/null
python significance_v5.py --results "$PROJECT/results" > /dev/null
python pr_by_abundance.py --scores "$PROJECT/results/scores_xall" --name v5_kegg_XALL_C > /dev/null
cd "$PROJECT/results"
~/miniforge3/envs/latex/bin/tectonic paper.tex 2>&1 | grep -iv "^note:" | grep -i "warning\|error\|overfull\|undefined" || true
ls -la paper.pdf
python "$PROJECT/code/make_overleaf_zip.py" "$PROJECT/results"
