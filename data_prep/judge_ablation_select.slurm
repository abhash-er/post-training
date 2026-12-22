#!/bin/bash
#SBATCH --job-name=ja-select
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=20
#SBATCH --time=03:00:00
#SBATCH --partition=acc
#SBATCH --account=ehpc532
#SBATCH --qos=acc_ehpc
#SBATCH --output=/gpfs/scratch/ehpc532/eit234648/post-training/data_prep/logs/judge_ablation_select_%j.out
#
# Step 1 of the judge ablation: sample the nojudge / rejected / strict pools from the raw generations.
# Pure python, streams the 24 GB loc_gen.jsonl once (~20-40 min); the GPU is only the price of an acc node.
set -uo pipefail
cd /gpfs/scratch/ehpc532/eit234648/post-training/data_prep
python3 -u select_judge_ablation.py
