#!/bin/bash
#SBATCH --job-name=ja-mixes
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=40
#SBATCH --time=03:00:00
#SBATCH --partition=acc
#SBATCH --account=ehpc532
#SBATCH --qos=acc_ehpc
#SBATCH --output=/gpfs/scratch/ehpc532/eit234648/post-training/data_prep/logs/judge_ablation_mixes_%j.out
#
# Step 3 of the judge ablation: 4k-token pools + the three Excellent 75% + synthetic EU-35 mixes.
set -uo pipefail
module load singularity/4.1.5
REPO=/gpfs/scratch/ehpc532/eit234648/post-training
singularity exec --bind /gpfs/scratch/ehpc532 "$REPO/containers/torch-base" bash -c "
  export PATH=$REPO/containers/trl-venv/bin:\$PATH TOKENIZERS_PARALLELISM=false
  cd $REPO/data_prep && python -u build_judge_ablation_mixes.py
"
