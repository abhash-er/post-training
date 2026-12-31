#!/bin/bash
#SBATCH --job-name=ja-mixes-smoke
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=40
#SBATCH --time=00:40:00
#SBATCH --partition=acc
#SBATCH --account=ehpc532
#SBATCH --qos=acc_debug
#SBATCH --output=/gpfs/scratch/ehpc532/eit234648/post-training/data_prep/logs/judge_ablation_mixes_smoke_%j.out
# Debug-queue test of the pools + mixes stage alone on the smoke pools (JA_SMOKE=1, non-empty languages only).
set -uo pipefail
module load singularity/4.1.5
REPO=/gpfs/scratch/ehpc532/eit234648/post-training
singularity exec --bind /gpfs/scratch/ehpc532 "$REPO/containers/torch-base" bash -c "
  export PATH=$REPO/containers/trl-venv/bin:\$PATH TOKENIZERS_PARALLELISM=false JA_SMOKE=1
  cd $REPO/data_prep && python -u build_judge_ablation_mixes.py" && echo MIXES-SMOKE-OK
