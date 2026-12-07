#!/bin/bash
#SBATCH --job-name=build-mix-noka
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=40
#SBATCH --time=01:00:00
#SBATCH --partition=acc
#SBATCH --account=ehpc532
#SBATCH --qos=acc_debug
#SBATCH --output=/gpfs/scratch/ehpc532/eit234648/post-training/data_prep/logs/build_mix_noka_%j.out
#
# Build the Excellent-Instruct 75% + synthetic 34-language (no Georgian) mix.
# Pools already exist, so this is phase B only (a few minutes).

set -uo pipefail
module load singularity/4.1.5
REPO=/gpfs/scratch/ehpc532/eit234648/post-training
singularity exec --bind /gpfs/scratch/ehpc532 "$REPO/containers/torch-base" bash -c "
  export PATH=$REPO/containers/trl-venv/bin:\$PATH TOKENIZERS_PARALLELISM=false
  cd $REPO/data_prep && python -u build_mix_no_georgian.py
"
