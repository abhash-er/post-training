#!/bin/bash
#SBATCH --job-name=ja-mixes
#SBATCH --account=project_462001516
#SBATCH --partition=dev-g
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=56
#SBATCH --mem=240G
#SBATCH --time=03:00:00
#SBATCH --output=/scratch/project_462001516/abhasjha/prelude-sft-ablations/runs/logs/ja-mixes_%j.out
#
# Judge ablation, step 3 on LUMI: 4,096-token pools and the three Excellent 75% + synthetic EU-35 mixes
# (build_judge_ablation_mixes.py with PRS_ROOT=$B/data, same code as MN5). Needs the deduped pools from
# step 2, the English pools and the qwen3-tokens tokenizer under $B/data.
set -uo pipefail
B=/pfs/lustrep1/scratch/project_462001516/abhasjha/prelude-sft-ablations
S=/pfs/lustrep3/scratch/project_465002530/containers/post-training-rocm7.2.4-py3.12-torch2.9.1-trl1.7.0-olmo-patched-deepspeedv0.19.3.sif
mkdir -p $B/runs/logs
singularity exec --bind /pfs/lustrep1/scratch/project_462001516 \
  --env PYTHONPATH=$B/overlays/mn5-match:$B/code/post-training/src --env PRS_ROOT=$B/data \
  --env TOKENIZERS_PARALLELISM=false --env HF_HUB_OFFLINE=1 --env TRANSFORMERS_OFFLINE=1 \
  "$S" bash -c "cd $B/code/post-training/data_prep && /opt/venv/bin/python -u build_judge_ablation_mixes.py"
