#!/bin/bash
#SBATCH --job-name=ja-mixes
#SBATCH --partition=capella
#SBATCH --account=p_neurasearch
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=200G
#SBATCH --time=04:00:00
#SBATCH --output=/data/horse/ws/abjh468i-sft_to_dpo/prelude_ratio_study/logs/%x_%j.out
#
# Judge ablation, step 3 (Capella): 4,096-token pools and the three Excellent 75% + synthetic EU-35 mixes
# (nojudge / rejected / strict), same English rows and nested sampling as r12. Needs the dolci_en and
# excellent_instruct pools and the qwen3-tokens tokenizer under $PRS_ROOT.
set -uo pipefail
W=/data/horse/ws/abjh468i-sft_to_dpo/prelude_ratio_study
export PRS_ROOT=$W/data TOKENIZERS_PARALLELISM=false
cd $W/repos/post-training/data_prep
$W/repos/post-training/.venv/bin/python -u build_judge_ablation_mixes.py
