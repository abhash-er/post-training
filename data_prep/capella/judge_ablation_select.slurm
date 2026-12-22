#!/bin/bash
#SBATCH --job-name=ja-select
#SBATCH --partition=capella
#SBATCH --account=p_neurasearch
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --time=04:00:00
#SBATCH --output=/data/horse/ws/abjh468i-sft_to_dpo/prelude_ratio_study/logs/%x_%j.out
#
# Judge ablation, step 1 (Capella): sample the nojudge / rejected / strict pools from the raw generations.
# Plain python, streams loc_gen.jsonl (23 GB) once. $PRS_ROOT mirrors the MN5 tree (rsync -R from transfer1).
set -uo pipefail
W=/data/horse/ws/abjh468i-sft_to_dpo/prelude_ratio_study
export PRS_ROOT=$W/data
cd $W/repos/post-training/data_prep
$W/repos/post-training/.venv/bin/python -u select_judge_ablation.py
