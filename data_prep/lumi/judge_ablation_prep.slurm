#!/bin/bash
#SBATCH --job-name=ja-prep
#SBATCH --account=project_462001516
#SBATCH --partition=dev-g
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=56
#SBATCH --mem=240G
#SBATCH --time=03:00:00
#SBATCH --output=/scratch/project_462001516/abhasjha/prelude-sft-ablations/runs/logs/ja-prep_%j.out
#
# Judge ablation, steps 2+3 on LUMI in ONE job (dev-g allows very few submitted jobs per account, so no array
# and no dependency chain): the production exact + embedding near-dedupe for the three arms in sequence,
# then the 4,096-token pools and the three Excellent 75% + synthetic EU-35 mixes. Same code as MN5
# (synthgen run_embed_dedupe.py, build_judge_ablation_mixes.py with PRS_ROOT=$B/data).
set -uo pipefail
B=/pfs/lustrep1/scratch/project_462001516/abhasjha/prelude-sft-ablations
S=/pfs/lustrep3/scratch/project_465002530/containers/post-training-rocm7.2.4-py3.12-torch2.9.1-trl1.7.0-olmo-patched-deepspeedv0.19.3.sif
D=$B/data/datasets/prelude_ratio_study/judge_ablation
MODEL=$B/data/models/paraphrase-ml-minilm
OVR=$B/data/synthgen/production/35lang_run/embed_dedupe_lang_overrides.lumi.json
[ -f "$OVR" ] || sed "s#/gpfs/scratch/ehpc532/eit234648/models#$B/data/models#g" \
    $B/data/synthgen/production/35lang_run/embed_dedupe_lang_overrides.json > "$OVR"
export MIOPEN_USER_DB_PATH=/tmp/$(whoami)-miopen-$SLURM_JOB_ID MIOPEN_CUSTOM_CACHE_DIR=/tmp/$(whoami)-miopen-$SLURM_JOB_ID
COMMON="--bind /pfs/lustrep1/scratch/project_462001516 --env HF_HUB_OFFLINE=1 --env TRANSFORMERS_OFFLINE=1 --env TOKENIZERS_PARALLELISM=false --env OMP_NUM_THREADS=1"
for ARM in nojudge rejected strict; do
  if [ -s "$D/$ARM.dedup_embed.jsonl" ]; then echo "[ja-prep] $ARM already deduped, skipping"; continue; fi
  echo "[ja-prep] dedupe $ARM start $(date)"
  singularity exec $COMMON --env PYTHONPATH=$B/overlays/mn5-match:$B/overlays/st-overlay:$B/code/synthgen "$S" \
    /opt/venv/bin/python "$B/code/synthgen/production/35lang_run/run_embed_dedupe.py" \
    --input "$D/$ARM.jsonl" --output "$D/$ARM.dedup_embed.jsonl" --report "$D/$ARM.dedup_embed.report.json" \
    --embedding-model "$MODEL" --embedding-device cuda --embedding-threshold 0.97 \
    --lang-overrides "$OVR" --embedding-workers 4 || { echo "[ja-prep] dedupe $ARM FAILED"; exit 2; }
  echo "[ja-prep] dedupe $ARM done $(date)"
done
echo "[ja-prep] mixes start $(date)"
singularity exec $COMMON --env PYTHONPATH=$B/overlays/mn5-match:$B/code/post-training/src --env PRS_ROOT=$B/data "$S" \
  bash -c "cd $B/code/post-training/data_prep && /opt/venv/bin/python -u build_judge_ablation_mixes.py" || { echo "[ja-prep] mixes FAILED"; exit 3; }
echo "[ja-prep] ALL DONE $(date)"
