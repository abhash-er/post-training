#!/bin/bash
#SBATCH --job-name=ja-smoke
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=80
#SBATCH --time=02:00:00
#SBATCH --partition=acc
#SBATCH --account=ehpc532
#SBATCH --qos=acc_debug
#SBATCH --output=/gpfs/scratch/ehpc532/eit234648/post-training/data_prep/logs/judge_ablation_smoke_%j.out
#
# Debug-queue smoke of the whole judge-ablation data chain on a tiny sample (JA_SMOKE=1):
# select (first 1.5M gen lines, 300 rows/lang/arm) -> embedding dedupe of the 3 arms -> pools + mixes (suffix -smoke).
set -uo pipefail
module load singularity/4.1.5
B=/gpfs/scratch/ehpc532/eit234648
export JA_SMOKE=1
cd $B/post-training/data_prep && python3 -u select_judge_ablation.py || exit 1
D=$B/datasets/prelude_ratio_study/judge_ablation_smoke
SIF=$B/vllm/vllm-v0.22.1.sif; OVL=$B/st_overlay; REPO=$B/synthgen; MODEL=$B/models/paraphrase-ml-minilm
COMMON="--nv --bind /gpfs/scratch/ehpc532 --env PYTHONPATH=$OVL:$REPO --env HF_HOME=$B/.hf_cache --env HF_HUB_OFFLINE=1 --env TRANSFORMERS_OFFLINE=1 --env TOKENIZERS_PARALLELISM=false --env OMP_NUM_THREADS=1"
for ARM in nojudge rejected strict; do
  singularity exec $COMMON "$SIF" python3 "$REPO/production/35lang_run/run_embed_dedupe.py" \
    --input "$D/$ARM.jsonl" --output "$D/$ARM.dedup_embed.jsonl" --report "$D/$ARM.dedup_embed.report.json" \
    --embedding-model "$MODEL" --embedding-device cuda --embedding-threshold 0.97 \
    --lang-overrides "$REPO/production/35lang_run/embed_dedupe_lang_overrides.json" --embedding-workers 4 || exit 2
done
REPO2=$B/post-training
singularity exec --bind /gpfs/scratch/ehpc532 "$REPO2/containers/torch-base" bash -c "
  export PATH=$REPO2/containers/trl-venv/bin:\$PATH TOKENIZERS_PARALLELISM=false JA_SMOKE=1
  cd $REPO2/data_prep && python -u build_judge_ablation_mixes.py" || exit 3
echo SMOKE-OK
