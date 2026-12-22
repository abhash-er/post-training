#!/bin/bash
#SBATCH --job-name=ja-dedupe
#SBATCH --partition=capella
#SBATCH --account=p_neurasearch
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=400G
#SBATCH --time=04:00:00
#SBATCH --array=0-2
#SBATCH --output=/data/horse/ws/abjh468i-sft_to_dpo/prelude_ratio_study/logs/%x_%A_%a.out
#
# Judge ablation, step 2 (Capella): the production exact + embedding near-dedupe (synthgen
# production/35lang_run/run_embed_dedupe.py; MiniLM >= 0.97, LaBSE >= 0.96 for mt/ga/eu/is, within language)
# on each sampled pool: 0 nojudge, 1 rejected, 2 strict. Runs in the post-training uv venv
# (torch + sentence-transformers), no container.
set -uo pipefail
W=/data/horse/ws/abjh468i-sft_to_dpo/prelude_ratio_study
ARMS=(nojudge rejected strict); ARM=${ARMS[$SLURM_ARRAY_TASK_ID]}
D=$W/data/datasets/prelude_ratio_study/judge_ablation
REPO=$W/repos/synthgen
PY=$W/repos/post-training/.venv/bin/python
MODEL=$W/data/models/paraphrase-ml-minilm
OVR=$W/data/synthgen/production/35lang_run/embed_dedupe_lang_overrides.capella.json
export PYTHONPATH=$REPO HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1

# the overrides file carries MN5 paths for LaBSE; rewrite them to this workspace once
[ -f "$OVR" ] || sed "s#/gpfs/scratch/ehpc532/eit234648/models#$W/data/models#g" \
    $W/data/synthgen/production/35lang_run/embed_dedupe_lang_overrides.json > "$OVR"
[ -f "$D/$ARM.jsonl" ] || { echo "FATAL: $D/$ARM.jsonl missing (run judge_ablation_select first)" >&2; exit 2; }
$PY -c "from sentence_transformers import SentenceTransformer; m=SentenceTransformer('$MODEL'); print('embedder ok, dim', m.get_sentence_embedding_dimension())" || exit 3

echo "[ja-dedupe] $ARM start $(date) on $(hostname)"
$PY "$REPO/production/35lang_run/run_embed_dedupe.py" \
  --input  "$D/$ARM.jsonl" \
  --output "$D/$ARM.dedup_embed.jsonl" \
  --report "$D/$ARM.dedup_embed.report.json" \
  --embedding-model "$MODEL" \
  --embedding-device cuda \
  --embedding-threshold 0.97 \
  --lang-overrides "$OVR" \
  --embedding-workers 4
RC=$?
echo "[ja-dedupe] $ARM exit $RC $(date)"
exit $RC
