#!/bin/bash
#SBATCH --job-name=ja-dedupe
#SBATCH --account=project_462001516
#SBATCH --partition=dev-g
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=32
#SBATCH --mem=240G
#SBATCH --time=03:00:00
#SBATCH --array=0-2
#SBATCH --output=/scratch/project_462001516/abhasjha/prelude-sft-ablations/runs/logs/ja-dedupe_%A_%a.out
#
# Judge ablation, step 2 on LUMI: the production exact + embedding near-dedupe (synthgen
# production/35lang_run/run_embed_dedupe.py; MiniLM >= 0.97, LaBSE >= 0.96 for mt/ga/eu/is, within language)
# on each pool selected on MN5: 0 nojudge, 1 rejected, 2 strict. Runs in the ROCm container with the
# sentence-transformers overlay; embedders and pools were pulled from MN5 into $B/data (rsync -R layout).
set -uo pipefail
B=/pfs/lustrep1/scratch/project_462001516/abhasjha/prelude-sft-ablations
S=/pfs/lustrep3/scratch/project_465002530/containers/post-training-rocm7.2.4-py3.12-torch2.9.1-trl1.7.0-olmo-patched-deepspeedv0.19.3.sif
ARMS=(nojudge rejected strict); ARM=${ARMS[$SLURM_ARRAY_TASK_ID]}
D=$B/data/datasets/prelude_ratio_study/judge_ablation
MODEL=$B/data/models/paraphrase-ml-minilm
OVR=$B/data/synthgen/production/35lang_run/embed_dedupe_lang_overrides.lumi.json
[ -f "$OVR" ] || sed "s#/gpfs/scratch/ehpc532/eit234648/models#$B/data/models#g" \
    $B/data/synthgen/production/35lang_run/embed_dedupe_lang_overrides.json > "$OVR"
[ -f "$D/$ARM.jsonl" ] || { echo "FATAL: $D/$ARM.jsonl missing" >&2; exit 2; }
mkdir -p $B/runs/logs
export MIOPEN_USER_DB_PATH=/tmp/$(whoami)-miopen-$SLURM_JOB_ID MIOPEN_CUSTOM_CACHE_DIR=/tmp/$(whoami)-miopen-$SLURM_JOB_ID
echo "[ja-dedupe] $ARM start $(date) on $(hostname)"
singularity exec --bind /pfs/lustrep1/scratch/project_462001516 \
  --env PYTHONPATH=$B/overlays/mn5-match:$B/overlays/st-overlay:$B/code/synthgen \
  --env HF_HUB_OFFLINE=1 --env TRANSFORMERS_OFFLINE=1 --env TOKENIZERS_PARALLELISM=false --env OMP_NUM_THREADS=1 \
  "$S" /opt/venv/bin/python "$B/code/synthgen/production/35lang_run/run_embed_dedupe.py" \
  --input  "$D/$ARM.jsonl" --output "$D/$ARM.dedup_embed.jsonl" --report "$D/$ARM.dedup_embed.report.json" \
  --embedding-model "$MODEL" --embedding-device cuda --embedding-threshold 0.97 \
  --lang-overrides "$OVR" --embedding-workers 4
RC=$?; echo "[ja-dedupe] $ARM exit $RC $(date)"; exit $RC
