#!/bin/bash
# Stage 3 — VLAD descriptor, PCA-whitening and cosine ranking.
# CPU only: no PyTorch, no scikit-learn.
#
#   sbatch --export=ALL,STAGE=plan                       slurm/stage3_descriptor.sbatch
#   sbatch --array=0-7 --export=ALL,STAGE=desc,NSHARDS=8 slurm/stage3_descriptor.sbatch
#   sbatch --export=ALL,STAGE=score,FOLD=test            slurm/stage3_descriptor.sbatch
#
# Run in that order: plan assigns each fragment to a shard, desc builds the
# descriptors, score ranks the corpus and writes results.csv / per_query.csv.
#
#SBATCH --job-name=genizah-stage3
#SBATCH --account=CHANGE_ME
#SBATCH --partition=icelake
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --error=logs/%x-%A_%a.out
set -euo pipefail

PY="${GENIZAH_PYTHON_STAGE3:?set GENIZAH_PYTHON_STAGE3 to the stage-3 interpreter}"
REPO="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO/src"

SHARD="${SLURM_ARRAY_TASK_ID:-0}"
NSHARDS="${NSHARDS:-1}"

srun "$PY" s2_pipeline.py \
    --stage "${STAGE:-desc}" \
    --shard "$SHARD" --nshards "$NSHARDS" \
    --fold "${FOLD:-test}"
