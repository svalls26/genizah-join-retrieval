#!/bin/bash
# Stage 2 — DINOv3 token extraction for the proposed system.
# Frozen DINOv3 ViT-L/16, layer 18, 256 px crops, raw rendering, patch units.
# bfloat16 is mandatory: DINOv3 overflows fp16 in block 1 and returns NaN.
#
#   # once, to fit the token PCA on the train fold:
#   sbatch --export=ALL,STAGE=fit slurm/stage2_tokens.sbatch
#   # then, sharded extraction:
#   sbatch --array=0-63 --export=ALL,STAGE=extract,NSHARDS=64 slurm/stage2_tokens.sbatch
#
#SBATCH --job-name=genizah-stage2
#SBATCH --account=CHANGE_ME
#SBATCH --partition=ampere
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --error=logs/%x-%A_%a.out
set -euo pipefail

PY="${GENIZAH_PYTHON_STAGE2:?set GENIZAH_PYTHON_STAGE2 to the stage-2 interpreter}"
REPO="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO/src"

STAGE="${STAGE:-extract}"
SHARD="${SLURM_ARRAY_TASK_ID:-0}"
NSHARDS="${NSHARDS:-1}"

srun "$PY" extract_tokens2.py \
    --stage "$STAGE" --tag proposed \
    --crop 256 --rendering raw --grans patches --layers 18 \
    --shard "$SHARD" --nshards "$NSHARDS"
