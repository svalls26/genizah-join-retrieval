#!/bin/bash
# Stage 1 — kraken baseline segmentation, ink localisation, patch placement.
# Sharded array; each shard is sized to stay inside a 1 h wall.
# Resumable: a fragment whose output parquets all exist is skipped.
#
#   sbatch --array=0-15 --export=ALL,NSHARDS=16 slurm/stage1_detect.sbatch
#
#SBATCH --job-name=genizah-stage1
#SBATCH --account=CHANGE_ME
#SBATCH --partition=ampere
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --error=logs/%x-%A_%a.out
set -euo pipefail

PY="${GENIZAH_PYTHON_STAGE1:?set GENIZAH_PYTHON_STAGE1 to the stage-1 interpreter}"
REPO="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO/src"

SHARD="${SLURM_ARRAY_TASK_ID:-0}"
NSHARDS="${NSHARDS:-1}"

srun "$PY" detect_kraken.py \
    --shard "$SHARD" \
    --nshards "$NSHARDS" \
    --out-root "${GENIZAH_RUN_ROOT:-$REPO/runs}"
