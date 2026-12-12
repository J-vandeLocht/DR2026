#!/bin/bash
#SBATCH --nodes=1
#SBATCH --partition=A40devel
#SBATCH --time=01:00:00
#SBATCH --gpus=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8

# Lens-swap experiment: UNet-B0 vs UNet++-B0 at 256x256, each trained "normal"
# and "special" (lens swapped into a same-cluster frame). All outputs (checkpoints,
# TensorBoard runs, val plots, metrics CSV) go under $OUT_DIR (default
# lens_swap_train/results/). The final metrics of the best checkpoints are written
# to $OUT_DIR/metrics_best_checkpoints.csv.
#
# Usage: sbatch scripts/lens_swap_train.sh                        # fold 0, 40 epochs (like cropping)
#        FOLD=1 sbatch scripts/lens_swap_train.sh               # another fold
#        EPOCHS=5 sbatch scripts/lens_swap_train.sh              # quick smoke run
#        FOLD=0 EPOCHS=25 BATCH_SIZE=32 K=10 sbatch scripts/lens_swap_train.sh

set -e
source ~/.bashrc
conda activate job_new
cd "${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"

OUT_DIR=${OUT_DIR:-lens_swap_train/results}
FOLD=${FOLD:-0}             # single fold, or: FOLD="0 1 2 3 4" for all 5 folds
EPOCHS=${EPOCHS:-}
PATIENCE=${PATIENCE:-}
BATCH_SIZE=${BATCH_SIZE:-}
LR=${LR:-}
K=${K:-10}                   # number of lens-size clusters for the swap groups (seg and cls)
MODES=${MODES:-}              # e.g. MODES="normal" re-runs only the baseline runs
STAGE=${STAGE:-both}        # seg | cls | both
IMG_SIZES=${IMG_SIZES:-"256 128"}
NUM_WORKERS=${NUM_WORKERS:-8}

CMD=(python -u -m lens_swap_train.train --stage "$STAGE" --folds $FOLD --k "$K"
     --img_sizes $IMG_SIZES --out_dir "$OUT_DIR" --num_workers "$NUM_WORKERS")
if [ -n "$MODES" ]; then CMD+=(--modes $MODES); fi
if [ -n "$EPOCHS" ]; then CMD+=(--epochs "$EPOCHS"); fi
if [ -n "$CLS_EPOCHS" ]; then CMD+=(--cls_epochs "$CLS_EPOCHS"); fi
if [ -n "$PATIENCE" ]; then CMD+=(--patience "$PATIENCE"); fi
if [ -n "$BATCH_SIZE" ]; then CMD+=(--batch_size "$BATCH_SIZE"); fi
if [ -n "$CLS_BATCH_SIZE" ]; then CMD+=(--cls_batch_size "$CLS_BATCH_SIZE"); fi
if [ -n "$LR" ]; then CMD+=(--lr "$LR"); fi

echo "Running: ${CMD[*]}"
"${CMD[@]}"
