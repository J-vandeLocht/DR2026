#!/bin/bash
#SBATCH --nodes=1
#SBATCH --partition=A40short
#SBATCH --time=08:00:00
#SBATCH --gpus=1
#SBATCH --ntasks=1
#SBATCH --nodelist=node-03
#SBATCH --cpus-per-task=8

# Seg grid search (entry point 1): UNet++ vs UNet, each with EfficientNet
# B4@768 / B1@256 / B0@128, on the leakage-free val folds, one run per fold.
# Writes $OUT_DIR/{results.csv, seg_tradeoff.png, models/<config>/..., eval/<config>/...}.
#
# Usage: sbatch scripts/preproc_seg_grid.sh                     # all 6 configs, 5 folds, special mode
#        FOLDS="0 1" sbatch scripts/preproc_seg_grid.sh        # quick first pass
#        ONLY="unetpp_b0_128,unet_b0_128" sbatch scripts/preproc_seg_grid.sh
#        MODE=normal sbatch scripts/preproc_seg_grid.sh         # disable the lens swap
#        NO_TRAIN=1 sbatch scripts/preproc_seg_grid.sh          # re-evaluate existing checkpoints
#        PATIENCE=3 sbatch scripts/preproc_seg_grid.sh           # enable early stopping (default: off)

set -e
source ~/.bashrc
conda activate job_new
cd "${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"

OUT_DIR=${OUT_DIR:-preproc_experiments/results/seg}
FOLDS=${FOLDS:-"0 1 2 3 4"}
MODE=${MODE:-special}
ONLY=${ONLY:-}
EPOCHS=${EPOCHS:-50}
PATIENCE=${PATIENCE:-}
K=${K:-10}
NUM_WORKERS=${NUM_WORKERS:-8}
AMP=${AMP:-}

CMD=(python -u -m preproc_experiments.run_seg_grid --out_dir "$OUT_DIR" --num_workers "$NUM_WORKERS"
     --mode "$MODE" --epochs "$EPOCHS" --k "$K" --folds $FOLDS)
if [ -n "$ONLY" ]; then CMD+=(--only "$ONLY"); fi
if [ -n "$PATIENCE" ]; then CMD+=(--patience "$PATIENCE"); fi
if [ "$NO_TRAIN" = "1" ]; then CMD+=(--no-train); fi
if [ "$AMP" = "1" ]; then CMD+=(--amp); fi

echo "Running: ${CMD[*]}"
"${CMD[@]}"
