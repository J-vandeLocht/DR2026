#!/bin/bash
#SBATCH --nodes=1
#SBATCH --partition=A40medium
#SBATCH --time=48:00:00
#SBATCH --gpus=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8

# Architecture search sweep over the informative-frame selection configs
# (informative_frames/configs.py, preset 'arch': the EfficientNet-B4 baseline plus
# unet AND unet++ at b0@384 and b4@512 -- a few configs covering the landscape).
# Trains + evaluates every config on the leakage-free q5_v3 val folds and writes
# $OUT_DIR/sweep_results.csv + fold_metrics.csv + overview.png (mean PR-AUC per config,
# colored by arch). Checkpoints go to $OUT_DIR/models/<config>/cls_fold_<fold>.pth
# with a cls_fold_<fold>.json config sidecar.
#
# Prerequisites (run from the repo root first):
#   python -u -m cropping.make_splits_from_q5v3
#   sbatch scripts/crop_frames.sh          # frames_cropped/<label>/ consumed here
#
# Usage: sbatch scripts/classify_sweep.sh                        # full grid, all 5 folds
#        ONLY="unetpp_b4_512,unet_b4_512" FOLDS="0 1" EPOCHS=10 sbatch scripts/classify_sweep.sh
#        GRID_JSON=my_grid.json sbatch scripts/classify_sweep.sh   # custom/extended grid (UNet config)
#        NO_TRAIN=1 sbatch scripts/classify_sweep.sh                # re-evaluate existing checkpoints
# Re-render overview.png from an existing CSV without training:
#        python -u -m informative_frames.sweep --plot_only results/classify_sweep/sweep_results.csv

set -e
source ~/.bashrc
conda activate job_new
cd "${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"

OUT_DIR=${OUT_DIR:-results/classify_sweep}
PRESET=${PRESET:-arch}
GRID_JSON=${GRID_JSON:-}
ONLY=${ONLY:-}
FOLDS=${FOLDS:-"0 1 2 3 4"}
EPOCHS=${EPOCHS:-}
NUM_WORKERS=${NUM_WORKERS:-8}
IMG_BASE=${IMG_BASE:-data/informative_frames}
SPLITS_DIR=${SPLITS_DIR:-informative_frames}

CMD=(python -u -m informative_frames.sweep --out_dir "$OUT_DIR" --num_workers "$NUM_WORKERS"
     --preset "$PRESET" --folds $FOLDS --img_base "$IMG_BASE" --split_dir "$SPLITS_DIR")
if [ -n "$GRID_JSON" ]; then CMD+=(--grid "$GRID_JSON"); fi
if [ -n "$ONLY" ]; then CMD+=(--only "$ONLY"); fi
if [ -n "$EPOCHS" ]; then CMD+=(--epochs "$EPOCHS"); fi
if [ "$NO_TRAIN" = "1" ]; then CMD+=(--no-train); fi

echo "Running: ${CMD[*]}"
"${CMD[@]}"
