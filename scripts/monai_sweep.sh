#!/bin/bash
#SBATCH --nodes=1
#SBATCH --partition=A40medium
#SBATCH --time=24:00:00
#SBATCH --gpus=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8

# Cost/performance sweep over the MONAI pre-processing configs.
# Default (seg stage): the "arch" preset (configs.py ARCH_GRID) -- a grid search over
# UNet (MONAI FlexibleUNet) vs UNet++ (smp UnetPlusPlus), both with ImageNet-
# pretrained EfficientNet encoders, across backbone x input-size combos.
# With CLS=1 (cls stage): a grid search over the informative-frame CLASSIFIER configs
# (configs.py CLS_ARCH_GRID), run on the frames cropped by ONE seg config (SEG_CONFIG,
# default unet_b1_768; any unet_* or unetpp_* entry works -- sidecars pick the arch).
# Trains + evaluates every config on the leakage-free q5_v3 val folds and writes
# $OUT_DIR/sweep_results.csv + pareto.csv + overview.png (perf-vs-time plot, one panel
# per stage). Cls crops go to $OUT_DIR/crops/<SEG_CONFIG>/ (largest-CC + ellipse-fit
# mask, each frame cropped by its own val-fold seg model). Training logs go to
# TensorBoard under $OUT_DIR/models/<config>/<stage>/runs/.
#
# Usage: sbatch scripts/monai_sweep.sh                        # seg arch grid, folds 0 1 (quick first pass)
#        FOLDS="0 1 2 3 4" sbatch scripts/monai_sweep.sh      # FINAL RUN: all 5 folds
#        ONLY="unet_b1_512,unetpp_b1_512" EPOCHS=10 sbatch scripts/monai_sweep.sh
#        NO_TRAIN=1 sbatch scripts/monai_sweep.sh             # re-evaluate existing checkpoints only
#        PATIENCE=0 sbatch scripts/monai_sweep.sh             # disable early stopping (default: 3)
#        PRESET=default sbatch scripts/monai_sweep.sh         # original mixed grid (reference)
#        CLS=1 sbatch scripts/monai_sweep.sh                  # cls grid search (crops by SEG_CONFIG)
#        CLS=1 SEG_CONFIG=unetpp_b1_768 sbatch scripts/monai_sweep.sh   # Unet++ seg config
#        CLS=1 CLS_ONLY="cls_b4_512,cls_b1_384" FOLDS="0 1" CLS_EPOCHS=15 sbatch scripts/monai_sweep.sh
#        CLS=1 SEG=1 sbatch scripts/monai_sweep.sh            # seg grid AND cls stage in one job
# Re-render pareto.csv + overview.png from an existing CSV without training:
#        python -u -m monai_preproc.sweep --plot_only results/monai_sweep/sweep_results.csv

set -e
source ~/.bashrc
conda activate job_new
cd "${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"

OUT_DIR=${OUT_DIR:-results/monai_sweep}
PRESET=${PRESET:-arch}
FOLDS=${FOLDS:-"0 1"}          # quick first pass; use FOLDS="0 1 2 3 4" for the final full run
GRID_JSON=${GRID_JSON:-}
ONLY=${ONLY:-}
EPOCHS=${EPOCHS:-40}
PATIENCE=${PATIENCE:-}
NUM_WORKERS=${NUM_WORKERS:-8}
CLS=${CLS:-0}
SEG=${SEG:-0}
CLS_PRESET=${CLS_PRESET:-cls}
CLS_GRID_JSON=${CLS_GRID_JSON:-}
CLS_ONLY=${CLS_ONLY:-}
SEG_CONFIG=${SEG_CONFIG:-unet_b1_768}
CLS_EPOCHS=${CLS_EPOCHS:-}
CLS_PATIENCE=${CLS_PATIENCE:-}
INFO_SPLIT_CSV=${INFO_SPLIT_CSV:-informative_frames/split_info_5fold_paxos2025_from_q5v3.csv}
INFO_IMG_DIR=${INFO_IMG_DIR:-data/informative_frames/frames_raw_extract}

CMD=(python -u -m monai_preproc.sweep --out_dir "$OUT_DIR" --num_workers "$NUM_WORKERS"
     --preset "$PRESET" --epochs "$EPOCHS" --folds $FOLDS
     --info_split_csv "$INFO_SPLIT_CSV" --info_img_dir "$INFO_IMG_DIR")
if [ -n "$GRID_JSON" ]; then CMD+=(--grid "$GRID_JSON"); fi
if [ -n "$PATIENCE" ]; then CMD+=(--patience "$PATIENCE"); fi
if [ -n "$ONLY" ]; then CMD+=(--only "$ONLY"); fi
if [ "$NO_TRAIN" = "1" ]; then CMD+=(--no-train); fi
if [ "$CLS" = "1" ]; then
  CMD+=(--cls --seg_config "$SEG_CONFIG" --cls_preset "$CLS_PRESET")
  if [ "$SEG" = "1" ]; then CMD+=(--seg); fi
  if [ -n "$CLS_GRID_JSON" ]; then CMD+=(--cls_grid "$CLS_GRID_JSON"); fi
  if [ -n "$CLS_ONLY" ]; then CMD+=(--cls_only "$CLS_ONLY"); fi
  if [ -n "$CLS_EPOCHS" ]; then CMD+=(--cls_epochs "$CLS_EPOCHS"); fi
  if [ -n "$CLS_PATIENCE" ]; then CMD+=(--cls_patience "$CLS_PATIENCE"); fi
fi

echo "Running: ${CMD[*]}"
"${CMD[@]}"
