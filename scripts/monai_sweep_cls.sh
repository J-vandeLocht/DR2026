#!/bin/bash
#SBATCH --nodes=1
#SBATCH --partition=A40medium
#SBATCH --time=24:00:00
#SBATCH --gpus=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8

# Cost/performance grid search over the informative-frame CLASSIFIER (cls) configs.
# Separate from the seg sweep: own output folder ($OUT_DIR, default
# monai_preproc/results/monai_sweep_cls) with its own sweep_results.csv + pareto.csv + overview.png
# (PR-AUC vs latency per frame) -- the seg sweep outputs are never touched, and the
# seg model is NEVER retrained here.
#
# Step 1 (one-time, crops the raw informative frames with the chosen seg model, kept
# in $OUT_DIR/crops/$SEG_CONFIG/; uses the seg checkpoints saved by the first grid
# search under monai_preproc/results/monai_sweep_full5/models/$SEG_CONFIG/seg/):
#   python -u -m monai_preproc.crop_inf --seg_config "$SEG_CONFIG"
#   (or: SEG_CONFIG=unet_b1_768 sbatch scripts/monai_crop_inf.sh)
#
# Step 2 (this script): grid-search the cls configs on those crops:
#   sbatch scripts/monai_sweep_cls.sh                          # cls grid, folds 0 1 (quick first pass)
#   FOLDS="0 1 2 3 4" sbatch scripts/monai_sweep_cls.sh         # FINAL RUN: all 5 folds
#   SEG_CONFIG=unetpp_b1_768 sbatch scripts/monai_sweep_cls.sh # a UNet++ seg model instead
#   CLS_ONLY="cls_b4_512,cls_b1_384" EPOCHS=15 sbatch scripts/monai_sweep_cls.sh
#   NO_TRAIN=1 sbatch scripts/monai_sweep_cls.sh               # re-evaluate existing cls checkpoints only
#   PATIENCE=0 sbatch scripts/monai_sweep_cls.sh               # disable early stopping (default: 3)
# Re-render pareto.csv + overview.png from an existing CSV without training:
#   python -u -m monai_preproc.sweep_cls --plot_only monai_preproc/results/monai_sweep_cls/sweep_results.csv

set -e
source ~/.bashrc
conda activate job_new
cd "${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"

OUT_DIR=${OUT_DIR:-monai_preproc/results/monai_sweep_cls}
SEG_CONFIG=${SEG_CONFIG:-unet_b1_768}     # the best seg config of the first grid search (monai_sweep_full5)
FOLDS=${FOLDS:-"0 1"}                     # quick first pass; use FOLDS="0 1 2 3 4" for the final full run
CLS_PRESET=${CLS_PRESET:-cls}
CLS_GRID_JSON=${CLS_GRID_JSON:-}
CLS_ONLY=${CLS_ONLY:-}
EPOCHS=${EPOCHS:-15}
PATIENCE=${PATIENCE:-}
NUM_WORKERS=${NUM_WORKERS:-8}
CROPS_DIR=${CROPS_DIR:-}                  # default: $OUT_DIR/crops/$SEG_CONFIG (written by crop_inf)
INFO_SPLIT_CSV=${INFO_SPLIT_CSV:-informative_frames/split_info_5fold_paxos2025_from_q5v3.csv}

CMD=(python -u -m monai_preproc.sweep_cls --out_dir "$OUT_DIR" --seg_config "$SEG_CONFIG"
     --num_workers "$NUM_WORKERS" --cls_preset "$CLS_PRESET" --epochs "$EPOCHS" --folds $FOLDS
     --info_split_csv "$INFO_SPLIT_CSV")
if [ -n "$CROPS_DIR" ]; then CMD+=(--crops_dir "$CROPS_DIR"); fi
if [ -n "$CLS_GRID_JSON" ]; then CMD+=(--cls_grid "$CLS_GRID_JSON"); fi
if [ -n "$CLS_ONLY" ]; then CMD+=(--cls_only "$CLS_ONLY"); fi
if [ -n "$PATIENCE" ]; then CMD+=(--patience "$PATIENCE"); fi
if [ "$NO_TRAIN" = "1" ]; then CMD+=(--no-train); fi

echo "Running: ${CMD[*]}"
"${CMD[@]}"
