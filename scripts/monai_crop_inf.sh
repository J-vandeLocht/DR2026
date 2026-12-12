#!/bin/bash
#SBATCH --nodes=1
#SBATCH --partition=A40short
#SBATCH --time=08:00:00
#SBATCH --gpus=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8

# One-time crop step for the cls stage (one file: monai_preproc/crop_inf.py).
# Crops the raw informative frames with the CHOSEN seg config (SEG_CONFIG, default
# unet_b1_768 -- the best of the first grid search) using the seg checkpoints saved
# under $SEG_MODELS_ROOT/$SEG_CONFIG/seg/ (default monai_preproc/results/monai_sweep_full5/models):
# largest-CC + ellipse-fit mask, each frame cropped by the seg model of its OWN val
# fold (anti-leakage), square crop -> $CROPS_DIR/<label>/<filename> (default
# $OUT_DIR/crops/$SEG_CONFIG, i.e. monai_preproc/results/monai_sweep_cls/crops/$SEG_CONFIG).
# This step NEVER (re-)trains the seg model. The cls grid search
# (scripts/monai_sweep_cls.sh) reads the crops from there.
#
# Usage: sbatch scripts/monai_crop_inf.sh
#        SEG_CONFIG=unetpp_b1_768 sbatch scripts/monai_crop_inf.sh    # a UNet++ seg model
#        FOLDS="0 1" sbatch scripts/monai_crop_inf.sh                 # subset of folds

set -e
source ~/.bashrc
conda activate job_new
cd "${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"

SEG_CONFIG=${SEG_CONFIG:-unet_b1_768}
SEG_MODELS_ROOT=${SEG_MODELS_ROOT:-monai_preproc/results/monai_sweep_full5/models}
OUT_DIR=${OUT_DIR:-monai_preproc/results/monai_sweep_cls}
CROPS_DIR=${CROPS_DIR:-$OUT_DIR/crops/$SEG_CONFIG}
FOLDS=${FOLDS:-"0 1 2 3 4"}
BATCH_SIZE=${BATCH_SIZE:-16}
NUM_WORKERS=${NUM_WORKERS:-8}
INFO_SPLIT_CSV=${INFO_SPLIT_CSV:-informative_frames/split_info_5fold_paxos2025_from_q5v3.csv}
INFO_IMG_DIR=${INFO_IMG_DIR:-data/informative_frames/frames_raw_extract}

python -u -m monai_preproc.crop_inf \
  --seg_config "$SEG_CONFIG" \
  --seg_models_root "$SEG_MODELS_ROOT" \
  --out_dir "$CROPS_DIR" \
  --folds $FOLDS \
  --batch_size "$BATCH_SIZE" \
  --split_csv "$INFO_SPLIT_CSV" \
  --input_dir "$INFO_IMG_DIR"
