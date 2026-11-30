#!/bin/bash
#SBATCH --nodes=1
#SBATCH --partition=A40short
#SBATCH --time=08:00:00
#SBATCH --gpus=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8

# Paxos2025 informative-frame selection experiment: train the selection model over the
# 5 folds, on the frames cropped by scripts/crop_frames.sh
# (data/informative_frames/frames_cropped), with the folds from
# informative_frames/split_info_5fold_paxos2025_from_q5v3.csv (built by
# cropping.make_splits_from_q5v3.py from the q5_v3 patient-level splits).
# Default model: the EfficientNet-B4 classifier. ARCH=unet|unetpp (with ENCODER_NAME=...)
# trains the smp segmentation-style selector instead; CONFIG=<grid name> takes a config
# from informative_frames/configs.py (preset 'arch'). Models are saved to
# $OUT_DIR/cls_fold_<fold>.pth with a cls_fold_<fold>.json config sidecar.
# For the full architecture grid use scripts/classify_sweep.sh.
#
# Prerequisites (run from the repo root first):
#   python -u -m cropping.make_splits_from_q5v3
#   sbatch scripts/crop_frames.sh
#
# Usage: sbatch scripts/train_classify.sh
#        FOLDS="0" bash scripts/train_classify.sh                          (subset of folds)
#        ARCH=unetpp ENCODER_NAME=efficientnet-b0 IMG_SIZE=384 OUT_DIR=results/classify_sweep/models/unetpp_b0_384 \
#          bash scripts/train_classify.sh

source ~/.bashrc
conda activate job_new

FOLDS=${FOLDS:-"0 1 2 3 4"}
EPOCHS=${EPOCHS:-15}
IMG_BASE=${IMG_BASE:-data/informative_frames}
SPLITS_DIR=${SPLITS_DIR:-informative_frames}
OUT_DIR=${OUT_DIR:-informative_frames/models}
BATCH_SIZE=${BATCH_SIZE:-16}
NUM_WORKERS=${NUM_WORKERS:-8}
ARCH=${ARCH:-}
ENCODER_NAME=${ENCODER_NAME:-}
IMG_SIZE=${IMG_SIZE:-}
CONFIG=${CONFIG:-}

EXTRA=()
if [ -n "$CONFIG" ]; then EXTRA+=(--config "$CONFIG"); fi
if [ -n "$ARCH" ]; then EXTRA+=(--arch "$ARCH"); fi
if [ -n "$ENCODER_NAME" ]; then EXTRA+=(--encoder_name "$ENCODER_NAME"); fi
if [ -n "$IMG_SIZE" ]; then EXTRA+=(--img_size "$IMG_SIZE"); fi

for fold in $FOLDS; do
  echo "=== train classifier fold=$fold epochs=$EPOCHS ${EXTRA[*]} ==="
  python -u -m informative_frames.classify_frames \
    --fold "$fold" --epochs "$EPOCHS" \
    --img_base "$IMG_BASE" --split_dir "$SPLITS_DIR" --models_dir "$OUT_DIR" \
    --batch_size "$BATCH_SIZE" --num_workers "$NUM_WORKERS" "${EXTRA[@]}"
done

echo "All classifier training runs finished. Models in $OUT_DIR"
