#!/bin/bash
#SBATCH --nodes=1
#SBATCH --partition=A100short
#SBATCH --time=08:00:00
#SBATCH --gpus=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32

# Paxos2025 production pipeline: score the 302 q5_v3 videos in data/dr_videos with the
# 5-fold seg + cls models (per video, the fold model of its val fold from
# the seg/cls training split CSVs -- never trained on that video; unknown videos get the
# full 5-fold probability ensembles) and write the cleaned clips,
# per-frame probability txt files and plots to data/ensemble_results_paxos2025_q5v3/.
#
# Prerequisites: trained checkpoints in cropping/models (seg_fold_<i>.pth)
# and informative_frames/models (cls_fold_<i>.pth). The seg arch (unet/unet++) and cls
# arch (efficientnet/unet/unetpp) are read from the seg_fold_<i>.json / cls_fold_<i>.json
# sidecars when present; otherwise SEG_ARCH=/CLS_ARCH= (and SEG_ENCODER=/CLS_ENCODER=,
# SEG_IMG_SIZE=/CLS_IMG_SIZE=) force them.
#
# Usage: sbatch scripts/extract_inf_frames.sh
#        TOTAL_GPUS=4 sbatch --array=0-3 scripts/extract_inf_frames.sh   (multi-GPU)
#        SEG_ARCH=unet CLS_ARCH=unetpp SEG_IMG_SIZE=512 CLS_IMG_SIZE=512 sbatch scripts/extract_inf_frames.sh

source ~/.bashrc
conda activate job_new

GPU_ID=${SLURM_ARRAY_TASK_ID:-0}
TOTAL_GPUS=${TOTAL_GPUS:-1}

EXTRA=()
if [ -n "${SEG_ARCH:-}" ]; then EXTRA+=(--seg_arch "$SEG_ARCH"); fi
if [ -n "${SEG_ENCODER:-}" ]; then EXTRA+=(--seg_encoder "$SEG_ENCODER"); fi
if [ -n "${SEG_IMG_SIZE:-}" ]; then EXTRA+=(--seg_img_size "$SEG_IMG_SIZE"); fi
if [ -n "${CLS_ARCH:-}" ]; then EXTRA+=(--cls_arch "$CLS_ARCH"); fi
if [ -n "${CLS_ENCODER:-}" ]; then EXTRA+=(--cls_encoder "$CLS_ENCODER"); fi
if [ -n "${CLS_IMG_SIZE:-}" ]; then EXTRA+=(--cls_img_size "$CLS_IMG_SIZE"); fi

python -u -m informative_frames.extract_inf_frames \
  --gpu_id "$GPU_ID" \
  --total_gpus "$TOTAL_GPUS" \
  --video_dir data/dr_videos \
  --seg_model_dir cropping/models \
  --cls_model_dir informative_frames/models \
  --out_base data/ensemble_results_paxos2025_q5v3 "${EXTRA[@]}"
