#!/bin/bash
#SBATCH --nodes=1
#SBATCH --partition=A40medium
#SBATCH --time=24:00:00
#SBATCH --gpus=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8

# Cls grid search (entry point 2) for one seg config: crops the raw informative
# frames with the seg checkpoints written by scripts/preproc_seg_grid.sh
# ($SEG_MODELS_ROOT/$SEG_CONFIG/), then grid-searches the cls configs
# (EfficientNet B4@512 / B1@256 / B0@128) on the raw-mask and CC+ellipse crops.
# Writes $OUT_DIR/{results.csv, cls_tradeoff.png, crops/, models/, eval/}.
#
# Usage: SEG_CONFIG=unetpp_b0_128 sbatch scripts/preproc_cls_grid.sh   # 5 folds, special mode
#        SEG_CONFIG=unet_b0_128 FOLDS="0 1" sbatch scripts/preproc_cls_grid.sh
#        SEG_CONFIG=unetpp_b0_128 MODE=normal sbatch scripts/preproc_cls_grid.sh
#        SEG_CONFIG=unetpp_b0_128 ONLY="cls_b0_128" sbatch scripts/preproc_cls_grid.sh
#        SEG_CONFIG=unetpp_b0_128 NO_TRAIN=1 sbatch scripts/preproc_cls_grid.sh

set -e
source ~/.bashrc
conda activate job_new
cd "${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"

SEG_CONFIG=${SEG_CONFIG:-unetpp_b0_128}   # seg config whose checkpoints crop the frames
OUT_DIR=${OUT_DIR:-preproc_experiments/results/cls}
SEG_MODELS_ROOT=${SEG_MODELS_ROOT:-preproc_experiments/results/seg/models}
FOLDS=${FOLDS:-"0 1 2 3 4"}
MODE=${MODE:-special}
ONLY=${ONLY:-}
EPOCHS=${EPOCHS:-15}
PATIENCE=${PATIENCE:-}
K=${K:-10}
NUM_WORKERS=${NUM_WORKERS:-8}
AMP=${AMP:-}
INFO_SPLIT_CSV=${INFO_SPLIT_CSV:-informative_frames/split_info_5fold_paxos2025_from_q5v3.csv}
INFO_IMG_DIR=${INFO_IMG_DIR:-data/informative_frames/frames_raw_extract}

CMD=(python -u -m preproc_experiments.run_cls_grid --seg_config "$SEG_CONFIG"
     --out_dir "$OUT_DIR" --seg_models_root "$SEG_MODELS_ROOT" --num_workers "$NUM_WORKERS"
     --mode "$MODE" --epochs "$EPOCHS" --k "$K" --folds $FOLDS
     --info_split_csv "$INFO_SPLIT_CSV" --info_img_dir "$INFO_IMG_DIR")
if [ -n "$ONLY" ]; then CMD+=(--only "$ONLY"); fi
if [ -n "$PATIENCE" ]; then CMD+=(--patience "$PATIENCE"); fi
if [ "$NO_TRAIN" = "1" ]; then CMD+=(--no-train); fi
if [ "$AMP" = "1" ]; then CMD+=(--amp); fi

echo "Running: ${CMD[*]}"
"${CMD[@]}"
