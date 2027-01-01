#!/bin/bash
#SBATCH --nodes=1
#SBATCH --partition=A40devel
#SBATCH --time=01:00:00
#SBATCH --gpus=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8

# One-fold real ellipse/classification benchmark on one A40.
# Training/model selection use the GPU; final evaluation and timing use CPU only.
# The supplied 01:00:00 limit may be too short for the full grid: reduce MODELS
# or the epoch variables, or increase #SBATCH --time before submitting.
#
# Usage from the repository root:
#   sbatch scripts/preproc_ellipse_real_a40.sh
#   MODELS="baseline,early_roi_b0_128,early_roi_b2_256" sbatch scripts/preproc_ellipse_real_a40.sh
#   SMOKE=1 sbatch scripts/preproc_ellipse_real_a40.sh
#   REUSE_EXISTING=1 sbatch scripts/preproc_ellipse_real_a40.sh
#   DRY_RUN=1 bash scripts/preproc_ellipse_real_a40.sh
#
# Optional environment overrides include OUT_DIR, FOLD, BATCH_SIZE, CPU_THREADS,
# NUM_WORKERS, EVAL_WORKERS, GEOMETRY_EPOCHS, CLASSIFIER_EPOCHS, SEG_EPOCHS,
# BASELINE_CLS_EPOCHS, PATIENCE, TIMING_ITERS, AMP, PRETRAINED, CLAHE, and EXTRA.

set -e
set -o pipefail

if [ -z "${REPO_ROOT:-}" ]; then
  REPO_ROOT=${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
fi
cd "$REPO_ROOT"
if [ ! -f preproc_experiments/ellipse_cls/run_real.py ] && \
   [ -f ../preproc_experiments/ellipse_cls/run_real.py ]; then
  cd ..
fi
if [ ! -f preproc_experiments/ellipse_cls/run_real.py ]; then
  echo "ERROR: cannot find preproc_experiments/ellipse_cls/run_real.py from $PWD" >&2
  echo "Submit from the repository root or set REPO_ROOT to the DR2026 checkout." >&2
  exit 1
fi
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
echo "Repository: $PWD"

OUT_DIR=${OUT_DIR:-preproc_experiments/results/ellipse_real}
FOLD=${FOLD:-0}
MODELS=${MODELS:-}
TRAIN_DEVICE=${TRAIN_DEVICE:-cuda}
CPU_THREADS=${CPU_THREADS:-8}
CV2_THREADS=${CV2_THREADS:-1}
NUM_WORKERS=${NUM_WORKERS:-8}
EVAL_WORKERS=${EVAL_WORKERS:-8}
BATCH_SIZE=${BATCH_SIZE:-32}
EVAL_BATCH_SIZE=${EVAL_BATCH_SIZE:-64}
GEOMETRY_EPOCHS=${GEOMETRY_EPOCHS:-40}
CLASSIFIER_EPOCHS=${CLASSIFIER_EPOCHS:-30}
SEG_EPOCHS=${SEG_EPOCHS:-50}
BASELINE_CLS_EPOCHS=${BASELINE_CLS_EPOCHS:-10}
PATIENCE=${PATIENCE:-8}
TIMING_FRAMES=${TIMING_FRAMES:-16}
TIMING_WARMUP=${TIMING_WARMUP:-3}
TIMING_ITERS=${TIMING_ITERS:-20}
AMP=${AMP:-1}
PRETRAINED=${PRETRAINED:-1}
CLAHE=${CLAHE:-1}
REUSE_EXISTING=${REUSE_EXISTING:-0}
SMOKE=${SMOKE:-0}
DRY_RUN=${DRY_RUN:-0}
EXTRA=${EXTRA:-}

ANN_CSV=${ANN_CSV:-cropping/annotations_cropping_2025.csv}
SEG_SPLITS_CSV=${SEG_SPLITS_CSV:-cropping/split_cropping_5fold_paxos2025_from_q5v3.csv}
SEG_IMG_DIR=${SEG_IMG_DIR:-cropping/frames_to_annotate_larger}
INFO_SPLIT_CSV=${INFO_SPLIT_CSV:-informative_frames/split_info_5fold_paxos2025_from_q5v3.csv}
INFO_IMG_DIR=${INFO_IMG_DIR:-data/informative_frames/frames_raw_extract}

MAX_TRAIN_ELLIPSE=${MAX_TRAIN_ELLIPSE:-0}
MAX_TRAIN_CLS=${MAX_TRAIN_CLS:-0}
MAX_VAL_ELLIPSE=${MAX_VAL_ELLIPSE:-0}
MAX_VAL_CLS=${MAX_VAL_CLS:-0}

if [ "$SMOKE" = "1" ]; then
  if [ "$OUT_DIR" = "preproc_experiments/results/ellipse_real" ]; then
    OUT_DIR=tmp/ellipse_real_smoke
  fi
  MODELS=${MODELS:-baseline,early_roi_b0_128}
  GEOMETRY_EPOCHS=1
  CLASSIFIER_EPOCHS=1
  SEG_EPOCHS=1
  BASELINE_CLS_EPOCHS=1
  PATIENCE=0
  if [ "$MAX_TRAIN_ELLIPSE" = "0" ]; then MAX_TRAIN_ELLIPSE=32; fi
  if [ "$MAX_TRAIN_CLS" = "0" ]; then MAX_TRAIN_CLS=128; fi
  if [ "$MAX_VAL_ELLIPSE" = "0" ]; then MAX_VAL_ELLIPSE=16; fi
  if [ "$MAX_VAL_CLS" = "0" ]; then MAX_VAL_CLS=128; fi
  TIMING_ITERS=2
  AMP=0
  PRETRAINED=0
fi

CMD=(python -u -m preproc_experiments.ellipse_cls.run_real
     --out-dir "$OUT_DIR" --fold "$FOLD" --train-device "$TRAIN_DEVICE"
     --cpu-threads "$CPU_THREADS" --cv2-threads "$CV2_THREADS"
     --num-workers "$NUM_WORKERS" --eval-workers "$EVAL_WORKERS"
     --batch-size "$BATCH_SIZE" --eval-batch-size "$EVAL_BATCH_SIZE"
     --geometry-epochs "$GEOMETRY_EPOCHS" --classifier-epochs "$CLASSIFIER_EPOCHS"
     --seg-epochs "$SEG_EPOCHS" --baseline-cls-epochs "$BASELINE_CLS_EPOCHS"
     --patience "$PATIENCE" --timing-frames "$TIMING_FRAMES"
     --timing-warmup "$TIMING_WARMUP" --timing-iters "$TIMING_ITERS"
     --ann-csv "$ANN_CSV" --seg-splits-csv "$SEG_SPLITS_CSV"
     --seg-img-dir "$SEG_IMG_DIR" --info-split-csv "$INFO_SPLIT_CSV"
     --info-img-dir "$INFO_IMG_DIR"
     --max-train-ellipse "$MAX_TRAIN_ELLIPSE" --max-train-cls "$MAX_TRAIN_CLS"
     --max-val-ellipse "$MAX_VAL_ELLIPSE" --max-val-cls "$MAX_VAL_CLS")

if [ -n "$MODELS" ]; then CMD+=(--models "$MODELS"); fi
if [ "$AMP" = "1" ]; then CMD+=(--amp); else CMD+=(--no-amp); fi
if [ "$PRETRAINED" = "1" ]; then CMD+=(--pretrained); else CMD+=(--no-pretrained); fi
if [ "$CLAHE" = "1" ]; then CMD+=(--clahe); else CMD+=(--no-clahe); fi
if [ "$REUSE_EXISTING" = "1" ]; then CMD+=(--reuse-existing); fi
if [ -n "$EXTRA" ]; then
  read -r -a EXTRA_ARGS <<< "$EXTRA"
  CMD+=("${EXTRA_ARGS[@]}")
fi

if [ "$DRY_RUN" = "1" ]; then
  echo "Running: ${CMD[*]}"
  exit 0
fi

source ~/.bashrc
conda activate job_new

echo "SLURM job ${SLURM_JOB_ID:-local}: ${CMD[*]}"
"${CMD[@]}"
