#!/bin/bash
#SBATCH --nodes=1
#SBATCH --partition=A40short
#SBATCH --time=01:00:00
#SBATCH --gpus=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8

# Normal vs largest-connected-component seg evaluation of a finished sweep:
# reads $SWEEP_CSV, evaluates every config's fold checkpoints twice (normal
# thr-0.5 vs largest-CC post-processing as in extraction) on the val folds,
# three ways (normal thr-0.5, largest CC as in extraction, ellipse fit on the
# largest CC via cv2.fitEllipse) and writes <sweep dir>/sweep_results_postproc.csv
# + overview_postproc.png (three overlaid bars per config).
#
# Usage: sbatch scripts/monai_eval_cc.sh
#        SWEEP_CSV=monai_preproc/results/monai_sweep/sweep_results.csv sbatch scripts/monai_eval_cc.sh

set -e
source ~/.bashrc
conda activate job_new
cd "${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"

SWEEP_CSV=${SWEEP_CSV:-monai_preproc/results/monai_sweep_full5/sweep_results.csv}

CMD=(python -u -m monai_preproc.eval_cc --sweep_csv "$SWEEP_CSV")
echo "Running: ${CMD[*]}"
"${CMD[@]}"
