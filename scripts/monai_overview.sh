#!/bin/bash
#SBATCH --nodes=1
#SBATCH --partition=A40short
#SBATCH --time=01:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8

# Overview plot for a finished sweep with post-processing cost included:
# reads $SWEEP_DIR/sweep_results.csv + sweep_results_postproc.csv, measures the
# CC+ellipse runtime per input size, and writes $SWEEP_DIR/overview_cc.{csv,png}
# (perf vs total runtime, Pareto front on the CC series).
#
# Usage: sbatch scripts/monai_overview.sh
#        SWEEP_DIR=monai_preproc/results/monai_sweep sbatch scripts/monai_overview.sh

set -e
source ~/.bashrc
conda activate job_new
cd "${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"

SWEEP_DIR=${SWEEP_DIR:-monai_preproc/results/monai_sweep_full5}

CMD=(python -u -m monai_preproc.overview --sweep_dir "$SWEEP_DIR")
echo "Running: ${CMD[*]}"
"${CMD[@]}"
