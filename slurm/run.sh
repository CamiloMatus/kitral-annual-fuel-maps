#!/bin/bash
# ==============================================================================
# run.sh - Slurm launcher for the R scripts (used at CSUC, Pirineus III)
#
#   - Inputs are read from KITRAL_BASE (data, models and earlier outputs)
#   - Computation and temporary files go to $SCRATCH
#   - At the end, the NEW outputs are copied back to KITRAL_BASE
#
# Usage (from the code folder):
#   sbatch [resource options] slurm/run.sh <script.R> [region]
# Example:
#   sbatch -p std -c 8 -t 24:00:00 -J cb_Maule slurm/run.sh 12_predict_catboost.R Maule
# Set KITRAL_BASE (project folder) and KITRAL_CONDA_ENV (conda environment) before sbatch.
# ==============================================================================
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

RES=${KITRAL_BASE:?Set KITRAL_BASE to the project folder}
export KITRAL_BASE=$RES
CODE=${SLURM_SUBMIT_DIR:-$(pwd)}
mkdir -p "$RES"

module load conda
eval "$(conda shell.bash hook)"
conda activate ${KITRAL_CONDA_ENV:-kitral}

# --- Working folder in scratch ----------------------------------------------------
SCR=${SCRATCH:-/tmp/$USER/$SLURM_JOB_ID}
WORK=$SCR/work
if mkdir -p "$WORK" 2>/dev/null; then
  echo ">>> Working in scratch: $WORK"
else
  echo ">>> [!] Cannot write to scratch ($SCR). Working directly in $RES"
  WORK=$RES
fi
export KITRAL_WORKDIR=$WORK

# --- Links to the outputs of earlier steps ------------------------------------------
if [ "$WORK" != "$RES" ]; then
  shopt -s nullglob
  for f in "$RES"/*; do ln -s "$f" "$WORK/"; done
  shopt -u nullglob
fi

# --- At the end (success or failure), copy the NEW files from scratch -----------------
copy_results() {
  if [ "$WORK" != "$RES" ]; then
    echo ">>> Copying new outputs to $RES ..."
    rsync -a --no-links \
      --exclude 'terra_temp*' --exclude 'temp_r_*' --exclude 'temp_H_*' \
      "$WORK"/ "$RES"/
    echo ">>> Copy finished."
  fi
}
trap copy_results EXIT

# --- Run ------------------------------------------------------------------------------
cd "$CODE"
echo ">>> Node: $(hostname) | Cores: ${SLURM_CPUS_PER_TASK:-?} | Start: $(date)"
echo ">>> Rscript $*"
Rscript "$@"
status=$?
echo ">>> R finished: $(date) | exit code: $status"
exit $status
