#!/bin/bash
# launch_temporal_rules.sh - Temporal rules (script 16): job array of chunks + mosaic
# (the mosaic starts when all chunks have finished).
# Usage (from the code folder): bash slurm/launch_temporal_rules.sh
#   Number of tasks: run first  KITRAL_MODE=check Rscript 16_apply_temporal_rules.R
COD=$(pwd)
mkdir -p logs
N_TASKS=${N_TASKS:-96}
ENV='module load conda; eval "$(conda shell.bash hook)"; conda activate '${KITRAL_CONDA_ENV:-kitral}';
export KITRAL_RESULTS='${KITRAL_BASE:?Set KITRAL_BASE}';
export KITRAL_CODE='$COD';'

J1=$(sbatch --parsable -J rules_chunk -p std -c 8 -t 06:00:00 --array=0-$((N_TASKS-1)) \
  -o logs/rules_chunk_%A_%a.out \
  --wrap "$ENV export KITRAL_MODE=chunk; Rscript $COD/16_apply_temporal_rules.R")
echo "Chunk array: $J1"

J2=$(sbatch --parsable -J rules_mosaic -p std -c 4 -t 04:00:00 \
  --dependency=afterok:$J1 --kill-on-invalid-dep=yes \
  -o logs/rules_mosaic_%j.out \
  --wrap "$ENV export KITRAL_MODE=mosaic; Rscript $COD/16_apply_temporal_rules.R")
echo "Mosaic: $J2 (waits for $J1)"
