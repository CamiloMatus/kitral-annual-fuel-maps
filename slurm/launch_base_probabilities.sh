#!/bin/bash
# launch_base_probabilities.sh - Predictors + probabilities of the 3 base models (scripts 11-14)
# Usage (from the code folder): bash slurm/launch_base_probabilities.sh 2023   (or: ... 2023 Maule)
YEAR=${1:?Give the year, e.g.: bash slurm/launch_base_probabilities.sh 2023}
shift
REGIONS=${@:-"Nuble Maule Biobio"}
N_PARTS=8                                                  # CatBoost and XGBoost: 8 jobs per region
declare -A N_CHUNKS=([Nuble]=23 [Maule]=35 [Biobio]=38)     # LightGBM: one job per chunk

DATA_DIR=${KITRAL_DATA:-${KITRAL_BASE:?Set KITRAL_BASE}}
export KITRAL_YEAR=$YEAR
mkdir -p logs

for R in $REGIONS; do
  if [ ! -d "$DATA_DIR/DataCube_${R}_${YEAR}" ]; then
    echo "[!] $DATA_DIR/DataCube_${R}_${YEAR} not found. Skipping $R."; continue
  fi
  j1=$(sbatch --parsable -p fat -c 3 -t 12:00:00 -J d11_${R}_${YEAR} slurm/run.sh 11_make_prediction_data.R $R)
  dep="--dependency=afterok:$j1 --kill-on-invalid-dep=yes"
  jc=$(sbatch --parsable $dep --array=0-$((N_PARTS-1)) -p std -c 8 -t 12:00:00 -J cb_${R}_${YEAR}  slurm/run.sh 12_predict_catboost.R $R)
  jx=$(sbatch --parsable $dep --array=0-$((N_PARTS-1)) -p fat -c 4 -t 12:00:00 -J xgb_${R}_${YEAR} slurm/run.sh 13_predict_xgboost.R $R)
  jl=$(sbatch --parsable $dep --array=0-$((N_CHUNKS[$R]-1)) -p std -c 16 -t 24:00:00 -J lgb_${R}_${YEAR} slurm/run.sh 14_predict_lightgbm.R $R)
  echo ">>> $R $YEAR | predictors: $j1 | CatBoost: $jc | XGBoost: $jx | LightGBM: $jl"
done
echo ">>> Job status: squeue --me"
