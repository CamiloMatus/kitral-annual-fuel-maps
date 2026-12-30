#===========================================================
# Annual KITRAL fuel mapping - Script 14
# Annual inference: LightGBM base model probabilities (LGB_)
#
# Input : Predictors_<Region>_<year>/ (script 11), Model_LightGBM/ (script 08)
# Output: Probs_LightGBM_<Region>_<year>/chunk_<i>_probs_lgb.csv
# Usage : KITRAL_YEAR=2021 Rscript 14_predict_lightgbm.R Maule
#===========================================================
source("00_config.R")

library(data.table)
library(lightgbm)
library(caret)
library(dplyr)
library(Matrix)

region <- read_region()

# 1. General settings
set.seed(123)
Sys.setenv(OMP_NUM_THREADS = as.character(N_THREADS))
Sys.setenv(OPENBLAS_NUM_THREADS = as.character(N_THREADS))
options(expressions = 50000)

dir_csvs  <- paste0("Predictors_", region, "_", YEAR)
dir_model <- file.path(DIR_MODELS, "Model_LightGBM")
dir_out   <- paste0("Probs_LightGBM_", region, "_", YEAR)

if (!dir.exists(dir_out)) dir.create(dir_out, recursive = TRUE)

#-----------------------------------------------------------
# 2. PREDICTION CONFIGURATION
#-----------------------------------------------------------
message(">>> Loading LightGBM prediction configuration...")
config <- readRDS(file.path(dir_model, "Prediction_Config_LGBM.rds"))
dmy_final            <- config$dmy_final
vars_all           <- config$vars_all
original_fuel_levels <- config$original_fuel_levels
num_classes          <- config$num_classes

levels_landform <- dmy_final$lvls$landform

#-----------------------------------------------------------
# 3. LIGHTGBM BASE MODEL
#-----------------------------------------------------------
message(">>> Loading LightGBM base model...")
model_path_lgb <- file.path(dir_model, "Final_Model_LGBM.txt")
imported_model <- lgb.load(model_path_lgb)

#-----------------------------------------------------------
# 4. PREDICTION LOOP (PROBABILITIES)
#-----------------------------------------------------------
files_csv <- list.files(dir_csvs, pattern = "^chunk_.*\\.csv$", full.names = TRUE)
files_csv <- select_part(files_csv)   # split between jobs (job array)

message(sprintf("\n>>> Predicting probabilities for %d blocks...", length(files_csv)))

for (i in seq_along(files_csv)) {
  file_path <- files_csv[i]
  file_name <- basename(file_path)

  out_name <- gsub("\\.csv$", "_probs_lgb.csv", file_name)
  out_path <- file.path(dir_out, out_name)

  # Skip blocks already processed
  if (file.exists(out_path)) {
    message(sprintf("   Skipping %s (%d of %d) - already processed", file_name, i, length(files_csv)))
    next
  }

  message(sprintf("   %s (%d of %d)...", file_name, i, length(files_csv)))

  # a. Predictor CSV
  d.h <- fread(file_path) %>% as.data.frame()

  # b. Check that all predictors are present
  missing_cols <- setdiff(vars_all, colnames(d.h))
  if (length(missing_cols) > 0) {
    stop(sprintf(
      "ERROR: file '%s' does not contain all predictors.\n%d missing. Examples: %s",
      file_name, length(missing_cols), paste(head(missing_cols, 5), collapse = ", ")
    ))
  }

  # c. Factor levels from training
  d.h$landform    <- factor(d.h$landform, levels = levels_landform)

  df_predictors <- d.h[, vars_all, drop = FALSE]

  # d. One-hot encoding
  m1 <- as.matrix(predict(dmy_final, newdata = df_predictors))
  mode(m1) <- "numeric"

  # e. Sparse matrix (dgCMatrix)
  m1_sparse <- as(m1, "dgCMatrix")

  # f. Class probabilities
  prob_lgb <- predict(imported_model, m1_sparse, params = list(num_threads = N_THREADS))

  # g. Matrix format (byrow = FALSE for LightGBM)
  if(!is.matrix(prob_lgb)) {
    prob_lgb <- matrix(prob_lgb, ncol = num_classes, byrow = FALSE)
  }

  # h. Class names with prefix LGB_
  colnames(prob_lgb) <- original_fuel_levels
  df_probs <- as.data.frame(prob_lgb) %>% rename_with(~paste0("LGB_", .))

  # i. Add x, y coordinates
  df_out <- cbind(x = d.h$x, y = d.h$y, df_probs)

  # j. Write probabilities
  fwrite(df_out, out_path, row.names = FALSE)

  # Memory cleanup
  rm(d.h, df_predictors, m1, m1_sparse, prob_lgb, df_probs, df_out)
  gc()
}

message("\n=======================================================")
message("       LIGHTGBM PROBABILITIES FINISHED       ")
message("=======================================================")
message(sprintf(" Output folder: '%s'", dir_out))
message("=======================================================\n")
