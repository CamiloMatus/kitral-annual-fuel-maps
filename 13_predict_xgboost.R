#===========================================================
# Annual KITRAL fuel mapping - Script 13
# Annual inference: XGBoost base model probabilities (XGB_)
#
# Input : Predictors_<Region>_<year>/ (script 11), Model_XGBoost/ (script 07)
# Output: Probs_XGBoost_<Region>_<year>/chunk_<i>_probs_xgb.csv
# Usage : KITRAL_YEAR=2021 Rscript 13_predict_xgboost.R Maule
#===========================================================
source("00_config.R")

library(data.table)
library(xgboost)
library(caret)
library(dplyr)

region <- read_region()

# 1. General settings
set.seed(123)

dir_csvs  <- paste0("Predictors_", region, "_", YEAR)
dir_model <- file.path(DIR_MODELS, "Model_XGBoost")
dir_out   <- paste0("Probs_XGBoost_", region, "_", YEAR)

if (!dir.exists(dir_out)) dir.create(dir_out, recursive = TRUE)

#-----------------------------------------------------------
# 2. PREDICTION CONFIGURATION
#-----------------------------------------------------------
message(">>> Loading XGBoost prediction configuration...")
config <- readRDS(file.path(dir_model, "Prediction_Config_XGB.rds"))
dmy_final            <- config$dmy_final
vars_all           <- config$vars_all
original_fuel_levels <- config$original_fuel_levels
num_classes          <- config$num_classes

levels_landform <- dmy_final$lvls$landform

#-----------------------------------------------------------
# 3. XGBOOST BASE MODEL (>2 GB, read in two blocks)
#-----------------------------------------------------------
message(">>> Loading XGBoost base model...")
message("    xgboost version: ", as.character(packageVersion("xgboost")))
load_xgb_safe <- function(model_path) {
  con <- file(model_path, "rb")
  block_1 <- readBin(con, what = "raw", n = 2000000000)
  block_2 <- readBin(con, what = "raw", n = 2000000000)
  close(con)

  mod_raw <- c(block_1, block_2)
  mod <- xgb.load(mod_raw)

  rm(mod_raw, block_1, block_2)
  gc()
  return(mod)
}

imported_model <- load_xgb_safe(file.path(dir_model, "Final_Model_XGB.xgb"))

# --- Threads for prediction ---
if (packageVersion("xgboost") >= "2.0.0") {
  xgb.model.parameters(imported_model) <- list(nthread = N_THREADS)   # xgboost 2.x / 3.x
} else {
  xgb.parameters(imported_model) <- list(nthread = N_THREADS)         # xgboost 1.x
}

#-----------------------------------------------------------
# 4. PREDICTION LOOP (PROBABILITIES)
#-----------------------------------------------------------
files_csv <- list.files(dir_csvs, pattern = "^chunk_.*\\.csv$", full.names = TRUE)
files_csv <- select_part(files_csv)   # split between jobs (job array)

message(sprintf("\n>>> Predicting probabilities for %d blocks...", length(files_csv)))

for (i in seq_along(files_csv)) {
  file_path <- files_csv[i]
  file_name <- basename(file_path)

  out_name <- gsub("\\.csv$", "_probs_xgb.csv", file_name)
  out_path <- file.path(dir_out, out_name)

  # Skip blocks already processed
  if (file.exists(out_path)) {
    message(sprintf("   Skipping %s (%d of %d) - already processed", file_name, i, length(files_csv)))
    next
  }

  message(sprintf("   %s (%d of %d)...", file_name, i, length(files_csv)))

  # a. Predictor CSV
  d.h <- fread(file_path) %>% as.data.frame()

  # b. Factor levels from training
  d.h$landform    <- factor(d.h$landform, levels = levels_landform)

  df_predictors <- d.h[, vars_all, drop = FALSE]

  # c. One-hot encoding
  m1 <- as.matrix(predict(dmy_final, newdata = df_predictors))
  mode(m1) <- "numeric"

  # d. Class probabilities
  prob_xgb <- predict(imported_model, xgb.DMatrix(data = m1))

  # e. Matrix format
  if(!is.matrix(prob_xgb)) {
    prob_xgb <- matrix(prob_xgb, ncol = num_classes, byrow = TRUE)
  }

  # f. Class names with prefix XGB_
  colnames(prob_xgb) <- original_fuel_levels
  df_probs <- as.data.frame(prob_xgb) %>% rename_with(~paste0("XGB_", .))

  # g. Add x, y coordinates
  df_out <- cbind(x = d.h$x, y = d.h$y, df_probs)

  # h. Write probabilities
  fwrite(df_out, out_path, row.names = FALSE)

  # Memory cleanup
  rm(d.h, df_predictors, m1, prob_xgb, df_probs, df_out)
  gc()
}

message("\n=======================================================")
message("       XGBOOST PROBABILITIES FINISHED       ")
message("=======================================================")
message(sprintf(" Output folder: '%s'", dir_out))
message("=======================================================\n")
