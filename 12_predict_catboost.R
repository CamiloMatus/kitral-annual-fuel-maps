#===========================================================
# Annual KITRAL fuel mapping - Script 12
# Annual inference: CatBoost base model probabilities (CAT_)
#
# Input : Predictors_<Region>_<year>/ (script 11), Model_CatBoost/ (script 09)
# Output: Probs_CatBoost_<Region>_<year>/chunk_<i>_probs_cat.csv
# Usage : KITRAL_YEAR=2021 Rscript 12_predict_catboost.R Maule
#===========================================================
source("00_config.R")

library(data.table)
library(catboost)
library(caret)
library(dplyr)

region <- read_region()

# 1. General settings
set.seed(123)
options(expressions = 50000)

dir_csvs  <- paste0("Predictors_", region, "_", YEAR)
dir_model <- file.path(DIR_MODELS, "Model_CatBoost")
dir_out   <- paste0("Probs_CatBoost_", region, "_", YEAR)

if (!dir.exists(dir_out)) dir.create(dir_out, recursive = TRUE)

#-----------------------------------------------------------
# 2. PREDICTION CONFIGURATION
#-----------------------------------------------------------
message(">>> Loading CatBoost prediction configuration...")
config <- readRDS(file.path(dir_model, "Prediction_Config_CatBoost.rds"))
dmy_final            <- config$dmy_final
vars_all           <- config$vars_all
original_fuel_levels <- config$original_fuel_levels
num_classes          <- config$num_classes

levels_landform <- dmy_final$lvls$landform

#-----------------------------------------------------------
# 3. CATBOOST BASE MODEL
#-----------------------------------------------------------
message(">>> Loading CatBoost base model...")
model_path_cat <- file.path(dir_model, "Final_Model_CatBoost.cbm")
imported_model <- catboost.load_model(model_path_cat)

#-----------------------------------------------------------
# 4. PREDICTION LOOP (PROBABILITIES)
#-----------------------------------------------------------
files_csv <- list.files(dir_csvs, pattern = "^chunk_.*\\.csv$", full.names = TRUE)
files_csv <- select_part(files_csv)   # split between jobs (job array)

message(sprintf("\n>>> Predicting probabilities for %d blocks...", length(files_csv)))

for (i in seq_along(files_csv)) {
  file_path <- files_csv[i]
  file_name <- basename(file_path)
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
  m1 <- predict(dmy_final, newdata = df_predictors)
  df_cat <- as.data.frame(m1)

  # e. CatBoost pool
  pool_cat <- catboost.load_pool(data = df_cat)

  # f. Class probabilities
  prob_cat <- catboost.predict(imported_model, pool_cat, prediction_type = "Probability", thread_count = N_THREADS)

  # g. Matrix format
  if(!is.matrix(prob_cat)) {
    prob_cat <- matrix(prob_cat, ncol = num_classes, byrow = TRUE)
  }

  # h. Class names with prefix CAT_
  colnames(prob_cat) <- original_fuel_levels
  df_probs <- as.data.frame(prob_cat) %>% rename_with(~paste0("CAT_", .))

  # i. Add x, y coordinates
  df_out <- cbind(x = d.h$x, y = d.h$y, df_probs)

  # j. Write probabilities
  out_name <- gsub("\\.csv$", "_probs_cat.csv", file_name)
  fwrite(df_out, file.path(dir_out, out_name), row.names = FALSE)

  # Memory cleanup
  rm(d.h, df_predictors, m1, df_cat, pool_cat, prob_cat, df_probs, df_out)
  gc()
}

message("\n=======================================================")
message("       CATBOOST PROBABILITIES FINISHED       ")
message("=======================================================")
message(sprintf(" Output folder: '%s'", dir_out))
message("=======================================================\n")
