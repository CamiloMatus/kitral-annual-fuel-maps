# ==============================================================================
# STACKING: LEVEL-0 (BASE MODELS) vs LEVEL-1 (META-LEARNERS)
# Base-model probabilities on the meta sets, meta-learner training and
# evaluation on the independent spatial test set
# ==============================================================================
set.seed(123)
Sys.setenv(OMP_NUM_THREADS = "12")
Sys.setenv(OPENBLAS_NUM_THREADS = "12")
options(expressions = 50000)

library(Matrix)
library(caret)
library(dplyr)
library(data.table)
library(xgboost)
library(catboost)
library(lightgbm)
library(readr)
library(glmnet)
library(ranger)

# 1. OUTPUT DIRECTORY AND CLASS LEVELS
# ------------------------------------------------------------------------------
output_dir <- "Stacking"
if (!dir.exists(output_dir)) dir.create(output_dir, showWarnings = FALSE, recursive = TRUE)

cache_file <- file.path(output_dir, "Meta_Features_Cache.rds")

# Base model directories (as written by scripts 07-09)
dir_xgb <- "Model_XGBoost"
dir_cat <- "Model_CatBoost"
dir_lgb <- "Model_LightGBM"

# Class levels (same order as in the base models)
idf <- read.csv("id_fuel.csv")
original_fuel_levels <- idf$fuel
num_classes <- length(original_fuel_levels)

# ==============================================================================
# 2. BASE MODEL (LEVEL-0) PROBABILITIES: LOAD FROM CACHE OR PREDICT
# ==============================================================================
if (file.exists(cache_file)) {
  message("\n>>> Loading cached Level-0 probabilities...")
  cache_probs <- readRDS(cache_file)

  df_meta_train <- cache_probs$df_meta_train
  df_meta_test  <- cache_probs$df_meta_test

  # Cache consistency check
  if (!identical(levels(df_meta_train$Y), original_fuel_levels) ||
      length(grep("^XGB_", names(df_meta_train))) != num_classes) {
    stop("Cache does not match the current classes. Delete it and run again.")
  }

  message("    [✓] Cache loaded. Skipping base model inference.")

} else {
  message("\n>>> No cache found. Predicting with the base models (Level-0)...")

  # 2.1 Data
  db <- fread("modeling_matrix.csv", header = TRUE) %>% as.data.frame()

  db$fuel2 <- factor(db$fuel, levels = idf$id, labels = original_fuel_levels)
  db$landform <- as.factor(db$landform)

  # Meta-learners are trained on fold 5 and evaluated on fold 6
  idRow_MetaTrain <- read_csv("idRow_MetaTrain_Spatial.csv", show_col_types = FALSE)
  idRow_MetaTest  <- read_csv("idRow_MetaTest_Spatial.csv", show_col_types = FALSE)

  dbMetaTrain <- db[which(row.names(db) %in% as.character(idRow_MetaTrain$x)), ]
  dbMetaTest  <- db[which(row.names(db) %in% as.character(idRow_MetaTest$x)), ]
  rm(db); gc()

  message(sprintf("    Meta-train: %d rows | Meta-test: %d rows | Classes: %d",
                  nrow(dbMetaTrain), nrow(dbMetaTest), num_classes))

  y_train_num <- as.numeric(dbMetaTrain$fuel2) - 1
  y_test_num  <- as.numeric(dbMetaTest$fuel2) - 1

  # 2.2 Prediction configurations
  config_xgb <- readRDS(file.path(dir_xgb, "Prediction_Config_XGB.rds"))
  config_cat <- readRDS(file.path(dir_cat, "Prediction_Config_CatBoost.rds"))
  config_lgb <- readRDS(file.path(dir_lgb, "Prediction_Config_LGBM.rds"))

  # Check: classes stored with the base models must match the classes here
  for (cfg in list(config_xgb, config_cat, config_lgb)) {
    if (!identical(cfg$original_fuel_levels, original_fuel_levels) || cfg$num_classes != num_classes) {
      stop("Classes in a Prediction_Config_*.rds file do not match the classes in this script.")
    }
  }

  # --- A. XGBoost input ---
  mat_train_xgb_raw <- as.matrix(predict(config_xgb$dmy_final, newdata = dbMetaTrain))
  mode(mat_train_xgb_raw) <- "numeric"
  dtrain_xgb <- xgb.DMatrix(data = as(mat_train_xgb_raw, "dgCMatrix"), label = y_train_num)

  mat_test_xgb_raw <- as.matrix(predict(config_xgb$dmy_final, newdata = dbMetaTest))
  mode(mat_test_xgb_raw) <- "numeric"
  dtest_xgb <- xgb.DMatrix(data = as(mat_test_xgb_raw, "dgCMatrix"), label = y_test_num)
  rm(mat_train_xgb_raw, mat_test_xgb_raw); gc()

  # --- B. CatBoost input (one-hot matrix) ---
  df_train_cat <- as.data.frame(as.matrix(predict(config_cat$dmy_final, newdata = dbMetaTrain)))
  pool_train_cat <- catboost.load_pool(data = df_train_cat, label = y_train_num)

  df_test_cat <- as.data.frame(as.matrix(predict(config_cat$dmy_final, newdata = dbMetaTest)))
  pool_test_cat <- catboost.load_pool(data = df_test_cat, label = y_test_num)
  rm(df_train_cat, df_test_cat); gc()

  # --- C. LightGBM input ---
  mat_train_lgb <- as(predict(config_lgb$dmy_final, newdata = dbMetaTrain), "dgCMatrix")
  mat_test_lgb  <- as(predict(config_lgb$dmy_final, newdata = dbMetaTest), "dgCMatrix")

  # 2.3 Base models
  load_xgb_safe <- function(model_path) {
    con <- file(model_path, "rb")
    block_1 <- readBin(con, what = "raw", n = 2000000000)
    block_2 <- readBin(con, what = "raw", n = 2000000000)
    close(con); mod_raw <- c(block_1, block_2)
    mod <- xgb.load(mod_raw); rm(mod_raw, block_1, block_2); gc()
    return(mod)
  }

  mod_base_xgb <- load_xgb_safe(file.path(dir_xgb, "Final_Model_XGB.xgb"))
  mod_base_cat <- catboost.load_model(file.path(dir_cat, "Final_Model_CatBoost.cbm"))
  mod_base_lgb <- lgb.load(file.path(dir_lgb, "Final_Model_LGBM.txt"))

  # 2.4 Level-0 probabilities
  message("\n>>> Predicting base model probabilities...")

  prob_train_xgb <- predict(mod_base_xgb, dtrain_xgb)
  if(!is.matrix(prob_train_xgb)) prob_train_xgb <- matrix(prob_train_xgb, ncol = num_classes, byrow = TRUE)
  prob_train_cat <- catboost.predict(mod_base_cat, pool_train_cat, prediction_type = "Probability")
  prob_train_lgb <- matrix(predict(mod_base_lgb, mat_train_lgb), ncol = num_classes, byrow = FALSE)

  prob_test_xgb <- predict(mod_base_xgb, dtest_xgb)
  if(!is.matrix(prob_test_xgb)) prob_test_xgb <- matrix(prob_test_xgb, ncol = num_classes, byrow = TRUE)
  prob_test_cat <- catboost.predict(mod_base_cat, pool_test_cat, prediction_type = "Probability")
  prob_test_lgb <- matrix(predict(mod_base_lgb, mat_test_lgb), ncol = num_classes, byrow = FALSE)

  # Dimension check (num_classes columns per model)
  stopifnot(ncol(prob_train_xgb) == num_classes, ncol(prob_train_cat) == num_classes,
            ncol(prob_train_lgb) == num_classes, ncol(prob_test_xgb)  == num_classes,
            ncol(prob_test_cat)  == num_classes, ncol(prob_test_lgb)  == num_classes)

  # 2.5 Meta-feature tables
  df_meta_train <- cbind(Y = dbMetaTrain$fuel2,
                         as.data.frame(prob_train_xgb) %>% rename_with(~paste0("XGB_", .)),
                         as.data.frame(prob_train_cat) %>% rename_with(~paste0("CAT_", .)),
                         as.data.frame(prob_train_lgb) %>% rename_with(~paste0("LGB_", .)))

  df_meta_test <- cbind(Y = dbMetaTest$fuel2,
                        as.data.frame(prob_test_xgb) %>% rename_with(~paste0("XGB_", .)),
                        as.data.frame(prob_test_cat) %>% rename_with(~paste0("CAT_", .)),
                        as.data.frame(prob_test_lgb) %>% rename_with(~paste0("LGB_", .)))

  # 2.6 Save cache
  cache_probs <- list(df_meta_train = df_meta_train, df_meta_test = df_meta_test)
  saveRDS(cache_probs, file = cache_file)
  message("    [✓] Inference finished. Meta-feature tables cached.")

  rm(mod_base_xgb, mod_base_cat, mod_base_lgb, dtrain_xgb, pool_train_cat, dtest_xgb, pool_test_cat, mat_train_lgb, mat_test_lgb); gc()
}

# ==============================================================================
# 3. META-LEARNERS (LEVEL-1)
# ==============================================================================
message("\n>>> Preparing meta-learning (Level-1)...")

y_test_factor <- factor(df_meta_test$Y, levels = original_fuel_levels)

# Test-set probability matrices of the base models
prob_test_xgb <- as.matrix(df_meta_test[, grep("^XGB_", names(df_meta_test))])
prob_test_cat <- as.matrix(df_meta_test[, grep("^CAT_", names(df_meta_test))])
prob_test_lgb <- as.matrix(df_meta_test[, grep("^LGB_", names(df_meta_test))])

colnames(prob_test_xgb) <- original_fuel_levels
colnames(prob_test_cat) <- original_fuel_levels
colnames(prob_test_lgb) <- original_fuel_levels

# Meta-learner inputs
x_meta_train <- as.matrix(df_meta_train[, -1])
x_meta_test  <- as.matrix(df_meta_test[, -1])
y_train_num <- as.numeric(df_meta_train$Y) - 1
y_test_num  <- as.numeric(df_meta_test$Y) - 1

message(">>> Training meta-learners...")

# -- A) Multinomial ridge
set.seed(123)
mod_ridge <- glmnet(x = x_meta_train, y = df_meta_train$Y, family = "multinomial", alpha = 0, maxit = 1000000)
preds_ridge <- predict(mod_ridge, newx = x_meta_test, s = 1/3, type = "response")
prob_test_ridge <- as.data.frame(preds_ridge[, , 1])[, original_fuel_levels]

# -- B) ExtraTrees
set.seed(123)
mod_xt <- ranger(Y ~ ., data = df_meta_train, num.trees = 500, probability = TRUE, splitrule = "extratrees", mtry = 2, min.node.size = 10, num.threads = 12, sample.fraction = 0.7)
prob_test_xt <- as.data.frame(predict(mod_xt, data = df_meta_test)$predictions)[, original_fuel_levels]

# -- C) XGBoost meta-learner
set.seed(123)
dtrain_meta <- xgb.DMatrix(data = x_meta_train, label = y_train_num)
dtest_meta  <- xgb.DMatrix(data = x_meta_test, label = y_test_num)
mod_xgb_meta <- xgb.train(
  params = list(objective = "multi:softprob", num_class = num_classes, max_depth = 3, eta = 0.05, lambda = 1, nthread = 15),
  data = dtrain_meta, nrounds = 100, verbose = 0
)
prob_test_xgb_M <- predict(mod_xgb_meta, dtest_meta)
if(!is.matrix(prob_test_xgb_M)) prob_test_xgb_M <- matrix(prob_test_xgb_M, ncol = num_classes, byrow = TRUE)
colnames(prob_test_xgb_M) <- original_fuel_levels
prob_test_xgb_M <- as.data.frame(prob_test_xgb_M)

# ==============================================================================
# 4. EVALUATION FUNCTION (MACRO METRICS WITH SD)
# ==============================================================================
evaluate_model <- function(prob_mat, true_labels, classes, model_name) {

  # 1. Order columns by class and fix label levels
  #    (fixed levels instead of droplevels: a class absent from the test set
  #     gets NA recall/F1, which is set to 0)
  prob_mat <- as.matrix(prob_mat[, classes])
  true_labels <- factor(as.character(true_labels), levels = classes)

  # 2. Predicted class (highest probability)
  idx_pred <- max.col(prob_mat, ties.method = "random")
  pred_labels <- factor(classes[idx_pred], levels = classes)

  # 3. Confusion matrix
  cm <- confusionMatrix(pred_labels, true_labels)

  # 4. Per-class metrics (NA set to 0)
  class_metrics <- as.data.frame(cm$byClass)

  class_metrics$Sensitivity[is.na(class_metrics$Sensitivity)] <- 0
  class_metrics$`Pos Pred Value`[is.na(class_metrics$`Pos Pred Value`)] <- 0
  class_metrics$F1[is.na(class_metrics$F1)] <- 0
  if("Balanced Accuracy" %in% colnames(class_metrics)) {
      class_metrics$`Balanced Accuracy`[is.na(class_metrics$`Balanced Accuracy`)] <- 0
  }

  # Save per-class metrics
  df_classes <- class_metrics %>%
    mutate(Model = model_name, Class = gsub("Class: ", "", rownames(class_metrics))) %>%
    select(Model, Class, Sensitivity, `Pos Pred Value`, F1) %>%
    rename(`Recall` = Sensitivity, `Precision` = `Pos Pred Value`) %>%
    mutate(across(where(is.numeric), ~round(., 4)))

  write.csv(df_classes, file.path(output_dir, paste0("Class_Metrics_", gsub(" ", "_", model_name), ".csv")), row.names = FALSE)

  # 5. Raw confusion matrix
  cm_raw <- as.data.frame.matrix(table(Actual = true_labels, Predicted = pred_labels))
  write.csv(cm_raw, file.path(output_dir, paste0("CM_", gsub(" ", "_", model_name), ".csv")))

  # 6. Macro metrics and standard deviations across classes
  macro_P  <- mean(class_metrics$`Pos Pred Value`)
  sd_P     <- sd(class_metrics$`Pos Pred Value`)

  macro_R  <- mean(class_metrics$Sensitivity)
  sd_R     <- sd(class_metrics$Sensitivity)

  macro_F1 <- mean(class_metrics$F1)
  sd_F1    <- sd(class_metrics$F1)

  overall_acc <- cm$overall["Accuracy"]

  return(data.frame(
    Model = model_name,
    `Overall Accuracy` = sprintf("%.4f", overall_acc),
    `Macro Precision`  = sprintf("%.4f", macro_P),
    `SD Precision`     = sprintf("%.4f", sd_P),
    `Macro Recall`     = sprintf("%.4f", macro_R),
    `SD Recall`        = sprintf("%.4f", sd_R),
    `Macro F1-Score`   = sprintf("%.4f", macro_F1),
    `SD F1-Score`      = sprintf("%.4f", sd_F1),
    check.names = FALSE
  ))
}

# ==============================================================================
# 5. EVALUATION AND SUMMARY
# ==============================================================================
message("\n>>> Computing final metrics...")

global_results <- list()

# -- Level 0: base models
global_results[[1]] <- evaluate_model(prob_test_xgb, y_test_factor, original_fuel_levels, "L0 XGBoost")
global_results[[2]] <- evaluate_model(prob_test_cat, y_test_factor, original_fuel_levels, "L0 CatBoost")
global_results[[3]] <- evaluate_model(prob_test_lgb, y_test_factor, original_fuel_levels, "L0 LightGBM")

# -- Level 1: meta-learners
global_results[[4]] <- evaluate_model(prob_test_ridge, y_test_factor, original_fuel_levels, "L1 Meta-Ridge (GLM)")
global_results[[5]] <- evaluate_model(prob_test_xgb_M, y_test_factor, original_fuel_levels, "L1 Meta-XGBoost")
global_results[[6]] <- evaluate_model(prob_test_xt, y_test_factor, original_fuel_levels, "L1 Meta-ExtraTrees")

final_table <- bind_rows(global_results) %>% arrange(desc(`Macro F1-Score`))

message("\n=======================================================")
message("   FINAL RESULTS: BASE MODELS vs META-LEARNERS          ")
message("=======================================================")
print(final_table)

write_csv(final_table, file.path(output_dir, "Global_Metrics_Stacking.csv"))
message("\n>>> Done. CSV files saved in: ", output_dir)
