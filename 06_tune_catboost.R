#===========================================================
# CATBOOST BASE MODEL TUNING (GRID SEARCH + SPATIAL FOLDS)
# Incremental saving and aggressive memory cleanup
#===========================================================

cran_packages <- c("caret", "dplyr", "data.table", "readr", "parallel","devtools","PRROC")

for (pkg in cran_packages) {
  if (!require(pkg, character.only = TRUE)) {
    message(sprintf("Installing CRAN package '%s'...", pkg))
    install.packages(pkg, dependencies = TRUE)
    library(pkg, character.only = TRUE)
  }
}

# Install CatBoost from GitHub if needed
if (!require("catboost", character.only = TRUE)) {
  message(">>> CatBoost not found. Installing from GitHub...")
  devtools::install_github('catboost/catboost', subdir = 'catboost/R-package')
  require(catboost)
}


total_threads <- parallel::detectCores()
n_threads_cat <- max(1, floor(total_threads / 1.3)) # at least one thread

message("=========================================================")
message(sprintf("    [✓] Detected: %d logical cores", total_threads))
message(sprintf("    [✓] Threads assigned to CatBoost: %d", n_threads_cat))
message("=========================================================\n")

#-----------------------------------------------------------
# 1. DATA LOADING AND SPATIAL FOLDS
#-----------------------------------------------------------
message(">>> 1. Loading data and spatial folds...")

db_full <- fread("modeling_matrix.csv", header = TRUE)
db_full[, row_id := .I] 

idRowTrain <- fread("idRow_trainData.csv")

# Keep only the base training set and add the 'fold' column
dbTrain <- merge(db_full, idRowTrain, by.x = "row_id", by.y = "x")
setorder(dbTrain, row_id) 
dbTrain <- as.data.frame(dbTrain)

idf <- read.csv("id_fuel.csv")
original_fuel_levels <- idf$fuel
num_classes <- length(original_fuel_levels) 

dbTrain$fuel2 <- factor(dbTrain$fuel, levels = idf$id, labels = original_fuel_levels)
dbTrain$landform <- as.factor(dbTrain$landform)

vars_all <- unique(c("landform", "elevation", "aspect", "slope", 
                       "TPI", "roughness", "twi",
                       "NDVI_SD", "NDBI_SD", "NDWI_SD", "VV_SD", "VH_SD",
                       names(dbTrain)[grep("P1|P2|P3", names(dbTrain))]))

#-----------------------------------------------------------
# 2. SPATIAL FOLDS AS A LIST
#-----------------------------------------------------------
message(">>> 2. Preparing spatial folds...")

custom_folds <- list()
unique_folds <- unique(dbTrain$fold)

for(f in unique_folds) {
  custom_folds[[paste0("Fold_", f)]] <- which(dbTrain$fold == f)
}

#-----------------------------------------------------------
# 3. ONE-HOT ENCODING AND CLASS WEIGHTS
#-----------------------------------------------------------
message(">>> 3. Building predictor matrix and class weights...")
dmy_final <- dummyVars(as.formula(paste("~", paste(vars_all, collapse = " + "))), 
                       data = dbTrain[1:10, vars_all], fullRank = FALSE)

train_mat <- as.matrix(predict(dmy_final, newdata = dbTrain))
mode(train_mat) <- "numeric"
y_train_num <- as.numeric(dbTrain$fuel2) - 1

# Inverse class-frequency weights
class_table <- table(y_train_num)
total_samples <- length(y_train_num)
n_classes <- length(class_table)

class_weights <- total_samples / (n_classes * as.numeric(class_table))
names(class_weights) <- names(class_table)
train_weights <- class_weights[as.character(y_train_num)]

# =========================================================
# >>> MEMORY CLEANUP BEFORE THE LOOP <<<
# =========================================================
rm(db_full, dbTrain)
gc()
# =========================================================

#-----------------------------------------------------------
# 4. GRID SEARCH (6 COMBINATIONS)
#-----------------------------------------------------------
message(">>> 4. CatBoost grid search (Macro F1, AUC-PR and accuracy)...")

# 6 combinations of depth and regularization
hp_grid <- expand.grid(
  depth = c(8, 10, 6),
  l2_leaf_reg = c(3.0, 10.0)
)

results <- list()

for (i in 1:nrow(hp_grid)) {
  message(sprintf("\nHyperparameter set %d of %d | depth: %d, l2_leaf_reg: %.1f", 
                  i, nrow(hp_grid), hp_grid$depth[i], hp_grid$l2_leaf_reg[i]))
  
  base_params <- list(
    loss_function = 'MultiClass',
    iterations = 150000L,                 # maximum iterations (early stopping)
    grow_policy = 'SymmetricTree',
    learning_rate = 0.1,          # learning rate
    depth = hp_grid$depth[i],
    l2_leaf_reg = hp_grid$l2_leaf_reg[i],
    bootstrap_type = 'Bernoulli',
    subsample = 0.7,
    thread_count = 13,
    od_type = 'Iter',
    border_count = 128,
    od_wait = 50L,                # CatBoost early stopping
    use_best_model = TRUE
    #logging_level = 'Silent'      # silent output
  )
  
  oof_probs <- matrix(0, nrow = nrow(train_mat), ncol = num_classes)
  best_iters <- numeric(length(custom_folds))
  test_logloss_folds <- numeric(length(custom_folds))
  
  # MANUAL SPATIAL CROSS-VALIDATION
  for (f_idx in seq_along(custom_folds)) {
    val_idx <- custom_folds[[f_idx]]
    train_idx <- setdiff(1:nrow(train_mat), val_idx)
    
    # Pools for the current fold
    pool_train_fold <- catboost.load_pool(
      data = train_mat[train_idx, ], 
      label = y_train_num[train_idx], 
      weight = train_weights[train_idx]
    )
    
    pool_val_fold <- catboost.load_pool(
      data = train_mat[val_idx, ], 
      label = y_train_num[val_idx]
    )
    
    set.seed(123)
    mod_fold <- catboost.train(
      learn_pool = pool_train_fold,
      test_pool = pool_val_fold,
      params = base_params
    )
    
    # Best number of iterations
    best_iters[f_idx] <- mod_fold$tree_count

    # Best validation logloss during early stopping
    evals_result <- mod_fold$evals_result
    test_logloss_folds[f_idx] <- min(evals_result$test$MultiClass)
    
    # Class probabilities for the validation fold
    pred_fold <- catboost.predict(mod_fold, pool_val_fold, prediction_type = "Probability")
    oof_probs[val_idx, ] <- pred_fold
    
    # =========================================================
    # >>> MEMORY CLEANUP (R AND C++) AFTER EACH FOLD <<<
    # =========================================================
    pool_train_fold <- NULL
    pool_val_fold <- NULL
    mod_fold <- NULL
    
    rm(pool_train_fold, pool_val_fold, mod_fold, pred_fold, train_idx, val_idx)
    gc()
    gc()
    # =========================================================
  }
  
  avg_best_iter <- mean(best_iters)
  avg_test_logloss <- mean(test_logloss_folds)
  
  # --- HARD PREDICTIONS ---
  oof_preds <- max.col(oof_probs, ties.method = "random") - 1 
  
  # --- 1. OVERALL ACCURACY ---
  acc <- sum(oof_preds == y_train_num) / length(y_train_num)
  
  # --- 2. MACRO F1-SCORE AND 3. MACRO AUC-PR ---
  f1_classes <- numeric(num_classes)
  auc_pr_classes <- numeric(num_classes)
  
  for (c in 0:(num_classes - 1)) {
    tp <- sum(oof_preds == c & y_train_num == c)
    fp <- sum(oof_preds == c & y_train_num != c)
    fn <- sum(oof_preds != c & y_train_num == c)
    
    precision <- ifelse((tp + fp) == 0, 0, tp / (tp + fp))
    recall <- ifelse((tp + fn) == 0, 0, tp / (tp + fn))
    f1_classes[c+1] <- ifelse((precision + recall) == 0, 0, 2 * (precision * recall) / (precision + recall))
    
    probs_c <- oof_probs[, c + 1]
    labels_c <- ifelse(y_train_num == c, 1, 0)
    
    pr_eval <- pr.curve(scores.class0 = probs_c, weights.class0 = labels_c, curve = FALSE)
    auc_pr_classes[c+1] <- pr_eval$auc.integral
  }
  
  macro_f1 <- mean(f1_classes)
  macro_auc_pr <- mean(auc_pr_classes)
  
  results[[i]] <- data.frame(
    depth = hp_grid$depth[i],
    l2_leaf_reg = hp_grid$l2_leaf_reg[i],
    best_iterations = round(avg_best_iter),
    Test_mlogloss = avg_test_logloss,
    Accuracy = acc,
    Macro_AUC_PR = macro_auc_pr,
    Macro_F1 = macro_f1
  )
  
  # =========================================================
  # INCREMENTAL SAVING AFTER EACH COMBINATION
  # =========================================================
  res_parcial <- bind_rows(results) %>% arrange(desc(Macro_F1))
  write_csv(res_parcial, "GridSearch_CatBoost.csv")
  message(sprintf("   [✓] Progress saved: %d/%d combinations in CSV.", i, nrow(hp_grid)))
}

#-----------------------------------------------------------
# 5. FINAL RESULT, SORTED BY MACRO F1
#-----------------------------------------------------------
res_df <- bind_rows(results) %>% arrange(desc(Macro_F1))
best_model <- res_df[1, ]

message("\n=======================================================")
message("   GRID SEARCH FINISHED. BEST CATBOOST MODEL:")
message("=======================================================")
print(best_model)

message("\n>>> PARAMETERS FOR THE FINAL MODEL:")
message(sprintf("- learning_rate = 0.1"))
message(sprintf("- depth = %d", best_model$depth))
message(sprintf("- l2_leaf_reg = %.1f", best_model$l2_leaf_reg))
message(sprintf("- iterations = %d (best CV iteration x 1.33)", round(best_model$best_iterations * 1.33)))
message("=======================================================\n")