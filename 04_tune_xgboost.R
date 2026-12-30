#===========================================================
# XGBOOST BASE MODEL TUNING (GRID SEARCH + SPATIAL FOLDS)
# Low-memory implementation (sparse matrix + C++ pointer cleanup)
#===========================================================

library(caret)
library(dplyr)
library(data.table)
library(xgboost) 
library(readr)
library(PRROC)
library(Matrix) # sparse matrices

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
# 3. ONE-HOT ENCODING AND CLASS WEIGHTS (SPARSE MATRIX)
#-----------------------------------------------------------
message(">>> 3. Building sparse matrix and class weights...")
dmy_final <- dummyVars(as.formula(paste("~", paste(vars_all, collapse = " + "))), 
                       data = dbTrain[1:10, vars_all], fullRank = FALSE)

# Sparse matrix (dgCMatrix)
train_mat <- predict(dmy_final, newdata = dbTrain)
train_mat <- as(train_mat, "dgCMatrix")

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
# The original tables are no longer needed once train_mat exists
rm(db_full, dbTrain)
gc()
# =========================================================

#-----------------------------------------------------------
# 4. GRID SEARCH (MANUAL SPATIAL CV)
#-----------------------------------------------------------
message(">>> 4. Grid search (Macro F1, AUC-PR and accuracy)...")

hp_grid <- expand.grid(
  max_depth = c(10, 12, 14),
  min_child_weight = c(6, 9)
)

results <- list()

for (i in 1:nrow(hp_grid)) {
  message(sprintf("\nHyperparameter set %d of %d | max_depth: %d, min_child: %d", 
                  i, nrow(hp_grid), hp_grid$max_depth[i], hp_grid$min_child_weight[i]))
  
  params <- list(
    objective = "multi:softprob",
    num_class = num_classes,
    eval_metric = "mlogloss", 
    eta = 0.01,
    max_depth = hp_grid$max_depth[i],
    min_child_weight = hp_grid$min_child_weight[i],
    subsample = 0.7,
    colsample_bytree = 0.7,
    gamma = 0,
    lambda = 1,
    alpha = 0,
    tree_method = "hist", 
    nthread = 12
  )
  
  oof_probs <- matrix(0, nrow = nrow(train_mat), ncol = num_classes)
  best_iters <- numeric(length(custom_folds))
  test_logloss_folds <- numeric(length(custom_folds))
  
  # MANUAL SPATIAL CROSS-VALIDATION
  for (f_idx in seq_along(custom_folds)) {
    val_idx <- custom_folds[[f_idx]]
    train_idx <- setdiff(1:nrow(train_mat), val_idx)
    
    # XGBoost uses the sparse matrix directly
    dtrain_fold <- xgb.DMatrix(data = train_mat[train_idx, ], label = y_train_num[train_idx], weight = train_weights[train_idx])
    dval_fold   <- xgb.DMatrix(data = train_mat[val_idx, ],   label = y_train_num[val_idx])
    
    set.seed(123)
    mod_fold <- xgb.train(
      params = params,
      data = dtrain_fold,
      nrounds = 15000,
      evals = list(test = dval_fold),
      early_stopping_rounds = 30,
      verbose = 1
    )
    
    best_iters[f_idx] <- as.numeric(xgb.attributes(mod_fold)$best_iteration)
    test_logloss_folds[f_idx] <- as.numeric(xgb.attributes(mod_fold)$best_score)
    
    pred_fold <- predict(mod_fold, dval_fold)
    if(!is.matrix(pred_fold)) {
      pred_fold <- matrix(pred_fold, ncol = num_classes, byrow = TRUE)
    }
    oof_probs[val_idx, ] <- pred_fold
    
    # =========================================================
    # >>> MEMORY CLEANUP (R AND C++) AFTER EACH FOLD <<<
    # =========================================================
    # 1. Set C++ pointers to NULL
    dtrain_fold <- NULL
    dval_fold <- NULL
    mod_fold <- NULL
    
    # 2. Remove the objects from the R environment
    rm(dtrain_fold, dval_fold, mod_fold, pred_fold, train_idx, val_idx)
    
    # 3. Run the garbage collector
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
    max_depth = hp_grid$max_depth[i],
    min_child_weight = hp_grid$min_child_weight[i],
    best_nrounds_eta_01 = round(avg_best_iter),
    Test_mlogloss = avg_test_logloss,
    Accuracy = acc,
    Macro_AUC_PR = macro_auc_pr,
    Macro_F1 = macro_f1
  )
  
  # =========================================================
  # INCREMENTAL SAVING AFTER EACH COMBINATION
  # =========================================================
  res_parcial <- bind_rows(results) %>% arrange(desc(Macro_F1))
  write_csv(res_parcial, "GridSearch_XGBoost.csv")
  message(sprintf("   [✓] Progress saved: %d/%d combinations in CSV.", i, nrow(hp_grid)))
}

#-----------------------------------------------------------
# 5. FINAL RESULT, SORTED BY MACRO F1
#-----------------------------------------------------------
res_df <- bind_rows(results) %>% arrange(desc(Macro_F1))

best_model <- res_df[1, ]

message("\n=======================================================")
message("   GRID SEARCH FINISHED. BEST MODEL:")
message("=======================================================")
print(best_model)

# Final refit uses 100% of the base set, whereas each CV model used 75% (3 of 4 folds)
nrounds_final <- round(best_model$best_nrounds_eta_01 * 1.33)

message("\n>>> PARAMETERS FOR THE FINAL MODEL:")
message(sprintf("- eta = 0.01"))
message(sprintf("- max_depth = %d", best_model$max_depth))
message(sprintf("- min_child_weight = %d", best_model$min_child_weight))
message(sprintf("- subsample = 0.7"))
message(sprintf("- colsample_bytree = 0.7"))
message(sprintf("- nrounds = %d (best CV iteration x 1.33)", nrounds_final))
message("=======================================================\n")