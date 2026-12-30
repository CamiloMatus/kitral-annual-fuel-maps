#===========================================================
# LIGHTGBM BASE MODEL TUNING (LEARNING RATE 0.01)
# 6 combinations + incremental saving
#===========================================================

library(caret)
library(dplyr)
library(data.table)
library(lightgbm) 
library(readr)
library(PRROC)

#-----------------------------------------------------------
# 1. DATA LOADING AND SPATIAL FOLDS
#-----------------------------------------------------------
message(">>> 1. Loading data and spatial folds...")

db_full <- fread("modeling_matrix.csv", header = TRUE)
db_full[, row_id := .I] 

idRowTrain <- fread("idRow_trainData.csv")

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
# 2. FOLDS AND ONE-HOT ENCODING
#-----------------------------------------------------------
message(">>> 2. Preparing folds and predictor matrix...")

custom_folds <- list()
unique_folds <- unique(dbTrain$fold)
for(f in unique_folds) {
  custom_folds[[paste0("Fold_", f)]] <- which(dbTrain$fold == f)
}

dmy_final <- dummyVars(as.formula(paste("~", paste(vars_all, collapse = " + "))), 
                       data = dbTrain[1:10, vars_all], fullRank = FALSE)

train_mat <- as.matrix(predict(dmy_final, newdata = dbTrain))
mode(train_mat) <- "numeric"
y_train_num <- as.numeric(dbTrain$fuel2) - 1

#-----------------------------------------------------------
# 3. CLASS WEIGHTS
#-----------------------------------------------------------
message(">>> 3. Computing class weights...")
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

#-----------------------------------------------------------
# 4. GRID SEARCH (MANUAL SPATIAL CV, LEARNING RATE 0.01)
#-----------------------------------------------------------
message(">>> 4. LightGBM grid search (learning rate 0.01)...")

# 6 combinations
hp_grid <- expand.grid(
  num_leaves = c(512, 1024, 256),          
  min_sum_hessian_in_leaf = c(6, 9)  
)

results <- list()

for (i in 1:nrow(hp_grid)) {
  message(sprintf("\nHyperparameter set %d of %d | num_leaves: %d, min_hessian: %d", 
                  i, nrow(hp_grid), hp_grid$num_leaves[i], hp_grid$min_sum_hessian_in_leaf[i]))
  
  lgb_params <- list(
    objective = "multiclass",
    num_class = num_classes,
    metric = "multi_logloss",
    learning_rate = 0.01,              # fixed learning rate
    max_depth = 12L,                   # maximum depth
    num_leaves = hp_grid$num_leaves[i],
    min_sum_hessian_in_leaf = hp_grid$min_sum_hessian_in_leaf[i],
    bagging_fraction = 0.7,
    bagging_freq = 1L,
    feature_fraction = 0.7,
    lambda_l2 = 1L,
    lambda_l1 = 0,             
    num_threads = 12L,
    seed = 123L,               
    force_col_wise = TRUE,
    histogram_pool_size = 2048L,
    verbose = 1
  )
  
  oof_probs <- matrix(0, nrow = nrow(train_mat), ncol = num_classes)
  best_iters <- numeric(length(custom_folds))
  test_logloss_folds <- numeric(length(custom_folds))
  
  for (f_idx in seq_along(custom_folds)) {
    val_idx <- custom_folds[[f_idx]]
    train_idx <- setdiff(1:nrow(train_mat), val_idx)
    
    # =========================================================
    # 1. TRAINING DATASET
    # =========================================================
    x_train_tmp <- train_mat[train_idx, ]
    y_train_tmp <- y_train_num[train_idx]
    w_train_tmp <- as.numeric(train_weights[train_idx])
    
    dtrain_fold <- lgb.Dataset(data = x_train_tmp, 
                               label = y_train_tmp, 
                               weight = w_train_tmp,
                               free_raw_data = TRUE)
    
    # Remove temporary objects
    rm(x_train_tmp, y_train_tmp, w_train_tmp)
    gc()
    
    # =========================================================
    # 2. VALIDATION DATASET
    # =========================================================
    x_val_tmp <- train_mat[val_idx, ]
    y_val_tmp <- y_train_num[val_idx]
    
    dval_fold <- lgb.Dataset(data = x_val_tmp, 
                             label = y_val_tmp, 
                             reference = dtrain_fold,
                             free_raw_data = TRUE)
    
    rm(x_val_tmp, y_val_tmp)
    gc()
    
    # =========================================================
    # 3. TRAINING
    # =========================================================
    set.seed(123)
    mod_fold <- lgb.train(
      params = lgb_params,
      data = dtrain_fold,
      nrounds = 15000,                  
      valids = list(test = dval_fold),
      early_stopping_rounds = 50,
      verbose = 1
    )
    
    best_iters[f_idx] <- mod_fold$best_iter
    test_logloss_folds[f_idx] <- mod_fold$best_score
    
    # =========================================================
    # 4. PREDICTION
    # =========================================================
    x_pred_tmp <- train_mat[val_idx, ]
    pred_vec <- predict(mod_fold, x_pred_tmp)
    rm(x_pred_tmp)
    
    oof_probs[val_idx, ] <- matrix(pred_vec, ncol = num_classes, byrow = FALSE)
    
    # =========================================================
    # 5. MEMORY CLEANUP (C++ / R6)
    # =========================================================
    # Remove the R6 model object
    if(exists("mod_fold")) {
      
      rm(mod_fold)
    }
    
    dtrain_fold <- NULL
    dval_fold <- NULL
    rm(dtrain_fold, dval_fold, pred_vec, train_idx, val_idx)
    
    # Two gc() calls are needed for R6 objects with C++ finalizers
    # (the first marks the object, the second runs the C++ destructor)
    invisible(gc())
    invisible(gc())
  }
  
  avg_best_iter <- mean(best_iters)
  avg_test_logloss <- mean(test_logloss_folds)
  message(sprintf("   -> Validation logloss (OOF): %.4f at %d iterations", avg_test_logloss, round(avg_best_iter)))
  
  # --- METRICS ---
  oof_preds <- max.col(oof_probs, ties.method = "random") - 1 
  acc <- sum(oof_preds == y_train_num) / length(y_train_num)
  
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
  
  results[[i]] <- data.frame(
    num_leaves = hp_grid$num_leaves[i],
    min_sum_hessian_in_leaf = hp_grid$min_sum_hessian_in_leaf[i],
    best_nrounds_eta_001 = round(avg_best_iter), 
    Test_mlogloss = avg_test_logloss,
    Accuracy = acc,
    Macro_AUC_PR = mean(auc_pr_classes),
    Macro_F1 = mean(f1_classes)
  )
  
  # =========================================================
  # INCREMENTAL SAVING AFTER EACH COMBINATION
  # =========================================================
  res_parcial <- bind_rows(results) %>% arrange(desc(Macro_F1))
  write_csv(res_parcial, "GridSearch_LightGBM.csv")
  message(sprintf("   [✓] Progress saved: %d/%d combinations in CSV.", i, nrow(hp_grid)))
}

#-----------------------------------------------------------
# 5. FINAL RESULT
#-----------------------------------------------------------
res_df <- bind_rows(results) %>% arrange(desc(Macro_F1))

best_model <- res_df[1, ]

message("\n=======================================================")
message("   GRID SEARCH FINISHED. BEST LIGHTGBM MODEL:")
message("=======================================================")
print(best_model)

message("\n>>> PARAMETERS FOR THE FINAL MODEL:")
message(sprintf("- learning_rate = 0.01"))
message(sprintf("- max_depth = 12"))
message(sprintf("- num_leaves = %d", best_model$num_leaves))
message(sprintf("- min_sum_hessian_in_leaf = %d", best_model$min_sum_hessian_in_leaf))
message(sprintf("- nrounds = %d (best CV iteration x 1.33)", round(best_model$best_nrounds_eta_001 * 1.33)))
message("=======================================================\n")