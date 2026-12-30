#===========================================================
# FINAL TRAINING OF THE XGBOOST BASE MODEL
# Steps:
#   0. Package loading and thread settings.
#   1. Optimal hyperparameters read from the tuning CSV (iterations x 1.33 for the full base set).
#   2. One-hot encoding and sparse matrix (dgCMatrix).
#   3. Training with a fixed number of iterations (no early stopping).
#   4. Saving of the model and prediction configuration (.xgb and .rds).
#===========================================================

# =========================================================
# >>> 0.1 PACKAGES <<<
# =========================================================
set.seed(123)
Sys.setenv(OMP_NUM_THREADS = "11")
Sys.setenv(OPENBLAS_NUM_THREADS = "11")
options(expressions = 50000)

cran_packages <- c("caret", "dplyr", "data.table", "readr", "parallel", "xgboost", "Matrix")

for (pkg in cran_packages) {
  if (!require(pkg, character.only = TRUE)) {
    message(sprintf("Installing CRAN package '%s'...", pkg))
    install.packages(pkg, dependencies = TRUE)
    library(pkg, character.only = TRUE)
  }
}


# =========================================================
# >>> 0.3 OPTIMAL HYPERPARAMETERS <<<
# =========================================================
grid_csv <- "GridSearch_XGBoost.csv"

if (!file.exists(grid_csv)) {
  stop(paste("Error: file", grid_csv, "not found in the working directory."))
}

message(">>> 0.3 Reading tuning results...")
results_opt <- read_csv(grid_csv, show_col_types = FALSE) %>% 
  arrange(desc(Macro_F1)) 

best_model <- results_opt[1, ]

OPT_DEPTH <- best_model$max_depth
OPT_MIN_CHILD <- best_model$min_child_weight

# Each CV model used 75% of the base set (3 of 4 folds); the final refit uses 100%
OPT_ITERS <- round(best_model$best_nrounds_eta_01 * 1.33)

message(sprintf("    [✓] Optimal hyperparameters:"))
message(sprintf("        - Max Depth        : %d", OPT_DEPTH))
message(sprintf("        - Min Child Weight : %d", OPT_MIN_CHILD))
message(sprintf("        - Iterations Base  : %d (best CV iteration x 1.33)", OPT_ITERS))


output_dir <- "Model_XGBoost"
if (!dir.exists(output_dir)) {
  dir.create(output_dir, showWarnings = FALSE, recursive = TRUE)
}

#-----------------------------------------------------------
# 1. DATA LOADING (BASE TRAINING SET, FOLDS 1-4)
#-----------------------------------------------------------
message(">>> 1. Loading training data...")
db <- fread("modeling_matrix.csv", header = TRUE) %>% as.data.frame()

idf <- read.csv("id_fuel.csv")

original_fuel_levels <- idf$fuel

db <- db[db$fuel %in% idf$id, ]

db$fuel2 <- factor(db$fuel, levels = idf$id, labels = original_fuel_levels)
num_classes <- length(original_fuel_levels) 

db$landform <- as.factor(db$landform)

idRowTrain <- read.csv("idRow_trainData.csv")

# Base training set only
dbTrain <- db[which(row.names(db) %in% as.character(idRowTrain$x)), ]

vars_all <- unique(c("landform", "elevation", "aspect", "slope", 
                       "TPI", "roughness", "twi", 
                       "NDVI_SD", "NDBI_SD", "NDWI_SD", "VV_SD", "VH_SD",
                       names(db)[grep("P1|P2|P3", names(db))]))
rm(db)
gc()

#-----------------------------------------------------------
# 2. ONE-HOT ENCODING AND SPARSE MATRIX (dgCMatrix)
#-----------------------------------------------------------
message(">>> 2. Building sparse matrix...")
dmy_final <- dummyVars(as.formula(paste("~", paste(vars_all, collapse = " + "))), 
                       data = dbTrain[1:10, vars_all], fullRank = FALSE)

# Sparse matrix for XGBoost
train_mat <- predict(dmy_final, newdata = dbTrain)
train_mat <- as(train_mat, "dgCMatrix")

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

#-----------------------------------------------------------
# 4. FINAL XGBOOST MODEL
#-----------------------------------------------------------
message(">>> 4. Training final model...")

dtrain_final <- xgb.DMatrix(data = train_mat, label = y_train_num, weight = as.numeric(train_weights))

# Free memory
rm(train_mat, dbTrain)
gc()

xgb_params <- list(
  objective = "multi:softprob",
  num_class = num_classes,
  eval_metric = "mlogloss", 
  eta = 0.01,
  max_depth = OPT_DEPTH,
  min_child_weight = OPT_MIN_CHILD,
  subsample = 0.7,
  colsample_bytree = 0.7,
  gamma = 0,
  lambda = 1,
  alpha = 0,
  tree_method = "hist", # histogram-based algorithm
  nthread = 11
)

set.seed(123)
final_model <- xgb.train(
  params = xgb_params,
  data = dtrain_final,
  nrounds = OPT_ITERS,
  evals = list(train = dtrain_final)
)

#-----------------------------------------------------------
# 5. SAVE MODEL AND CONFIGURATION
#-----------------------------------------------------------
message("\n>>> 5. Saving model and configuration...")

xgb.save(final_model, file.path(output_dir, "Final_Model_XGB.xgb"))

prediction_config <- list(
  dmy_final = dmy_final,
  vars_all = vars_all,
  original_fuel_levels = original_fuel_levels,
  num_classes = num_classes
)

saveRDS(prediction_config, file = file.path(output_dir, "Prediction_Config_XGB.rds"))

message("=======================================================")
message("   DONE")
message("   Model (.xgb) and configuration (.rds) saved in: ")
message(sprintf("   '%s'", output_dir))
message("=======================================================\n")