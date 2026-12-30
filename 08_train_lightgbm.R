#===========================================================
# FINAL TRAINING OF THE LIGHTGBM BASE MODEL
#===========================================================

cran_packages <- c("caret", "dplyr", "data.table", "readr", "parallel", "lightgbm", "Matrix")
for (pkg in cran_packages) {
  if (!require(pkg, character.only = TRUE)) {
    install.packages(pkg, dependencies = TRUE)
    library(pkg, character.only = TRUE)
  }
}

set.seed(123)
Sys.setenv(OMP_NUM_THREADS = "10")
Sys.setenv(OPENBLAS_NUM_THREADS = "10")
options(expressions = 50000)

total_threads <- parallel::detectCores()
threads <- 10#max(1, floor(total_threads / 1.2)) 

grid_csv <- "GridSearch_LightGBM.csv"
results_opt <- read_csv(grid_csv, show_col_types = FALSE) %>% arrange(desc(Macro_F1)) 
best_model <- results_opt[1, ]

OPT_LEAVES <- best_model$num_leaves
OPT_MIN_HESSIAN <- best_model$min_sum_hessian_in_leaf
OPT_ITERS <- round(best_model$best_nrounds_eta_001 * 1.33)

output_dir <- "Model_LightGBM"
if (!dir.exists(output_dir)) dir.create(output_dir, showWarnings = FALSE, recursive = TRUE)

message(">>> 1. Loading training data (folds 1-4)...")
db <- fread("modeling_matrix.csv", header = TRUE) %>% as.data.frame()
idf <- read.csv("id_fuel.csv")

original_fuel_levels <- idf$fuel

db <- db[db$fuel %in% idf$id, ]

db$fuel2 <- factor(db$fuel, levels = idf$id, labels = original_fuel_levels)
num_classes <- length(original_fuel_levels) 
db$landform <- as.factor(db$landform)

idRowTrain <- read.csv("idRow_trainData.csv")
dbTrain <- db[which(row.names(db) %in% as.character(idRowTrain$x)), ]

vars_all <- unique(c("landform", "elevation", "aspect", "slope", 
                       "TPI", "roughness", "twi", 
                       "NDVI_SD", "NDBI_SD", "NDWI_SD", "VV_SD", "VH_SD",
                       names(db)[grep("P1|P2|P3", names(db))]))
rm(db)
gc()

message(">>> 2. Building sparse matrix...")
dmy_final <- dummyVars(as.formula(paste("~", paste(vars_all, collapse = " + "))), 
                       data = dbTrain[1:10, vars_all], fullRank = FALSE)

train_mat <- as(predict(dmy_final, newdata = dbTrain), "dgCMatrix")
y_train_num <- as.numeric(dbTrain$fuel2) - 1

message(">>> 3. Computing class weights...")
class_table <- table(y_train_num)
class_weights <- length(y_train_num) / (length(class_table) * as.numeric(class_table))
names(class_weights) <- names(class_table)
train_weights <- class_weights[as.character(y_train_num)]

message(">>> 4. Training final LightGBM model...")
dtrain_final <- lgb.Dataset(data = train_mat, label = y_train_num, weight = as.numeric(train_weights), free_raw_data = TRUE)
rm(train_mat, dbTrain)
gc()

data.table::setDTthreads(1)

lgb_params <- list(
  objective = "multiclass",
  num_class = num_classes,
  metric = "multi_logloss",
  learning_rate = 0.01,
  max_depth = 12L,
  num_leaves = OPT_LEAVES,
  min_sum_hessian_in_leaf = OPT_MIN_HESSIAN,
  bagging_fraction = 0.7,
  bagging_freq = 1L,
  feature_fraction = 0.7,
  lambda_l2 = 1L,
  lambda_l1 = 0,             
  num_threads = 10L,      
  seed = 123L,               
  force_col_wise = TRUE,
  histogram_pool_size = 2048L,
  verbose = 1
)

set.seed(123)
final_model <- lgb.train(params = lgb_params, data = dtrain_final, nrounds = OPT_ITERS,
valids = list(train = dtrain_final), # prints the training loss
  eval_freq = 1)

message("\n>>> 5. Saving model...")
lgb.save(final_model, file.path(output_dir, "Final_Model_LGBM.txt"))
saveRDS(list(dmy_final = dmy_final, vars_all = vars_all, original_fuel_levels = original_fuel_levels, num_classes = num_classes), 
        file = file.path(output_dir, "Prediction_Config_LGBM.rds"))
message(">>> [✓] LightGBM done.\n")