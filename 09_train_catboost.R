#===========================================================
# FINAL TRAINING OF THE CATBOOST BASE MODEL
#===========================================================

cran_packages <- c("caret", "dplyr", "data.table", "readr", "parallel", "devtools")
for (pkg in cran_packages) {
  if (!require(pkg, character.only = TRUE)) {
    install.packages(pkg, dependencies = TRUE)
    library(pkg, character.only = TRUE)
  }
}

if (!require("catboost", character.only = TRUE)) {
  devtools::install_github('catboost/catboost', subdir = 'catboost/R-package')
  require(catboost)
}

total_threads <- parallel::detectCores()
n_threads_cat <- max(1, floor(total_threads / 1.2))

grid_csv <- "GridSearch_CatBoost.csv"
results_opt <- read_csv(grid_csv, show_col_types = FALSE) %>% arrange(desc(Macro_F1)) 
best_model <- results_opt[1, ]

OPT_DEPTH <- best_model$depth
OPT_L2_REG <- best_model$l2_leaf_reg
# Best CV iteration x 1.33 (final refit on 100% of the base set)
OPT_ITERS <- round(best_model$best_iterations * 1.33)

output_dir <- "Model_CatBoost"
if (!dir.exists(output_dir)) dir.create(output_dir, showWarnings = FALSE, recursive = TRUE)

message(">>> 1. Loading training data...")
db <- fread("modeling_matrix.csv", header = TRUE) %>% as.data.frame()
idf <- read.csv("id_fuel.csv")

original_fuel_levels <- idf$fuel

db <- db[db$fuel %in% idf$id, ]

db$fuel2 <- factor(db$fuel, levels = idf$id, labels = original_fuel_levels)
num_classes <- length(original_fuel_levels) 
db$landform <- as.factor(db$landform)

# Base training set only
idRowTrain <- read.csv("idRow_trainData.csv")
dbTrain    <- db[which(row.names(db) %in% as.character(idRowTrain$x)), ]

vars_all <- unique(c("landform", "elevation", "aspect", "slope", 
                       "TPI", "roughness", "twi", 
                       "NDVI_SD", "NDBI_SD", "NDWI_SD", "VV_SD", "VH_SD",
                       names(db)[grep("P1|P2|P3", names(db))]))
rm(db)
gc()

message(">>> 2. One-hot encoding (including landform)...")
dmy_final <- dummyVars(as.formula(paste("~", paste(vars_all, collapse = " + "))), 
                       data = dbTrain[1:10, vars_all], fullRank = FALSE)

train_mat <- predict(dmy_final, newdata = dbTrain)
df_train_cat <- as.data.frame(train_mat)
y_train_num <- as.numeric(dbTrain$fuel2) - 1

message(">>> 3. Computing class weights...")
class_table <- table(y_train_num)
class_weights <- length(y_train_num) / (length(class_table) * as.numeric(class_table))
names(class_weights) <- names(class_table)
train_weights <- class_weights[as.character(y_train_num)]

message(">>> 4. Training final CatBoost model...")
pool_train <- catboost.load_pool(data = df_train_cat, label = y_train_num, weight = train_weights)

rm(train_mat, df_train_cat, dbTrain)
gc()

cat_params <- list(
  loss_function = 'MultiClass',
  iterations = OPT_ITERS,          
  depth = OPT_DEPTH,               
  l2_leaf_reg = OPT_L2_REG,        
  learning_rate = 0.1,             
  grow_policy = 'SymmetricTree', 
  bootstrap_type = 'Bernoulli',
  subsample = 0.7,            
  thread_count = n_threads_cat,      
  logging_level = 'Verbose'
)

set.seed(123)
final_model <- catboost.train(learn_pool = pool_train, params = cat_params)

message(sprintf("\n>>> Training finished. Trees: %d", final_model$tree_count))

message(">>> 5. Saving model and configuration...")
catboost.save_model(final_model, file.path(output_dir, "Final_Model_CatBoost.cbm"))

# Prediction configuration (one-hot encoder and predictor names)
saveRDS(list(dmy_final = dmy_final, 
             vars_all = vars_all, 
             original_fuel_levels = original_fuel_levels, 
             num_classes = num_classes), 
        file = file.path(output_dir, "Prediction_Config_CatBoost.rds"))

message(">>> [✓] CatBoost done.\n")