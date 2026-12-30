#===========================================================
# Annual KITRAL fuel mapping - Script 03
# Spatial block partitioning into six folds
#   Folds 1-4 (80%): base training (Level-0)
#   Fold 5   (10%): meta-training (Level-1)
#   Fold 6   (10%): blind test
#
# Input : modeling_matrix.csv (script 02)
# Outputs:
#   - idRow_trainData.csv, idRow_MetaTrain_Spatial.csv, idRow_MetaTest_Spatial.csv
#===========================================================

library(data.table)
library(dplyr)
library(readr)

message("Loading data...")
db <- fread("modeling_matrix.csv", header = TRUE) %>% as.data.frame()
db$row_id <- 1:nrow(db)

#-----------------------------------------------------------
# 1. SPATIAL GRID OF ~300 x 300 m BLOCKS
#-----------------------------------------------------------
block_rows <- 300   # block size (m)

range_x <- max(db$x, na.rm = TRUE) - min(db$x, na.rm = TRUE)
range_y <- max(db$y, na.rm = TRUE) - min(db$y, na.rm = TRUE)

breaks_x <- ceiling(range_x / block_rows)
breaks_y <- ceiling(range_y / block_rows)
message(sprintf("Grid of %d x %d blocks", breaks_x, breaks_y))

grid_x <- cut(db$x, breaks = breaks_x, labels = FALSE)
grid_y <- cut(db$y, breaks = breaks_y, labels = FALSE)
db$block_id <- paste(grid_x, grid_y, sep = "_")

#-----------------------------------------------------------
# 2. WEIGHTED RANDOM ASSIGNMENT OF BLOCKS TO SIX FOLDS
#-----------------------------------------------------------
set.seed(123)
unique_blocks <- unique(db$block_id)

fold_probs <- c(0.2, 0.2, 0.2, 0.2, 0.1, 0.1)

fold_assignment <- sample(x = 1:6, size = length(unique_blocks),
                           replace = TRUE, prob = fold_probs)

fold_map <- data.frame(block_id = unique_blocks, fold = fold_assignment)
db <- db %>% left_join(fold_map, by = "block_id")

#-----------------------------------------------------------
# 3. EXPORT ROW IDENTIFIERS OF EACH SET
#-----------------------------------------------------------
train_data      <- db %>% filter(fold %in% 1:4)
meta_train_data <- db %>% filter(fold == 5)
meta_test_data  <- db %>% filter(fold == 6)

write_csv(data.frame(x = train_data$row_id, fold = train_data$fold), "idRow_trainData.csv")
write_csv(data.frame(x = meta_train_data$row_id), "idRow_MetaTrain_Spatial.csv")
write_csv(data.frame(x = meta_test_data$row_id),  "idRow_MetaTest_Spatial.csv")
