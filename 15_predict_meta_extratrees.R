# ==============================================================================
# Annual KITRAL fuel mapping - Script 15
# Annual inference with the Meta-ExtraTrees (Level-1) and rasterization
# (three regions, one year per run)
#
# Input : Probs_<Model>_<Region>_<year>/ (scripts 12-14), meta-feature cache (script 10),
#         kitral_lookup_table.csv
# Output: Probs_MetaET_<Region>_<year>/chunk_<i>_probs_meta.csv (class probabilities)
#         Maps_MetaET_<year>/MetaET_<Region>_<year>.tif (uncorrected map)
# Usage : KITRAL_YEAR=2021 Rscript 15_predict_meta_extratrees.R
# ==============================================================================
source("00_config.R")
set.seed(123)
Sys.setenv(OMP_NUM_THREADS = as.character(N_THREADS))
Sys.setenv(OPENBLAS_NUM_THREADS = as.character(N_THREADS))
options(expressions = 50000)

library(data.table)
library(dplyr)
library(ranger)
library(terra)

# 1. SETTINGS AND FOLDERS
# ------------------------------------------------------------------------------
regions <- REGIONS

year_run <- YEAR

cache_file <- CACHE_META

dir_out <- paste0("Maps_MetaET_", year_run)

# Folders where the base model probabilities are searched
base_prob_paths <- c(
  "./"
)

if (!dir.exists(dir_out)) dir.create(dir_out, recursive = TRUE)

dir.create("terra_temp", showWarnings = FALSE)
terraOptions(memfrac = 0, tempdir = "terra_temp", progress = 3)

# KITRAL class -> map code (grid_value)
kitral_lookup <- fread(KITRAL_LOOKUP) %>% as.data.frame()

# ==============================================================================
# 2. META-FEATURE CACHE AND META-EXTRATREES TRAINING
# ==============================================================================
if (!file.exists(cache_file)) {
  stop("ERROR: file not found: ", cache_file)
}

message("\n>>> Loading meta-feature cache: ", cache_file)
cache_probs <- readRDS(cache_file)
df_meta_train <- as.data.frame(cache_probs$df_meta_train)
rm(cache_probs); gc()

df_meta_train$Y <- as.factor(df_meta_train$Y)

# Class levels as stored in Y
original_fuel_levels <- levels(df_meta_train$Y)

# Standard names of the meta-features
idx_xgb_train <- grep("^XGB_", names(df_meta_train))
idx_cat_train <- grep("^CAT_", names(df_meta_train))
idx_lgb_train <- grep("^LGB_", names(df_meta_train))

names(df_meta_train)[idx_xgb_train] <- paste0("XGB_", original_fuel_levels)
names(df_meta_train)[idx_cat_train] <- paste0("CAT_", original_fuel_levels)
names(df_meta_train)[idx_lgb_train] <- paste0("LGB_", original_fuel_levels)

meta_vars <- c(
  paste0("XGB_", original_fuel_levels),
  paste0("CAT_", original_fuel_levels),
  paste0("LGB_", original_fuel_levels)
)

# Meta-ExtraTrees (same settings as in script 10)
message(">>> Training Meta-ExtraTrees (Level-1)...")
set.seed(123)
mod_xt <- ranger(
  Y ~ .,
  data = df_meta_train[, c("Y", meta_vars)],
  num.trees = 500,
  probability = TRUE,
  splitrule = "extratrees",
  mtry = 2,
  min.node.size = 10,
  num.threads = N_THREADS,
  sample.fraction = 0.7
)
message("    [✓] Meta-ExtraTrees trained.")

rm(df_meta_train); gc()

# Classes for the final decision
valid_classes <- original_fuel_levels

# ==============================================================================
# 3. PREDICTION AND RASTERIZATION BY REGION
# ==============================================================================

# Search a folder in the base paths
find_directory <- function(folder_name, paths) {
  for (p_base in paths) {
    full_path <- file.path(p_base, folder_name)
    if (dir.exists(full_path)) {
      return(full_path)
    }
  }
  return(NA)
}

for (region in regions) {
  message(sprintf("\n======================================================="))
  message(sprintf(">>> REGION: %s (YEAR %s)", toupper(region), year_run))
  message(sprintf("======================================================="))

  template_path <- template_file(region)

  if (!file.exists(template_path)) {
    stop("ERROR: template not found: '", template_path, "'")
  }

  message(">>> Loading template: ", template_path)
  r_template_region <- rast(template_path)
  if (nlyr(r_template_region) > 1) r_template_region <- r_template_region[[1]]

  # ----------------------------------------------------------------------------
  # Base model probability folders for this year
  # ----------------------------------------------------------------------------
  folder_xgb <- paste0("Probs_XGBoost_", region, "_", year_run)
  folder_cat <- paste0("Probs_CatBoost_", region, "_", year_run)
  folder_lgb <- paste0("Probs_LightGBM_", region, "_", year_run)

  dir_xgb <- find_directory(folder_xgb, base_prob_paths)
  dir_cat <- find_directory(folder_cat, base_prob_paths)
  dir_lgb <- find_directory(folder_lgb, base_prob_paths)

  if (is.na(dir_xgb) || is.na(dir_cat) || is.na(dir_lgb)) {
    message("   [!] Missing probability folder(s) for ", region, " (", year_run, "). Skipping.")
    next
  } else {
    message("   [✓] Folders found:")
    message("       XGB: ", dir_xgb)
    message("       CAT: ", dir_cat)
    message("       LGB: ", dir_lgb)
  }

  files_xgb <- sort(list.files(dir_xgb, pattern = "\\.csv$", full.names = TRUE))
  files_cat <- sort(list.files(dir_cat, pattern = "\\.csv$", full.names = TRUE))
  files_lgb <- sort(list.files(dir_lgb, pattern = "\\.csv$", full.names = TRUE))

  if (length(files_xgb) == 0) {
    message("   [!] No CSV files in ", dir_xgb, ". Skipping.")
    next
  }

  # Match files by chunk id
  extract_id <- function(paths) sub("^(chunk_[0-9]+)_.*", "\\1", basename(paths))

  df_paths <- data.frame(id = extract_id(files_xgb), xgb = files_xgb, stringsAsFactors = FALSE) %>%
    inner_join(data.frame(id = extract_id(files_cat), cat = files_cat, stringsAsFactors = FALSE), by = "id") %>%
    inner_join(data.frame(id = extract_id(files_lgb), lgb = files_lgb, stringsAsFactors = FALSE), by = "id")

  chunk_order <- as.numeric(gsub("chunk_", "", df_paths$id))
  if (!any(is.na(chunk_order))) {
    df_paths <- df_paths[order(chunk_order), ]
  }

  message(sprintf(">>> Predicting with Meta-ET and rasterizing %d blocks...", nrow(df_paths)))

  dir_temp_r <- paste0("temp_r_MetaET_", region)
  if (!dir.exists(dir_temp_r)) dir.create(dir_temp_r, recursive = TRUE)

  # Meta-ET class probabilities (input of the temporal rules and the margin)
  dir_probs_meta <- paste0("Probs_MetaET_", region, "_", year_run)
  if (!dir.exists(dir_probs_meta)) dir.create(dir_probs_meta, recursive = TRUE)

  for (i in seq_len(nrow(df_paths))) {
    if (i %% 10 == 0 || i == 1 || i == nrow(df_paths)) {
      message(sprintf("   %s (%d of %d)...", df_paths$id[i], i, nrow(df_paths)))
    }

    # a. Base model probabilities
    dt_xgb <- fread(df_paths$xgb[i])
    dt_cat <- fread(df_paths$cat[i])
    dt_lgb <- fread(df_paths$lgb[i])

    coords <- dt_xgb[, .(x, y)]
    dt_xgb[, c("x", "y") := NULL]
    dt_cat[, c("x", "y") := NULL]
    dt_lgb[, c("x", "y") := NULL]

    if (any(grepl("^(XGB_|CAT_|LGB_)?V[0-9]+$", names(dt_xgb)))) setnames(dt_xgb, paste0("XGB_", original_fuel_levels))
    if (any(grepl("^(XGB_|CAT_|LGB_)?V[0-9]+$", names(dt_cat)))) setnames(dt_cat, paste0("CAT_", original_fuel_levels))
    if (any(grepl("^(XGB_|CAT_|LGB_)?V[0-9]+$", names(dt_lgb)))) setnames(dt_lgb, paste0("LGB_", original_fuel_levels))

    # b. Meta-feature table
    dt_meta <- cbind(dt_xgb, dt_cat, dt_lgb)
    rm(dt_xgb, dt_cat, dt_lgb)
    dt_meta <- dt_meta[, ..meta_vars]

    # c. Meta-ET class probabilities
    preds_xt <- predict(mod_xt, data = dt_meta, num.threads = N_THREADS)$predictions
    rm(dt_meta)

    # Save probabilities: x, y + one column per class (META_<class>)
    dt_probs_meta <- as.data.table(preds_xt)
    setnames(dt_probs_meta, paste0("META_", colnames(preds_xt)))
    fwrite(cbind(coords, dt_probs_meta),
           file.path(dir_probs_meta, paste0(df_paths$id[i], "_probs_meta.csv")))
    rm(dt_probs_meta)

    # d. Class with the highest probability
    preds_valid <- preds_xt[, valid_classes, drop = FALSE]
    idx_max <- max.col(preds_valid, ties.method = "first")
    fuel_pred <- valid_classes[idx_max]
    rm(preds_xt, preds_valid, idx_max)

    # e. Map code (grid_value)
    grid_val <- kitral_lookup$grid_value[match(fuel_pred, kitral_lookup$fuel_type)]

    # f. Rasterize
    r.h <- r_template_region
    values(r.h) <- NA

    cell_idx <- cellFromXY(r.h, coords)
    valid_points <- !is.na(cell_idx)

    if (any(valid_points)) {
      values(r.h)[cell_idx[valid_points]] <- grid_val[valid_points]
    }

    partial_tif_path <- file.path(dir_temp_r, paste0(df_paths$id[i], ".tif"))
    writeRaster(r.h, partial_tif_path, overwrite = TRUE, datatype = "INT2U")

    rm(coords, fuel_pred, grid_val, r.h, cell_idx, valid_points)
    gc()
  }

  # 4. Final mosaic
  message("\n>>> Building VRT mosaic for ", region, "...")

  files.tif <- list.files(dir_temp_r, pattern = "\\.tif$", full.names = TRUE)
  vrt_file <- tempfile(fileext = ".vrt")
  vrt(files.tif, filename = vrt_file, overwrite = TRUE)

  r.out <- rast(vrt_file)
  names(r.out) <- "grid_value"

  message(">>> Trimming and writing the final GeoTIFF...")
  r.out <- trim(r.out)

  filename_out_final <- file.path(dir_out, paste0("MetaET_", region, "_", year_run, ".tif"))
  writeRaster(r.out, filename = filename_out_final, overwrite = TRUE, datatype = "INT2U")

  unlink(dir_temp_r, recursive = TRUE)
  message(">>> [✓] Map of ", region, " written: ", filename_out_final)
}

unlink("terra_temp", recursive = TRUE)
message("\n=======================================================")
message(">>> META-ET INFERENCE FINISHED.")
message("=======================================================")
