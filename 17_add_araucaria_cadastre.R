# ==============================================================================
# Annual KITRAL fuel mapping - Script 17
# Post-processing: Araucaria (BN02 = 15) added from the official forest cadastre
# Only polygons dominated by Araucaria araucana with dense or semi-dense cover.
# Water (32), urban (33) and bare soil (34) pixels are never replaced.
#
# Input : Maps_Rules_<year>/ (script 16), cadastre shapefiles
# Output: Maps_Final_<year>/KITRAL_<Region>_<year>.tif (final maps)
# Usage : KITRAL_YEAR=2021 Rscript 17_add_araucaria_cadastre.R
# ==============================================================================

library(terra)
source("00_config.R")

# 1. FOLDERS AND CADASTRE SHAPEFILES
# ------------------------------------------------------------------------------
year_run <- YEAR

dir_in  <- paste0("Maps_Rules_", year_run)
dir_out <- paste0("Maps_Final_", year_run)

if (!dir.exists(dir_out)) dir.create(dir_out, recursive = TRUE)

dir.create("terra_temp_post", showWarnings = FALSE)
terraOptions(memfrac = 0.6, tempdir = "terra_temp_post", progress = 3)

cadastre_paths <- c(
  "Biobio" = file.path(DIR_DATA, "cadastre/08__regi_n_del_biobio_actualizaci_n_2024.shp"),
  "Maule"  = file.path(DIR_DATA, "cadastre/07__regi_n_del_maule_actualizaci_n_2024.shp"),
  "Nuble"  = file.path(DIR_DATA, "cadastre/16__regi_n_del_nuble_actualizaci_n_2024.shp")
)

# 2. CLASSES THAT ARE NEVER REPLACED
# ------------------------------------------------------------------------------
# - 32 -> Water bodies (SV01)
# - 33 -> Urban areas (SV02)
# - 34 -> Bare soil (SV03)
protected_classes <- c(32, 33, 34)

# ==============================================================================
# 3. LOOP BY REGION
# ==============================================================================
for (region in names(cadastre_paths)) {
  message(sprintf("\n======================================================="))
  message(sprintf(">>> REGION: %s (YEAR %s)", toupper(region), year_run))
  message(sprintf("======================================================="))

  tif_in_path <- file.path(dir_in, paste0("MetaET_", region, "_", year_run, ".tif"))
  shp_path    <- cadastre_paths[[region]]
  tif_out_path <- file.path(dir_out, paste0("KITRAL_", region, "_", year_run, ".tif"))

  if (!file.exists(tif_in_path)) {
    message("   [!] Map not found: ", tif_in_path, ". Skipping.")
    next
  }

  if (!file.exists(shp_path)) {
    message("   [!] Shapefile not found: ", shp_path, ". Skipping.")
    next
  }

  # a. Meta-ET map
  r_pred <- rast(tif_in_path)

  # b. Cadastre polygons dominated by Araucaria
  message(">>> Reading cadastre: ", shp_path)
  v_cat <- vect(shp_path)

  # Araucaria forest type, Araucaria araucana as main species, dense or semi-dense cover
  idx_araucaria <- which(
    !is.na(v_cat$TIPO_FORES) & v_cat$TIPO_FORES == "Araucaria" &
    !is.na(v_cat$ESPECI1_CI) & v_cat$ESPECI1_CI == "Araucaria araucana" &
    v_cat$COBERTURA %in% c("Denso", "Semidenso")
  )

  if (length(idx_araucaria) == 0) {
    message("   [i] No dense Araucaria polygons in ", region, ".")
    message("   [✓] Writing the map unchanged: ", tif_out_path)
    writeRaster(r_pred, filename = tif_out_path, overwrite = TRUE, datatype = "INT2U")
    rm(r_pred, v_cat); gc()
    next
  }

  message(sprintf(">>> %d Araucaria polygons in %s. Rasterizing...", length(idx_araucaria), region))
  v_araucaria <- v_cat[idx_araucaria, ]
  rm(v_cat); gc()

  if (!same.crs(v_araucaria, r_pred)) {
    v_araucaria <- project(v_araucaria, crs(r_pred))
  }

  r_araucaria <- rasterize(v_araucaria, r_pred, field = 15, background = NA)

  # c. Replacement, except for non-fuel classes
  message(">>> Adding Araucaria...")
  replace_cond <- !is.na(r_araucaria) & !is.na(r_pred) & !(r_pred %in% protected_classes)

  r_final <- ifel(replace_cond, 15, r_pred)
  names(r_final) <- "grid_value"

  # d. Final GeoTIFF
  writeRaster(r_final, filename = tif_out_path, overwrite = TRUE, datatype = "INT2U")
  message(">>> [✓] Final map written: ", tif_out_path)

  rm(r_pred, v_araucaria, r_araucaria, replace_cond, r_final)
  gc()
}

unlink("terra_temp_post", recursive = TRUE)
message("\n=======================================================")
message(">>> POST-PROCESSING FINISHED.")
message("=======================================================")
