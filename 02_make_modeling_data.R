#===========================================================
# Annual KITRAL fuel mapping - Script 02
# Preparation of the modeling dataset
#
# Inputs:
#   - GEE data cubes exported with 01_gee_datacube.js (run once per region with
#     seasonYear = 2021), downloaded from Google Drive into the working directory.
#     Each run creates the folder DataCube_<projectName>_<seasonYear>.
#   - Field reference polygons (RPC): rpc_kitral_fuels_2021.gpkg
#     (BN01 recording errors, MT05 and unclassified polygons already removed)
# Outputs:
#   - <region>DC_Full.tif           (full regional data cubes, used for annual inference)
#   - <region>DC_FuelRPC_Masked.tif (data cubes masked to the reference polygons)
#   - id_fuel.csv                   (numeric id of each KITRAL class)
#   - modeling_matrix.csv          (pixel-level modeling matrix)
#===========================================================

library(sf)
library(terra)
library(data.table)

# Temporary storage for terra (large rasters are written to disk early)
dir.create("terra_temp", showWarnings = FALSE)
terraOptions(memfrac = 0.6, tempdir = "terra_temp", progress = 3)

#===========================================================
# 1. INPUT DATA CUBES
#===========================================================
# projectName used in 01_gee_datacube.js for each region, and reference year
season_year   <- 2021
project_names <- c(biobio = "Biobio", maule = "Maule", nuble = "Nuble")
dir_cubes     <- setNames(paste0("DataCube_", project_names, "_", season_year), names(project_names))

# Read all GEE exports of one region into a single aligned SpatRaster.
# Large exports are split by GEE into tiles (<prefix>-0000000000-0000000000.tif),
# which are mosaicked here. The NASADEM layers are exported with a 1 km buffer,
# so all layers are cropped/extended to the Sentinel-2 grid (same 30 m transform).
load_cube <- function(dir) {
  f  <- list.files(dir, pattern = "\\.tif$", full.names = TRUE)
  bn <- basename(f)
  prefixes <- unique(sub("(-[0-9]{10}-[0-9]{10})?\\.tif$", "", bn))
  layers <- lapply(prefixes, function(p) {
    fp <- f[grepl(paste0("^", p, "(-[0-9]{10}-[0-9]{10})?\\.tif$"), bn)]
    if (length(fp) > 1) vrt(fp) else rast(fp)
  })
  names(layers) <- prefixes
  ref <- layers[[grep("sentinel-2_P1$", prefixes)[1]]]
  aligned <- lapply(layers, function(r) extend(crop(r, ref, snap = "near"), ref, snap = "near"))
  rast(aligned)
}

#===========================================================
# 2. RESPONSE VARIABLE: KITRAL REFERENCE POLYGONS
#===========================================================
message("\n>>> 2. Loading reference polygons...")
fuels_0 <- read_sf("rpc_kitral_fuels_2021.gpkg")
fuels_0 <- st_transform(fuels_0, 32718)   # UTM 18S, same CRS as the data cubes

# BN02 is not modelled: it is added after inference from the official cadastre
fuels <- fuels_0[fuels_0$Name != "BN02", ]
namesFuels <- unique(fuels$Name)

#===========================================================
# 3. REGIONAL DATA CUBES: FULL AND MASKED VERSIONS
#===========================================================
message("\n>>> 3. Building full and masked regional data cubes...")

for (reg in names(dir_cubes)) {
  message("   -> Region: ", reg)
  dc_full <- load_cube(dir_cubes[[reg]])
  writeRaster(dc_full, paste0(reg, "DC_Full.tif"), overwrite = TRUE)

  cropped   <- terra::crop(dc_full, ext(fuels))
  dc_masked <- terra::mask(cropped, fuels)
  writeRaster(dc_masked, paste0(reg, "DC_FuelRPC_Masked.tif"), overwrite = TRUE)

  rm(dc_full, cropped, dc_masked)
  gc()
}

#===========================================================
# 4. MERGE, ROUGHNESS AND FINAL MASK
#===========================================================
message("\n>>> 4. Loading full data cubes...")
dc_bio <- rast("biobioDC_Full.tif")
dc_mau <- rast("mauleDC_Full.tif")
dc_nub <- rast("nubleDC_Full.tif")

# Bounding box of the reference polygons plus a 120 m buffer (4 pixels),
# so that roughness is computed with complete neighbourhoods at the edges
bbox_buffer <- ext(fuels) + 120

c_bio <- terra::crop(dc_bio, bbox_buffer)
c_mau <- terra::crop(dc_mau, bbox_buffer)
c_nub <- terra::crop(dc_nub, bbox_buffer)

message(">>> Merging regions...")
r_merged <- terra::merge(terra::merge(c_mau, c_nub), c_bio)

# Terrain roughness, computed on the buffered block (TWI comes from the GEE data cube)
message(">>> Computing roughness...")
roughness <- terra::terrain(r_merged[["elevation"]], v = "roughness")
names(roughness) <- "roughness"

r_predictors_raw <- c(r_merged, roughness)

message(">>> Applying the reference polygon mask...")
r_predictors <- terra::mask(r_predictors_raw, fuels)

rm(dc_bio, dc_mau, dc_nub, c_bio, c_mau, c_nub, r_merged, roughness, r_predictors_raw)
gc()

#===========================================================
# 5. RASTERIZATION OF THE RESPONSE VARIABLE (75% PURITY RULE)
#===========================================================
message("\n>>> 5. Rasterizing reference polygons...")
for (i in seq_along(namesFuels)) {
  fuel_i <- namesFuels[i]
  message(sprintf("   Class %s (%d of %d)", fuel_i, i, length(namesFuels)))

  fuels_i <- fuels[fuels$Name == fuel_i, ]
  out_i <- terra::rasterize(x = fuels_i, y = r_predictors, field = "Name", cover = TRUE)

  # A pixel is assigned to a class only if the class covers >= 75% of it
  out_i[out_i < 0.75]  <- NA
  out_i[out_i >= 0.75] <- i

  if (i == 1) {
    out <- out_i
  } else {
    out <- mosaic(out, out_i, fun = "sum")
  }
}

fuelsID <- data.frame(id = seq_along(namesFuels), fuel = namesFuels)
write.csv(fuelsID, file = "id_fuel.csv", row.names = FALSE)

r_final <- c(out, r_predictors)
names(r_final)[1] <- "fuel"

rm(out, out_i, fuels_0, fuels, fuels_i)
gc()

#===========================================================
# 6. BLOCK-WISE EXPORT TO CSV (INTER-SEASONAL SD COMPUTED HERE)
#===========================================================
message("\n>>> 6. Exporting modeling_matrix.csv...")

block_size  <- 2000
total_rows  <- nrow(r_final)
nc          <- ncol(r_final)
output_file <- "modeling_matrix.csv"

readStart(r_final)
header <- c("x", "y", names(r_final), "NDVI_SD", "NDBI_SD", "NDWI_SD", "VV_SD", "VH_SD")
writeLines(paste(header, collapse = ","), output_file)

n_fuel_pixels  <- 0
n_final_pixels <- 0

for (start_row in seq(1, total_rows, by = block_size)) {
  end_row     <- min(start_row + block_size - 1, total_rows)
  nrows_block <- end_row - start_row + 1
  message(sprintf("   Rows %d to %d of %d", start_row, end_row, total_rows))

  cell_values <- terra::values(r_final, row = start_row, nrows = nrows_block, mat = TRUE)
  cell_ids  <- ((start_row - 1) * nc + 1):(end_row * nc)
  coords  <- terra::xyFromCell(r_final, cell_ids)

  df <- data.table(coords, cell_values)
  setnames(df, c("x", "y", names(r_final)))

  # Keep only pixels with a valid reference class
  df <- df[!is.na(fuel)]
  n_fuel_pixels <- n_fuel_pixels + nrow(df)

  if (nrow(df) > 0) {
    # Standard deviation across the three seasonal windows (P1, P2, P3)
    df[, NDVI_SD := apply(.SD, 1, sd, na.rm = TRUE), .SDcols = c("ndvi_P1", "ndvi_P2", "ndvi_P3")]
    df[, NDBI_SD := apply(.SD, 1, sd, na.rm = TRUE), .SDcols = c("ndbi_P1", "ndbi_P2", "ndbi_P3")]
    df[, NDWI_SD := apply(.SD, 1, sd, na.rm = TRUE), .SDcols = c("ndwi_P1", "ndwi_P2", "ndwi_P3")]
    df[, VV_SD   := apply(.SD, 1, sd, na.rm = TRUE), .SDcols = c("VV_P1", "VV_P2", "VV_P3")]
    df[, VH_SD   := apply(.SD, 1, sd, na.rm = TRUE), .SDcols = c("VH_P1", "VH_P2", "VH_P3")]

    df_ok <- na.omit(df)
    n_final_pixels <- n_final_pixels + nrow(df_ok)
    if (nrow(df_ok) > 0) fwrite(df_ok, output_file, append = TRUE, col.names = FALSE)
    rm(df_ok)
  }
  rm(cell_values, coords, df)
}

readStop(r_final)

# Check: 69 predictors expected (all columns except x, y and fuel)
n_pred <- length(header) - 3
message("Predictors in the modeling matrix: ", n_pred, if (n_pred != 69) "  <-- WARNING: expected 69" else "")

message("\nPixels with a reference class : ", n_fuel_pixels)
message("Pixels exported to CSV       : ", n_final_pixels)
if (n_fuel_pixels > n_final_pixels) {
  message("Pixels dropped due to NA predictors: ", n_fuel_pixels - n_final_pixels)
}

rm(r_final)
gc()
