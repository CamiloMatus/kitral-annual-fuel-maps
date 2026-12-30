#===========================================================
# Annual KITRAL fuel mapping - Script 11
# Predictor extraction for annual inference (one region and year per run)
#
# Input : DataCube_<Region>_<year>/ exported with 01_gee_datacube.js
# Output: Predictors_<Region>_<year>/chunk_<i>.csv and raster_template_<region>.tif
# Usage : KITRAL_YEAR=2021 Rscript 11_make_prediction_data.R Maule
#===========================================================
source("00_config.R")

library(terra)
library(data.table)
require(dplyr)

region <- read_region()

# 1. Temporary storage for terra
#    (one temporary folder per region, so the three regions can run at the same time)
dir_tmp <- paste0("terra_temp_11_", region)
dir.create(dir_tmp, showWarnings = FALSE)
terraOptions(
  memfrac = 0,
  tempdir = dir_tmp,
  progress = 3
)

blockSize <- 200  # rows per block
dir_cube  <- file.path(DIR_DATA, paste0("DataCube_", region, "_", YEAR))
dir_out   <- paste0("Predictors_", region, "_", YEAR)

if (!dir.exists(dir_out)) {
  dir.create(dir_out, recursive = TRUE)
}

#-----------------------------------------------------------
# 2. DATA CUBE LAYERS
#-----------------------------------------------------------
message(">>> Loading data cube layers: ", dir_cube)

# Large GEE exports are split into tiles (<name>-0000000000-0000000000.tif);
# tiles are mosaicked on the fly
read_layer <- function(layer_name) {
  f <- list.files(dir_cube, pattern = paste0("^", layer_name, "(-[0-9]{10}-[0-9]{10})?\\.tif$"), full.names = TRUE)
  if (length(f) == 0) stop("Layer not found: ", file.path(dir_cube, layer_name))
  if (length(f) > 1) vrt(f) else rast(f)
}

# NASADEM with a 1 km buffer
nasadem_buf <- read_layer(paste0(region, "_nasadem_buffered"))[[c("elevation", "aspect", "slope")]]

landform  <- read_layer(paste0(region, "_landform"))
tpi       <- read_layer(paste0(region, "_tpi"))
twi       <- read_layer(paste0(region, "_twi"))

s1_p1 <- read_layer(paste0(region, "_sentinel-1_P1"))
s1_p2 <- read_layer(paste0(region, "_sentinel-1_P2"))
s1_p3 <- read_layer(paste0(region, "_sentinel-1_P3"))

s2_p1 <- read_layer(paste0(region, "_sentinel-2_P1"))
s2_p2 <- read_layer(paste0(region, "_sentinel-2_P2"))
s2_p3 <- read_layer(paste0(region, "_sentinel-2_P3"))

idx_p1 <- read_layer(paste0(region, "_sentinel-2-index-variables_P1"))
idx_p2 <- read_layer(paste0(region, "_sentinel-2-index-variables_P2"))
idx_p3 <- read_layer(paste0(region, "_sentinel-2-index-variables_P3"))

evi_p1 <- read_layer(paste0(region, "_evi-stats_P1"))
evi_p2 <- read_layer(paste0(region, "_evi-stats_P2"))
evi_p3 <- read_layer(paste0(region, "_evi-stats_P3"))

#-----------------------------------------------------------
# 3. ROUGHNESS AND CROP TO THE REGION BOUNDARY
#-----------------------------------------------------------
message(">>> Computing roughness and cropping to the region boundary...")

# 1. Roughness computed with the buffered DEM (complete neighbourhoods at the edges)
roughness_buf <- terra::terrain(nasadem_buf[["elevation"]], v = "roughness")
names(roughness_buf) <- "roughness"

# 2. 'tpi' is used as template, since it is masked to the region boundary
nasadem   <- terra::mask(terra::crop(nasadem_buf, tpi), tpi)
roughness <- terra::mask(terra::crop(roughness_buf, tpi), tpi)

#-----------------------------------------------------------
# 4. PREDICTOR STACK AND SPATIAL TEMPLATE
#-----------------------------------------------------------
message(">>> Stacking predictors and saving the spatial template...")

r_predictors <- c(
  landform, nasadem[["elevation"]], nasadem[["aspect"]], nasadem[["slope"]],
  tpi, roughness, twi,
  evi_p1, evi_p2, evi_p3,
  s1_p1, s1_p2, s1_p3,
  idx_p1, idx_p2, idx_p3,
  s2_p1, s2_p2, s2_p3
)

# Rename landform if GEE exported it as 'constant'
names(r_predictors)[names(r_predictors) == "constant"] <- "landform"

# Spatial template for rasterizing the predictions
r_template <- r_predictors[[1]]
writeRaster(r_template, file.path(dir_out, paste0("raster_template_", tolower(region), ".tif")),
            overwrite = TRUE, datatype = "INT2U")

nrows.r <- nrow(r_predictors)
ncols.r <- ncol(r_predictors)
num_chunks <- ceiling(nrows.r / blockSize)

# Free memory before the loop
rm(nasadem, landform, tpi, twi, nasadem_buf, roughness_buf, roughness)
rm(s1_p1, s1_p2, s1_p3, s2_p1, s2_p2, s2_p3, idx_p1, idx_p2, idx_p3, evi_p1, evi_p2, evi_p3)
gc()

#-----------------------------------------------------------
# 5. LOOP: EXTRACTION AND EXPORT TO CSV
#-----------------------------------------------------------
message("\n>>> Extracting predictors by blocks...")

terra::readStart(r_predictors)

for (i in 1:num_chunks) {
  start_row <- (i - 1) * blockSize + 1
  nrows_block <- min(blockSize, nrows.r - start_row + 1)

  message(paste("   Block", i, "of", num_chunks, "(rows", start_row, "to", (start_row + nrows_block - 1), ")"))

  # Raster values
  v <- terra::readValues(r_predictors, start_row, nrows_block, 1, ncols.r, dataframe = TRUE)

  # Cell coordinates
  cells <- terra::cellFromRowCol(r_predictors, start_row, 1):terra::cellFromRowCol(r_predictors, start_row + nrows_block - 1, ncols.r)
  coords <- terra::xyFromCell(r_predictors, cells)

  # Coordinates + predictors
  d.h <- cbind(coords, v) %>% as.data.table()

  # Drop cells outside the region
  d.h <- d.h[!is.na(elevation)]

  if(nrow(d.h) > 0) {
    # Inter-seasonal standard deviations
    d.h[, NDVI_SD := apply(.SD, 1, sd, na.rm = TRUE), .SDcols = c("ndvi_P1", "ndvi_P2", "ndvi_P3")]
    d.h[, NDBI_SD := apply(.SD, 1, sd, na.rm = TRUE), .SDcols = c("ndbi_P1", "ndbi_P2", "ndbi_P3")]
    d.h[, NDWI_SD := apply(.SD, 1, sd, na.rm = TRUE), .SDcols = c("ndwi_P1", "ndwi_P2", "ndwi_P3")]
    d.h[, VV_SD   := apply(.SD, 1, sd, na.rm = TRUE), .SDcols = c("VV_P1", "VV_P2", "VV_P3")]
    d.h[, VH_SD   := apply(.SD, 1, sd, na.rm = TRUE), .SDcols = c("VH_P1", "VH_P2", "VH_P3")]

    # Remaining NAs set to 0
    for (col in names(d.h)) {
      if (any(is.na(d.h[[col]]))) {
        set(d.h, i = which(is.na(d.h[[col]])), j = col, value = 0)
      }
    }

    fwrite(d.h, file.path(dir_out, paste0("chunk_", i, ".csv")), row.names = FALSE)
  }
}

terra::readStop(r_predictors)
rm(r_predictors)

unlink(dir_tmp, recursive = TRUE)
gc()

message("\n=======================================================")
message("       PREDICTOR EXTRACTION FINISHED        ")
message("=======================================================")
message(sprintf(" CSV files and spatial template in: '%s'", dir_out))
message("=======================================================\n")
