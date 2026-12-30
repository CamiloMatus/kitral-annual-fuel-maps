# ==============================================================================
# 00_config.R - COMMON SETTINGS FOR THE PREDICTION SCRIPTS (11-17)
# All prediction scripts source() this file. Year, folders and regions are
# set here or through environment variables.
# ==============================================================================

# --- Project folders ------------------------------------------------------------
#     By default everything is in the working directory, as in scripts 02-10.
BASE        <- normalizePath(Sys.getenv("KITRAL_BASE", "."), mustWork = FALSE)
DIR_DATA   <- Sys.getenv("KITRAL_DATA",    BASE)   # DataCube_*, cadastre/, kitral_lookup_table.csv, modeling_matrix.csv, idRow_*.csv
DIR_MODELS <- Sys.getenv("KITRAL_MODELS",  BASE)   # Model_*, Stacking
DIR_RES     <- Sys.getenv("KITRAL_RESULTS", BASE)   # all outputs

# --- Year and regions -----------------------------------------------------------
YEAR     <- Sys.getenv("KITRAL_YEAR", "2021")   # e.g. KITRAL_YEAR=2020 Rscript ...
REGIONS <- c("Nuble", "Maule", "Biobio")

# --- Threads: cores requested from Slurm (-c), or 12 when run manually -----------
N_THREADS <- as.integer(Sys.getenv("SLURM_CPUS_PER_TASK", "12"))

# --- Working directory ------------------------------------------------------------
#     With slurm/run.sh the work is done in $SCRATCH and the new outputs are
#     copied to DIR_RES at the end. Otherwise the work is done in DIR_RES.
dir.create(DIR_RES, showWarnings = FALSE, recursive = TRUE)
WORKDIR <- Sys.getenv("KITRAL_WORKDIR", DIR_RES)
setwd(WORKDIR)
message(">>> Working directory: ", getwd())

# --- Region passed as argument (scripts 11-14) ----------------------------------
#     Usage: Rscript 12_predict_catboost.R Maule
read_region <- function() {
  args <- commandArgs(trailingOnly = TRUE)
  if (length(args) < 1 || !(args[1] %in% REGIONS)) {
    stop("Give the region as argument: ", paste(REGIONS, collapse = " / "))
  }
  args[1]
}

# --- Split of blocks between jobs (Slurm job array) -------------------------------
#     With  sbatch --array=0-(N-1) ...  each job processes 1 of every N blocks.
#     Without --array, all blocks are processed.
select_part <- function(files_in) {
  id  <- Sys.getenv("SLURM_ARRAY_TASK_ID",  "")
  max <- Sys.getenv("SLURM_ARRAY_TASK_MAX", "")
  if (id == "" || max == "") return(files_in)
  part   <- as.integer(id)
  n_parts <- as.integer(max) + 1
  sel <- files_in[(seq_along(files_in) - 1) %% n_parts == part]
  message(sprintf(">>> Job array: part %d of %d -> %d of %d blocks",
                  part + 1, n_parts, length(sel), length(files_in)))
  sel
}

# --- Raster template of each region (written by script 11) ------------------------
template_file <- function(region) {
  file.path(paste0("Predictors_", region, "_", YEAR),
            paste0("raster_template_", tolower(region), ".tif"))
}

# --- Common files -------------------------------------------------------------------
CACHE_META    <- file.path(DIR_MODELS, "Stacking", "Meta_Features_Cache.rds")   # script 10
KITRAL_LOOKUP <- file.path(DIR_DATA, "kitral_lookup_table.csv")
DAT_MODELING  <- file.path(DIR_DATA, "modeling_matrix.csv")
