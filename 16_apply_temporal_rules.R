# ==============================================================================
# Annual KITRAL fuel mapping - Script 16
# Temporal consistency rules (Table S4) applied to the 2019-2026 series of
# Meta-ET maps. Writes Maps_Rules_<year>/MetaET_<Region>_<year>.tif.
#
# Default settings are those of the published maps (Section 2.7.2):
#   runs compared by summed margin (AGG = "sum"), w_2021 = 1000 (fixed anchor), TAU = 0
#
# Modes (environment variable KITRAL_MODE):
#   check     : checks probabilities and maps and reports the number of tasks. Writes nothing.
#   chunk     : processes the chunks (all of them, or one per task in a Slurm job array).
#   mosaic    : merges the chunks by region and year and writes the corrected maps
#               (without BN02; Araucaria is added afterwards with script 17).
# ==============================================================================
suppressPackageStartupMessages({ library(data.table); library(terra); library(parallel) })

# ---------------- SETTINGS ----------------
DIR_RES   <- Sys.getenv("KITRAL_RESULTS", Sys.getenv("KITRAL_BASE", "."))
DIR_CODE   <- Sys.getenv("KITRAL_CODE",     ".")
DIR_TMP   <- Sys.getenv("KITRAL_TMP", file.path(DIR_RES, "rules_tmp"))
MODE      <- Sys.getenv("KITRAL_MODE", "check")
N_THREADS   <- as.integer(Sys.getenv("SLURM_CPUS_PER_TASK", "1"))
if (.Platform$OS.type == "windows") N_THREADS <- 1L   # mclapply runs on one core on Windows
YEARS     <- 2019:2026
REGIONS  <- c("Biobio", "Maule", "Nuble")
W2021     <- as.numeric(Sys.getenv("KITRAL_W2021", "1000"))  # weight of 2021
TAU       <- as.numeric(Sys.getenv("KITRAL_TAU", "0"))  # 2021 is an anchor only if its margin >= TAU (0 = always)
AGG       <- Sys.getenv("KITRAL_AGG", "sum")  # run that gives way in a conflict: sum / mean = lowest margin; len = shortest
MARGIN_END <- 0.5  # minimum margin to accept a change in 2019 or 2026

# Modelled classes (matrix order) and their map code (grid_value)
C   <- c(paste0("PCH", 1:5), "MT01","MT02","MT03","MT04","MT06","MT07","MT08",
         "BN03","BN04","BN05", sprintf("PL%02d", 1:11), "DX01","DX02","SV01","SV02","SV03")
COD <- setNames(c(1:9, 11:13, 16:34), C)
ix  <- function(x) match(x, C)

DIST    <- ix(c("DX01","DX02","SV03"))
NOVEG   <- ix(c("DX01","DX02","SV01","SV02","SV03"))
SV03    <- ix("SV03")
REGROWTH <- ix(c("PCH1","PCH2","PCH3","PCH4","MT01","MT02","MT03","MT04","MT06","MT07","MT08","BN05"))
PL10    <- ix("PL10")

# 31x31 transition matrix (I, P, G, X, S)
m  <- fread(file.path(DIR_CODE, "transition_matrix_31x31.csv"))
TM <- as.matrix(m[, -1]); rownames(TM) <- m[[1]]
stopifnot(identical(rownames(TM), C), identical(colnames(TM), C))
dimnames(TM) <- NULL

# ---------------- INPUT FILES ----------------
dir_probs <- function(reg, a) {
  nm <- sprintf("Probs_MetaET_%s_%d", reg, a)
  cand <- c(file.path(DIR_RES, nm), file.path(DIR_RES, sprintf("Maps_MetaET_%d", a), nm))
  cand <- cand[dir.exists(cand)]
  if (length(cand)) cand[1] else NA_character_
}
find_map <- function(reg, a, final = FALSE) {
  nm <- if (final) sprintf("KITRAL_%s_%d.tif", reg, a)
        else          sprintf("MetaET_%s_%d.tif", reg, a)
  d <- file.path(DIR_RES, sprintf(if (final) "Maps_Final_%d" else "Maps_MetaET_%d", a))
  f <- list.files(d[dir.exists(d)], pattern = paste0("^", nm, "$"), recursive = TRUE, full.names = TRUE)
  if (length(f)) f[1] else NA_character_
}
tasks <- rbindlist(lapply(REGIONS, function(reg) {
  d <- dir_probs(reg, 2021)
  if (is.na(d)) return(NULL)
  ids <- sort(sub("_probs_meta\\.csv$", "", list.files(d, pattern = "_probs_meta\\.csv$")))
  data.table(region = reg, id = ids)
}))

# ================================ CHECK =======================================
if (MODE == "check") {
  tab <- CJ(region = REGIONS, year = YEARS)
  tab[, n_chunks_probs := mapply(function(r, a) { d <- dir_probs(r, a)
        if (is.na(d)) 0L else length(list.files(d, pattern = "_probs_meta\\.csv$")) }, region, year)]
  tab[, map_uncorrected := !is.na(mapply(find_map, region, year, MoreArgs = list(final = FALSE)))]
  tab[, map_final := !is.na(mapply(find_map, region, year, MoreArgs = list(final = TRUE)))]
  print(tab, nrows = 100)
  cat("\nTasks (region x chunk):", nrow(tasks), "  -> use --array=0-", nrow(tasks) - 1, "\n", sep = "")
  quit(save = "no")
}

# ============================ RULE LOGIC ======================================
nA <- length(YEARS)

# Is the change between run j and run j+1 accepted?
accept_change <- function(lab, r, st, j, mg) {
  a <- r$values[j]; b <- r$values[j + 1]; la <- r$lengths[j]; lb <- r$lengths[j + 1]
  k <- length(r$values)
  t <- TM[a, b]
  if (a %in% DIST) {
    prev <- lab[seq_len(st[j + 1] - 1)]
    pv <- prev[!(prev %in% NOVEG)]
    if (length(pv)) {
      # regrowth: return to the class before the disturbance
      if (b == pv[length(pv)] && (b %in% REGROWTH || (b == PL10 && a == SV03))) t <- "I"
    } else if (a == SV03 && t %in% c("I", "G")) {
      t <- "P"   # SV03 with no earlier vegetation in the series: persistence required
    }
  }
  if (t == "X") return(FALSE)
  ok_origin <- (t != "G") || la >= 2
  ok <- switch(t, I = TRUE, P = lb >= 2, G = la >= 2 && lb >= 2, FALSE)
  # Series ends: P and G cannot be confirmed -> margin required; I accepted as in other years
  if (t != "I" && j + 1 == k && lb == 1) ok <- ok_origin && mg[nA] > MARGIN_END   # change in the last year
  if (t != "I" && j == 1 && la == 1)     ok <- ok && mg[1] > MARGIN_END           # change in the first year
  ok
}
is_valid <- function(lab, mg) {
  r <- rle(lab); k <- length(r$values); if (k == 1) return(TRUE)
  st <- cumsum(r$lengths) - r$lengths + 1
  all(vapply(seq_len(k - 1), function(j) accept_change(lab, r, st, j, mg), logical(1)))
}

correct_series <- function(s, mg, Pi) {
  w <- ifelse(YEARS == 2021 & mg[YEARS == 2021] >= TAU, W2021, 1)   # 2021 anchor (conditional on its margin)
  lab <- s
  for (it in 1:30) {                       # 1) merge runs with rejected changes
    r <- rle(lab); k <- length(r$values); if (k == 1) break
    st <- cumsum(r$lengths) - r$lengths + 1; en <- cumsum(r$lengths)
    acc <- vapply(seq_len(k - 1), function(j) accept_change(lab, r, st, j, mg), logical(1))
    if (all(acc)) break
    cand <- sort(unique(c(which(!acc), which(!acc) + 1)))
    sc <- vapply(cand, function(q) { y <- st[q]:en[q]; sum(w[y] * Pi[y, r$values[q]]) }, numeric(1))
    is_end <- cand %in% c(1, k)
    if (AGG == "len") {
      q <- cand[order(r$lengths[cand], is_end, sc)[1]]          # shortest run
    } else {
      conf <- vapply(cand, function(q) { y <- st[q]:en[q]; v <- w[y] * mg[y]
                                         if (AGG == "mean") mean(v) else sum(v) }, numeric(1))
      q <- cand[order(conf, r$lengths[cand])[1]]                 # least confident run (margin)
    }
    y <- st[q]:en[q]
    nb <- c(if (q > 1) r$values[q - 1], if (q < k) r$values[q + 1])
    lab[y] <- nb[which.max(vapply(nb, function(cl) sum(w[y] * Pi[y, cl]), numeric(1)))]
  }
  r <- rle(lab); st <- cumsum(r$lengths) - r$lengths + 1; en <- cumsum(r$lengths)
  for (q in seq_along(r$values)) {         # 2) weighted mode per run
    y <- st[q]:en[q]
    best <- which.max(colSums(w[y] * Pi[y, , drop = FALSE]))
    if (best != r$values[q]) { tmp <- lab; tmp[y] <- best; if (is_valid(tmp, mg)) lab <- tmp }
  }
  lab
}

# ================================= CHUNK ======================================
if (MODE == "chunk") {
  # With a Slurm job array each task processes one chunk; otherwise all chunks are processed in turn
  id_array <- Sys.getenv("SLURM_ARRAY_TASK_ID", "")
  sel <- if (id_array == "") seq_len(nrow(tasks)) else as.integer(id_array) + 1
  for (i in sel) {
    reg <- tasks$region[i]; id <- tasks$id[i]
    message(">>> Task ", i, "/", nrow(tasks), ": ", reg, " ", id)
    pcols <- paste0("META_", C)

    dts <- lapply(YEARS, function(a) {
      f <- file.path(dir_probs(reg, a), paste0(id, "_probs_meta.csv"))
      if (!file.exists(f)) { message("   [!] Missing ", a); return(NULL) }
      d <- fread(f); setnames(d, 1:2, c("x", "y"))
      stopifnot(all(pcols %in% names(d)))
      d[, c("x", "y", pcols), with = FALSE]
    })
    xy <- unique(rbindlist(lapply(dts, function(d) if (!is.null(d)) d[, .(x, y)])))
    n <- nrow(xy)
    Pl <- lapply(dts, function(d) {
      if (is.null(d)) return(matrix(NA_real_, n, length(C)))
      as.matrix(d[xy, on = .(x, y), ..pcols])
    })
    rm(dts); gc()

    CL <- sapply(Pl, function(P) max.col(P, ties.method = "first"))     # n x 8 (class indices)
    MG <- sapply(Pl, function(P) {
      cl <- max.col(P, ties.method = "first"); p1 <- P[cbind(seq_len(n), cl)]
      P[cbind(seq_len(n), cl)] <- -Inf; p1 - do.call(pmax, as.data.frame(P))
    })
    complete_px <- rowSums(is.na(CL)) == 0
    changes_px   <- complete_px & rowSums(CL != CL[, 1], na.rm = TRUE) > 0
    idx <- which(changes_px)
    message("   Pixels: ", n, " | complete: ", sum(complete_px), " | with changes: ", length(idx))

    res <- mclapply(split(idx, cut(seq_along(idx), max(1, N_THREADS), labels = FALSE)), function(ii) {
      t(vapply(ii, function(p) {
        Pi <- t(vapply(Pl, function(P) P[p, ], numeric(length(C))))
        correct_series(CL[p, ], MG[p, ], Pi)
      }, integer(nA)))
    }, mc.cores = N_THREADS)
    CLn <- CL
    if (length(idx)) CLn[idx, ] <- do.call(rbind, res)

    # One tif per year + number of corrected pixels
    crs_ref <- crs(rast(find_map(reg, 2021)))
    rs <- res(rast(find_map(reg, 2021)))[1]
    e <- ext(min(xy$x) - rs / 2, max(xy$x) + rs / 2, min(xy$y) - rs / 2, max(xy$y) + rs / 2)
    stats <- data.table(region = reg, id = id, year = YEARS, n_pix = colSums(!is.na(CL)),
                        n_corrected = colSums(CLn != CL, na.rm = TRUE))
    for (k in seq_len(nA)) {
      r <- rast(e, resolution = rs, crs = crs_ref)
      v <- rep(NA_integer_, ncell(r)); cel <- cellFromXY(r, as.matrix(xy[, .(x, y)]))
      v[cel] <- unname(COD[CLn[, k]]); values(r) <- v
      d <- file.path(DIR_TMP, reg, YEARS[k]); dir.create(d, recursive = TRUE, showWarnings = FALSE)
      writeRaster(r, file.path(d, paste0(id, ".tif")), overwrite = TRUE, datatype = "INT2U")
    }
    d <- file.path(DIR_TMP, "stats"); dir.create(d, recursive = TRUE, showWarnings = FALSE)
    fwrite(stats, file.path(d, paste0(reg, "_", id, ".csv")))
    message(">>> [OK] ", reg, " ", id)
  }
}

# ================================ MOSAIC ======================================
if (MODE == "mosaic") {
  for (a in YEARS) {
    dout <- file.path(DIR_RES, sprintf("Maps_Rules_%d", a))
    dir.create(dout, showWarnings = FALSE)
    for (reg in REGIONS) {
      f <- list.files(file.path(DIR_TMP, reg, a), pattern = "\\.tif$", full.names = TRUE)
      if (!length(f)) { message("   [!] No chunks: ", reg, " ", a); next }
      fv <- tempfile(fileext = ".vrt"); vrt(f, filename = fv, overwrite = TRUE); r <- trim(rast(fv))
      names(r) <- "grid_value"
      fo <- file.path(dout, sprintf("MetaET_%s_%d.tif", reg, a))
      writeRaster(r, fo, overwrite = TRUE, datatype = "INT2U")
      message(">>> [OK] ", fo)
    }
  }
  st <- rbindlist(lapply(list.files(file.path(DIR_TMP, "stats"), full.names = TRUE), fread))
  res_st <- st[, .(n_pix = sum(n_pix), n_corrected = sum(n_corrected)), by = .(region, year)]
  res_st[, pct_corrected := round(100 * n_corrected / n_pix, 2)]
  fwrite(res_st, file.path(DIR_RES, "temporal_rules_summary.csv"))
  print(res_st)
}
