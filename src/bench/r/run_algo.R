# Run one R biclustering method on one matrix (called by src/bench/r_algorithms.py through Rscript).
# Usage: Rscript run_algo.R ALGO data.csv config.json out.json SEED
# data.csv: numeric matrix, no header, rows = genes. out.json: {"biclusters": [{"rows": [...], "cols": [...]}]}
# with 0-based indices. Package defaults throughout; K is used only where the method takes it.
suppressPackageStartupMessages(library(jsonlite))
args <- commandArgs(trailingOnly = TRUE)
algo <- args[1]
x <- as.matrix(read.csv(args[2], header = FALSE))
dimnames(x) <- NULL
cfg <- fromJSON(args[3])
seed <- as.integer(args[5])
set.seed(seed)

# biclust result object -> list of (rows, cols), 1-based
from_biclust <- function(res) {
  n <- res@Number
  if (n == 0) return(list())
  rx <- matrix(res@RowxNumber, nrow = nrow(x))
  nc <- matrix(res@NumberxCol, ncol = ncol(x))
  lapply(seq_len(n), function(k) list(rows = which(rx[, k]), cols = which(nc[k, ])))
}

bics <- switch(algo,
  ISA = {
    suppressPackageStartupMessages(library(isa2))
    res <- isa(x)  # no K: returns every bicluster found from the default random seeds
    lapply(seq_len(ncol(res$rows)),
           function(k) list(rows = which(res$rows[, k] != 0), cols = which(res$columns[, k] != 0)))
  },
  FABIA = {
    suppressPackageStartupMessages(library(fabia))
    res <- fabia(x, p = cfg$K)
    eb <- extractBic(res)
    lapply(seq_len(cfg$K), function(k) list(rows = eb$numn[k, ]$numng, cols = eb$numn[k, ]$numnp))
  },
  BCPlaid = {
    suppressPackageStartupMessages(library(biclust))
    from_biclust(biclust(x, method = BCPlaid(), max.layers = cfg$K, verbose = FALSE))
  },
  UniBic = {
    suppressPackageStartupMessages(library(runibic))
    suppressPackageStartupMessages(library(biclust))
    from_biclust(biclust(x, method = BCUnibic(), nbic = cfg$K))
  },
  stop("unknown algorithm: ", algo)
)

out <- lapply(bics, function(b) list(rows = as.integer(b$rows) - 1L, cols = as.integer(b$cols) - 1L))
tmp <- paste0(args[4], ".tmp")
writeLines(toJSON(list(biclusters = out), auto_unbox = FALSE), tmp)
file.rename(tmp, args[4])
