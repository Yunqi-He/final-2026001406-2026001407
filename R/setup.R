# Project-local dependencies and macOS OpenMP; never changes ~/.R/Makevars.
if (dir.exists(".local/R-library")) .libPaths(c(normalizePath(".local/R-library"), .libPaths()))
compile_rf <- function() {
  if (Sys.info()[["sysname"]] == "Darwin") {
    candidates <- c(Sys.getenv("OMP_INCLUDE_DIR"), "/opt/anaconda3/include", "/usr/local/include", "/opt/homebrew/opt/libomp/include")
    inc <- candidates[file.exists(file.path(candidates, "omp.h"))][1L]
    libs <- c(file.path(R.home("lib"), "libomp.dylib"), "/opt/homebrew/opt/libomp/lib/libomp.dylib", "/opt/anaconda3/lib/libomp.dylib")
    lib <- libs[file.exists(libs)][1L]
    if (is.na(inc) || is.na(lib)) stop("OpenMP missing: set OMP_INCLUDE_DIR and install libomp; see README.md")
    Sys.setenv(PKG_CPPFLAGS = paste(Sys.getenv("PKG_CPPFLAGS"), paste0('-I"', inc, '"')),
               PKG_LIBS = paste(Sys.getenv("PKG_LIBS"), shQuote(lib)))
  }
  Rcpp::sourceCpp("src/rf_openmp.cpp", cacheDir = ".local/rcpp-cache")
}
