# 小规模正确性验证脚本（对照 final-2026.md 实验与验证要求）
source("R/setup.R")
suppressPackageStartupMessages(library(Rcpp))
source("R/utils.R")

compile_rf()

raw_data <- load_credit_data("data/processed")
# 取前 2000 条训练、500 条测试做快速验证
binned <- bin_features_train_test(raw_data$X_train[1:2000, , drop = FALSE],
                                  raw_data$X_test[1:500, , drop = FALSE], bins = 32L)

r1 <- fit_predict_rf_omp(binned$X_train, raw_data$y_train[1:2000], binned$X_test,
                         n_trees = 60L, bins = 32L, max_depth = 12L, min_leaf = 5L,
                         mtry = 5L, num_threads = 1L, schedule_type = "static",
                         rng_mode = "per_tree", base_seed = 42L)

r4_static <- fit_predict_rf_omp(binned$X_train, raw_data$y_train[1:2000], binned$X_test,
                                n_trees = 60L, bins = 32L, max_depth = 12L, min_leaf = 5L,
                                mtry = 5L, num_threads = 4L, schedule_type = "static",
                                rng_mode = "per_tree", base_seed = 42L)

r4_dynamic <- fit_predict_rf_omp(binned$X_train, raw_data$y_train[1:2000], binned$X_test,
                                 n_trees = 60L, bins = 32L, max_depth = 12L, min_leaf = 5L,
                                 mtry = 5L, num_threads = 4L, schedule_type = "dynamic",
                                 rng_mode = "per_tree", base_seed = 42L)

err_static  <- max(abs(r1$probs - r4_static$probs))
err_dynamic <- max(abs(r1$probs - r4_dynamic$probs))

stopifnot(all(r1$probs >= 0 & r1$probs <= 1))
stopifnot(err_static < 1e-15)
stopifnot(err_dynamic < 1e-15)

cat(sprintf("PASS: serial vs 4t-static max_abs_diff  = %.3e\n", err_static))
cat(sprintf("PASS: serial vs 4t-dynamic max_abs_diff = %.3e\n", err_dynamic))
cat(sprintf("PASS: small-scale ROC-AUC = %.4f\n", compute_roc_auc(raw_data$y_test[1:500], r1$probs)))
stopifnot(compute_ap(c(1L, 0L), c(0.5, 0.5)) == 0.5)
stopifnot(isTRUE(all.equal(compute_ap(c(1L, 0L, 1L), c(0.9, 0.9, 0.1)), 7 / 12)))
stopifnot(inherits(try(fit_predict_rf_omp(binned$X_train, raw_data$y_train[1:2000], binned$X_test,
                                       rng_mode = "typo"), silent = TRUE), "try-error"))
cat("PASS: tied-score AP and input validation\n")

# Independent brute-force R reference for the early single-node kernel.
Rcpp::sourceCpp("src/histogram_split.cpp", cacheDir = ".local/rcpp-cache")
reference_split <- function(x, y, bins, min_leaf) {
  n <- length(y); parent <- 2 * mean(y) * (1 - mean(y))
  best <- c(-1, -1, 0)
  for (j in seq_len(ncol(x))) for (cut in 0:(bins - 2L)) {
    left <- x[, j] <= cut; nl <- sum(left); nr <- n - nl
    if (nl < min_leaf || nr < min_leaf) next
    pl <- mean(y[left]); pr <- mean(y[!left])
    gain <- parent - (nl * 2 * pl * (1 - pl) + nr * 2 * pr * (1 - pr)) / n
    if (gain > best[3] + 1e-14) best <- c(j - 1L, cut, gain)
  }
  best
}
for (seed in 1:5) {
  set.seed(seed)
  xt <- matrix(sample.int(8L, 300L, replace = TRUE) - 1L, ncol = 3L)
  yt <- as.integer(xt[, 1] > 3L | (xt[, 2] == 2L))
  got <- split_rcpp(xt, yt, bins = 8L, min_leaf = 5L)
  expected <- reference_split(xt, yt, 8L, 5L)
  stopifnot(all(got[1:2] == expected[1:2]), abs(got[3] - expected[3]) <= 1e-12)
}
for (label in 0:1) {
  constant <- fit_predict_rf_omp(binned$X_train, rep(label, 2000L), binned$X_test,
      n_trees = 20L, num_threads = 4L, base_seed = 42L)
  stopifnot(all(constant$probs == label))
}
cat("PASS: node split matches independent R reference (5 seeds, tolerance 1e-12)\n")
cat("PASS: all-zero/all-one labels produce exact constant probabilities\n")
