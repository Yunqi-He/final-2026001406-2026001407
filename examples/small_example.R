# Runnable synthetic example: 400 training rows, 100 prediction rows, 40 trees.
# Run from the project root: Rscript examples/small_example.R
source("R/setup.R")
source("R/utils.R")
compile_rf()
set.seed(42)
X <- matrix(rnorm(500L * 6L), ncol = 6L)
y <- as.integer(X[, 1] + 0.6 * X[, 2] + rnorm(500, sd = 0.5) > 0.8)
bd <- bin_features_train_test(X[1:400, ], X[401:500, ], bins = 16L)
fit <- function(threads) fit_predict_rf_omp(bd$X_train, y[1:400], bd$X_test,
    n_trees = 40L, bins = 16L, max_depth = 8L, min_leaf = 5L, mtry = 2L,
    num_threads = threads, base_seed = 42L)
serial <- fit(1L)
parallel <- fit(4L)
stopifnot(max(abs(serial$probs - parallel$probs)) < 1e-15)
cat("PASS: synthetic example, serial/4-thread max probability difference = 0\n")
cat(sprintf("ROC-AUC = %.4f; AP = %.4f; Brier = %.4f\n",
    compute_roc_auc(y[401:500], serial$probs), compute_ap(y[401:500], serial$probs),
    mean((y[401:500] - serial$probs)^2)))
print(head(data.frame(y = y[401:500], probability = serial$probs)))
