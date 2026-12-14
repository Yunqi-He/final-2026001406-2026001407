# Same-machine CPU baselines and validation-only tuning. Run from project root.
source("R/setup.R")
source("R/utils.R")
suppressPackageStartupMessages({library(Rcpp); library(ranger); library(randomForest)})
dir.create("results/modern", recursive = TRUE, showWarnings = FALSE)
compile_rf()
d <- load_credit_data()
seeds <- 20261111L + 0:4
threads <- 8L
now <- function() proc.time()[["elapsed"]]
write_rows <- function(x, name) write.csv(do.call(rbind, x), file.path("results/modern", name), row.names = FALSE)
Xeval <- rbind(d$X_val, d$X_test)
b32 <- bin_features_train_test(d$X_train, Xeval, 32L)
custom <- function(seed, th = threads, bins = 32L, depth = 16L, leaf = 5L,
                   weight = 1, weighted = FALSE, trees = 500L, bd = b32) {
  fit_predict_rf_omp(bd$X_train, d$y_train, bd$X_test, n_trees = trees, bins = bins,
    max_depth = depth, min_leaf = leaf, mtry = 5L, num_threads = th,
    base_seed = seed, pos_weight = weight, weighted_leaf_prob = weighted)
}
ranger_fit <- function(seed, th, split = "gini", trees = 500L) ranger::ranger(
  x = d$X_train, y = factor(d$y_train, levels = 0:1), probability = TRUE,
  num.trees = trees, mtry = 5L, min.node.size = 10L, min.bucket = 5L,
  max.depth = 16L, num.threads = th, seed = seed, splitrule = split, oob.error = FALSE)
cost_threshold <- function(y, p) {
  grid <- seq(0, 1, 0.005)
  costs <- vapply(grid, function(t) sum((p >= t) & y == 0L) + 5 * sum((p < t) & y == 1L), numeric(1))
  grid[which.min(costs)] # ties: lowest threshold -> more recall
}
metrics <- function(y, p, threshold) {
  z <- unlist(compute_metrics(y, p, threshold))
  names(z) <- sub("_05$", "", names(z))
  z <- c(z, cost = sum(p >= threshold & y == 0L) + 5 * sum(p < threshold & y == 1L))
  as.list(z)
}
cat("Validation-only tuning: bins/depth/leaf, 200 trees, 2 seeds\n")
# Never pass test rows to the tuning model.
tunes <- list()
grid <- expand.grid(bins = c(16L, 32L, 64L), depth = c(12L, 16L), leaf = c(5L, 15L))
for (i in seq_len(nrow(grid))) {
  g <- grid[i, ]
  bd <- bin_features_train_test(d$X_train, d$X_val, g$bins)
  for (s in seeds[1:2]) {
    r <- custom(s, bins = g$bins, depth = g$depth, leaf = g$leaf, trees = 200L, bd = bd)
    tunes[[length(tunes)+1L]] <- data.frame(g, seed = s, val_ap = compute_ap(d$y_val, r$probs),
                                          fit_seconds = r$fit_seconds)
  }
}
write_rows(tunes, "custom_tuning.csv")
ts <- aggregate(val_ap ~ bins + depth + leaf, do.call(rbind, tunes), mean)
best <- ts[order(-ts$val_ap, ts$bins, ts$depth, ts$leaf), ][1, ]
write.csv(best, "results/modern/custom_selected.csv", row.names = FALSE)
bt <- bin_features_train_test(d$X_train, Xeval, best$bins)
cat("Selected custom setting:\n"); print(best)

cat("Speed benchmark: 500 trees; warmup; 3 randomized rounds\n")
invisible(custom(seeds[1], trees = 20L))
invisible(ranger_fit(seeds[1], 8L, trees = 20L))
cases <- expand.grid(method = c("custom_hist32", "ranger_gini", "ranger_extratrees"), threads = c(1L,4L,8L), stringsAsFactors = FALSE)
cases <- rbind(cases, data.frame(method = "randomForest", threads = 1L))
speed <- list()
for (rep in 1:3) {
  set.seed(4000 + rep)
  for (i in sample(seq_len(nrow(cases)))) {
    c <- cases[i, ]; gc(); t0 <- now()
    if (c$method == "custom_hist32") {
      r <- custom(seeds[1], c$threads)
      fit <- r$fit_seconds; pred <- r$predict_seconds; prob <- r$probs
    } else if (c$method == "randomForest") {
      set.seed(seeds[1]); model <- randomForest::randomForest(x = d$X_train,
        y = factor(d$y_train, levels = 0:1), ntree = 500L, mtry = 5L, nodesize = 5L, maxnodes = 4096L)
      fit <- now()-t0; t1 <- now()
      prob <- predict(model, Xeval, type = "prob")[,"1"]; pred <- now()-t1
    } else {
      model <- ranger_fit(seeds[1], c$threads, if (c$method == "ranger_gini") "gini" else "extratrees")
      fit <- now()-t0; t1 <- now()
      prob <- predict(model, Xeval, num.threads = c$threads)$predictions[,"1"]; pred <- now()-t1
    }
    speed[[length(speed)+1L]] <- data.frame(c, rep = rep, fit_seconds = fit, predict_seconds = pred,
      total_seconds = fit+pred, val_ap = compute_ap(d$y_val, prob[1:6000]),
      test_ap = compute_ap(d$y_test, prob[6001:12000]))
    write_rows(speed, "speed_r_raw.csv")
    cat(sprintf("  %d %s %dt fit=%.3f pred=%.3f\n", rep, c$method, c$threads, fit, pred))
  }
}

cat("Five-seed predictive comparison (same 18k/6k/6k split)\n")
rows <- list(); preds <- list()
methods <- c("custom_hist32", "custom_tuned", "custom_weighted_leaf3", "custom_split_weight3", "ranger_gini", "ranger_hellinger", "ranger_extratrees")
for (s in seeds) {
  set.seed(s); order_m <- sample(methods)
  for (method in order_m) {
    t0 <- now()
    if (startsWith(method, "custom")) {
      r <- switch(method, custom_hist32 = custom(s),
        custom_tuned = custom(s, bins = best$bins, depth = best$depth, leaf = best$leaf, bd = bt),
        custom_weighted_leaf3 = custom(s, weight = 3, weighted = TRUE),
        custom_split_weight3 = custom(s, weight = 3))
      prob <- r$probs; ft <- r$fit_seconds; pt <- r$predict_seconds
    } else {
      split <- switch(method, ranger_gini = "gini", ranger_hellinger = "hellinger", ranger_extratrees = "extratrees")
      model <- ranger_fit(s, 8L, split); ft <- now()-t0; t1 <- now()
      prob <- predict(model, Xeval, num.threads = 8L)$predictions[,"1"]; pt <- now()-t1
    }
    pv <- prob[1:6000]; pe <- prob[6001:12000]
    th <- cost_threshold(d$y_val, pv)
    a <- metrics(d$y_val, pv, th); names(a) <- paste0("val_", names(a))
    b <- metrics(d$y_test, pe, th); names(b) <- paste0("test_", names(b))
    c <- metrics(d$y_test, pe, 0.5); names(c) <- paste0("fixed_", names(c))
    rows[[length(rows)+1L]] <- as.data.frame(c(list(method = method, seed = s, threads = 8,
      n_trees = 500, train_rows = 18000, fit_seconds = ft, predict_seconds = pt,
      resample_seconds = 0, threshold = th), a, b, c))
    preds[[length(preds)+1L]] <- data.frame(method = method, seed = s, partition = rep(c("validation","test"),each=6000),
      row_in_partition = rep(0:5999,2), y = c(d$y_val,d$y_test), probability = prob)
    write_rows(rows, "quality_r_raw.csv")
    cat(sprintf("  %s seed=%d valAP=%.4f testAP=%.4f\n", method, s, a$val_ap, b$test_ap))
  }
}
write_rows(preds, "predictions_r.csv")
capture.output(sessionInfo(), file = "results/modern/R_sessionInfo.txt")
cat("R modern benchmark complete\n")
