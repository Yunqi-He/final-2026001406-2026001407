# ==============================================================================
# 补充实验三：直方图分箱数 bins 对近似精度与计算成本的权衡（bins = 8/16/32/64/128）
# 补充实验四：R循环调用编译型rpart Bagging -> Rcpp串行 -> Rcpp+OpenMP（模型不完全相同）
# ==============================================================================

source("R/setup.R")
suppressPackageStartupMessages({
  library(Rcpp)
  library(rpart)
})
source("R/utils.R")

dir.create("results", showWarnings = FALSE, recursive = TRUE)
dir.create("results/figures", showWarnings = FALSE, recursive = TRUE)

cat("[1/3] Compiling src/rf_openmp.cpp...\n")
compile_rf()

raw_data <- load_credit_data("data/processed")
X_tr_raw <- raw_data$X_train
y_tr     <- raw_data$y_train
X_te_raw <- raw_data$X_test
y_te     <- raw_data$y_test

max_depth <- 16L
min_leaf  <- 5L
mtry      <- as.integer(floor(sqrt(ncol(X_tr_raw))))
base_seed <- 20261111L

# 预热
b32 <- bin_features_train_test(X_tr_raw, X_te_raw, bins = 32L)
invisible(fit_predict_rf_omp(
  b32$X_train, y_tr, b32$X_test,
  n_trees = 20L, bins = 32L, max_depth = max_depth,
  min_leaf = min_leaf, mtry = mtry, num_threads = 8L,
  schedule_type = "dynamic", rng_mode = "per_tree", base_seed = base_seed
))

# ==============================================================================
# 实验三：直方图分箱数 bins 权衡（T = 500 棵树，8 线程 dynamic，重复 3 次取中位数）
# ==============================================================================
cat("[2/3] Running Experiment 3: Histogram bins tradeoff (8, 16, 32, 64, 128)...\n")
bins_list <- c(8L, 16L, 32L, 64L, 128L)
exp3_rows <- list()
bin_times <- list()

for (b in bins_list) {
  bin_t0 <- proc.time()[["elapsed"]]
  bd <- bin_features_train_test(X_tr_raw, X_te_raw, bins = b)
  bin_sec <- proc.time()[["elapsed"]] - bin_t0

  fit_1t <- numeric(3)
  fit_8t <- numeric(3)
  pred_8t <- numeric(3)
  probs_cur <- NULL

  for (r in 1:3) {
    res1 <- fit_predict_rf_omp(
      bd$X_train, y_tr, bd$X_test,
      n_trees = 500L, bins = b, max_depth = max_depth,
      min_leaf = min_leaf, mtry = mtry, num_threads = 1L,
      schedule_type = "static", rng_mode = "per_tree", base_seed = base_seed
    )
    res8 <- fit_predict_rf_omp(
      bd$X_train, y_tr, bd$X_test,
      n_trees = 500L, bins = b, max_depth = max_depth,
      min_leaf = min_leaf, mtry = mtry, num_threads = 8L,
      schedule_type = "dynamic", rng_mode = "per_tree", base_seed = base_seed
    )
    fit_1t[r]  <- res1$fit_seconds
    fit_8t[r]  <- res8$fit_seconds
    pred_8t[r] <- res8$predict_seconds
    if (r == 1L) probs_cur <- res8$probs
  }

  bin_times[[as.character(b)]] <- data.frame(bins=b, trial=1:3, seed=base_seed,
      fit_1t=fit_1t, fit_8t=fit_8t, predict_8t=pred_8t)
  m <- compute_metrics(y_te, probs_cur)
  exp3_rows[[length(exp3_rows) + 1L]] <- data.frame(
    bins = b,
    binning_seconds = bin_sec,
    fit_1t_median_sec = median(fit_1t),
    fit_8t_median_sec = median(fit_8t),
    pred_8t_median_sec = median(pred_8t),
    speedup_8t = median(fit_1t) / median(fit_8t),
    roc_auc = m$roc_auc,
    ap = m$ap,
    brier = m$brier,
    recall_05 = m$recall_05,
    f1_05 = m$f1_05,
    stringsAsFactors = FALSE
  )
  cat(sprintf(
    "      bins=%3d | fit_1t=%.3fs | fit_8t=%.3fs | AUC=%.4f | AP=%.4f | Brier=%.4f\n",
    b, median(fit_1t), median(fit_8t), m$roc_auc, m$ap, m$brier
  ))
}

exp3_df <- do.call(rbind, exp3_rows)
write.csv(do.call(rbind, bin_times), "results/exp3_bins_raw.csv", row.names=FALSE)
write.csv(exp3_df, "results/exp3_bins_tradeoff.csv", row.names = FALSE)

# ==============================================================================
# 实验四：三级加速基准对比（T = 50 棵树，全量 18,000 训练 / 6,000 测试）
#   Stage 1: R循环 + 编译型rpart决策树（Bootstrap Bagging，cp=0.0005）
#   Stage 2: 自写 Rcpp 直方图随机森林（1 线程串行）
#   Stage 3: 自写 Rcpp + OpenMP（4 线程 / 8 线程 dynamic）
# ==============================================================================
cat("[3/3] Running Experiment 4: Three-stage speedup benchmark (T = 50 trees)...\n")
T_bench <- 50L

# 构造 data.frame 给 rpart 使用
df_tr <- as.data.frame(X_tr_raw)
df_tr$target <- factor(y_tr, levels = c(0L, 1L))
df_te <- as.data.frame(X_te_raw)

ctrl <- rpart.control(cp = 0.0005, minbucket = min_leaf, minsplit = 2L * min_leaf, maxdepth = max_depth, xval = 0L)

# Warm-up and repeated timings use the same bootstrap seed.
rpart_once <- function(T_bench) {
set.seed(base_seed)
r_probs_sum <- numeric(nrow(df_te))
r_fit_t0 <- proc.time()[["elapsed"]]
r_pred_sec <- 0.0
for (t in seq_len(T_bench)) {
  idx <- sample.int(nrow(df_tr), size = nrow(df_tr), replace = TRUE)
  fit_tree <- rpart(target ~ ., data = df_tr[idx, , drop = FALSE], method = "class", control = ctrl)
  pt0 <- proc.time()[["elapsed"]]
  p_tree <- predict(fit_tree, newdata = df_te, type = "prob")[, "1"]
  r_pred_sec <- r_pred_sec + (proc.time()[["elapsed"]] - pt0)
  r_probs_sum <- r_probs_sum + p_tree
}
r_total_sec <- proc.time()[["elapsed"]] - r_fit_t0
r_fit_sec   <- r_total_sec - r_pred_sec
r_probs     <- r_probs_sum / T_bench
  list(fit=r_fit_sec, pred=r_pred_sec, total=r_total_sec, probs=r_probs)
}
invisible(rpart_once(2L))
runs <- replicate(5L, rpart_once(T_bench), simplify=FALSE)
trials <- list(rpart=data.frame(engine="rpart",threads=1L,trial=1:5,seed=base_seed,
  fit=vapply(runs, function(x) x$fit, numeric(1)),
  pred=vapply(runs, function(x) x$pred, numeric(1)),
  total=vapply(runs, function(x) x$total, numeric(1))))
r_fit_sec <- median(trials$rpart$fit)
r_pred_sec <- median(trials$rpart$pred)
r_total_sec <- median(trials$rpart$total)
r_probs <- runs[[1]]$probs
m_rpart     <- compute_metrics(y_te, r_probs)

# Stage 2 & 3: 自写 Rcpp (1t, 4t, 8t) 重复 5 次取中位数
bench_rcpp <- function(th, sched) {
  ft <- numeric(5); pt <- numeric(5); tt <- numeric(5)
  pr <- NULL
  for (r in 1:5) {
    res <- fit_predict_rf_omp(
      b32$X_train, y_tr, b32$X_test,
      n_trees = T_bench, bins = 32L, max_depth = max_depth,
      min_leaf = min_leaf, mtry = mtry, num_threads = th,
      schedule_type = sched, rng_mode = "per_tree", base_seed = base_seed
    )
    ft[r] <- res$fit_seconds
    pt[r] <- res$predict_seconds
    tt[r] <- res$total_seconds
    if (r == 1L) pr <- res$probs
  }
  trials[[paste0("cpp", th)]] <<- data.frame(engine="Rcpp",threads=th,trial=1:5,
      seed=base_seed,fit=ft,pred=pt,total=tt)
  list(fit = median(ft), pred = median(pt), total = median(tt), metrics = compute_metrics(y_te, pr))
}

rcpp_1t <- bench_rcpp(1L, "static")
rcpp_4t <- bench_rcpp(4L, "dynamic")
rcpp_8t <- bench_rcpp(8L, "dynamic")

exp4_df <- data.frame(
  stage = c(
    "1. R loop + compiled rpart Bagging (1t)",
    "2. Custom Rcpp Serial (1t)",
    "3. Custom Rcpp + OpenMP (4t dynamic)",
    "4. Custom Rcpp + OpenMP (8t dynamic)"
  ),
  threads = c(1L, 1L, 4L, 8L),
  n_trees = rep(T_bench, 4),
  fit_seconds = c(r_fit_sec, rcpp_1t$fit, rcpp_4t$fit, rcpp_8t$fit),
  predict_seconds = c(r_pred_sec, rcpp_1t$pred, rcpp_4t$pred, rcpp_8t$pred),
  total_seconds = c(r_total_sec, rcpp_1t$total, rcpp_4t$total, rcpp_8t$total),
  speedup_vs_pure_R_fit = r_fit_sec / c(r_fit_sec, rcpp_1t$fit, rcpp_4t$fit, rcpp_8t$fit),
  speedup_vs_pure_R_total = r_total_sec / c(r_total_sec, rcpp_1t$total, rcpp_4t$total, rcpp_8t$total),
  roc_auc = c(m_rpart$roc_auc, rcpp_1t$metrics$roc_auc, rcpp_4t$metrics$roc_auc, rcpp_8t$metrics$roc_auc),
  ap = c(m_rpart$ap, rcpp_1t$metrics$ap, rcpp_4t$metrics$ap, rcpp_8t$metrics$ap),
  brier = c(m_rpart$brier, rcpp_1t$metrics$brier, rcpp_4t$metrics$brier, rcpp_8t$metrics$brier),
  stringsAsFactors = FALSE
)

write.csv(do.call(rbind,trials), "results/exp4_stages_raw.csv",row.names=FALSE)
write.csv(exp4_df, "results/exp4_three_stage_speedup.csv", row.names = FALSE)
print(exp4_df)
cat("Supplementary experiments 3 & 4 completed successfully!\n")
