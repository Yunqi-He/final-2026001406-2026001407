# ==============================================================================
# 实验五（算法改进与并行计算融合实验）：
#   内嵌代价敏感加权 Gini（Weighted Gini） vs 传统过采样（Oversampling） vs 标准等权森林
#   同时量化：违约预测质量（AUC/AP/Recall/F1/Brier/信贷期望成本） + 计算代价（耗时/内存）
#   以及：OpenMP 8 线程如何将多权重帕累托前沿搜索从串行几十秒压缩至数秒
# ==============================================================================

suppressPackageStartupMessages(library(Rcpp))
source("R/utils.R")

dir.create("results", showWarnings = FALSE, recursive = TRUE)
dir.create("results/figures", showWarnings = FALSE, recursive = TRUE)

cat("[1/4] Compiling updated src/rf_openmp.cpp (with Weighted Gini)...\n")
Rcpp::sourceCpp("src/rf_openmp.cpp")

raw_data <- load_credit_data("../data/processed")
bins <- 32L
# 严格仅在训练集上拟合分位数切分点，映射到 train / val / test
binned_tr_te  <- bin_features_train_test(raw_data$X_train, raw_data$X_test, bins = bins)
binned_tr_val <- bin_features_train_test(raw_data$X_train, raw_data$X_val,  bins = bins)

X_tr  <- binned_tr_te$X_train
y_tr  <- raw_data$y_train
X_val <- binned_tr_val$X_test
y_val <- raw_data$y_val
X_te  <- binned_tr_te$X_test
y_te  <- raw_data$y_test

T_trees   <- 500L
max_depth <- 16L
min_leaf  <- 5L
mtry      <- as.integer(floor(sqrt(ncol(X_tr))))
base_seed <- 20261111L

# 信贷业务期望误判成本（漏判 1 个违约客户损失 c=5，误拒 1 个正常客户成本 1）
cost_fn <- 5.0
cost_fp <- 1.0

eval_cost_at_threshold <- function(y_true, y_prob, thr) {
  pred <- as.integer(y_prob >= thr)
  fn <- sum(pred == 0L & y_true == 1L)
  fp <- sum(pred == 1L & y_true == 0L)
  cost_fn * fn + cost_fp * fp
}

# 在验证集上寻找最优业务成本阈值（防止测试集泄漏）
find_best_cost_threshold <- function(y_val, p_val) {
  thrs <- seq(0.05, 0.85, by = 0.01)
  costs <- vapply(thrs, function(th) eval_cost_at_threshold(y_val, p_val, th), numeric(1))
  thrs[which.min(costs)]
}

# 充分预热（1 次完整 500 棵树 8 线程运行，确保笔记本 CPU 稳定进入睿频状态）
invisible(fit_predict_rf_omp(
  X_tr, y_tr, X_te, n_trees = T_trees, bins = bins, max_depth = max_depth,
  min_leaf = min_leaf, mtry = mtry, num_threads = 8L,
  schedule_type = "dynamic", rng_mode = "per_tree", base_seed = base_seed,
  pos_weight = 1.0, weighted_leaf_prob = FALSE
))

# ------------------------------------------------------------------------------
# A. 方法对比：等权 vs 过采样(1:1) vs 代价敏感加权 Gini（解耦无偏叶概率 vs 加权叶概率）
#    采用 3 轮交替运行，保证所有方法处于完全相同的 CPU 频率与温度状态
# ------------------------------------------------------------------------------
cat("[2/4] Comparing Standard RF vs Oversampling vs Weighted Gini (interleaved 3 rounds)...\n")

# 构造传统 1:1 过采样训练集（样本从 18,000 膨胀至 ~28,036 行）
set.seed(base_seed)
pos_idx <- which(y_tr == 1L)
neg_idx <- which(y_tr == 0L)
over_pos_idx <- sample(pos_idx, size = length(neg_idx), replace = TRUE)
over_idx <- c(neg_idx, over_pos_idx)
X_tr_over <- X_tr[over_idx, , drop = FALSE]
y_tr_over <- y_tr[over_idx]

methods_spec <- list(
  list(name = "1. Standard RF (w1=1.0)",                  X = X_tr,      y = y_tr,      w1 = 1.0, wl = FALSE),
  list(name = "2. Oversampling 1:1 (n=28,036)",          X = X_tr_over, y = y_tr_over, w1 = 1.0, wl = FALSE),
  list(name = "3. Weighted Gini + Weighted Leaf (w1=3)", X = X_tr,      y = y_tr,      w1 = 3.0, wl = TRUE),
  list(name = "4. Weighted Gini + Unbiased Leaf (w1=3)", X = X_tr,      y = y_tr,      w1 = 3.0, wl = FALSE),
  list(name = "5. Weighted Gini + Unbiased Leaf (w1=3.5)", X = X_tr,    y = y_tr,      w1 = 3.5, wl = FALSE)
)

n_m <- length(methods_spec)
fit_mat <- matrix(0.0, nrow = n_m, ncol = 3L)
rss_mat <- matrix(0.0, nrow = n_m, ncol = 3L)
p_te_list <- vector("list", n_m)

for (r in 1:3) {
  for (i in seq_len(n_m)) {
    sp <- methods_spec[[i]]
    res_te <- fit_predict_rf_omp(
      sp$X, sp$y, X_te,
      n_trees = T_trees, bins = bins, max_depth = max_depth,
      min_leaf = min_leaf, mtry = mtry, num_threads = 8L,
      schedule_type = "dynamic", rng_mode = "per_tree", base_seed = base_seed,
      pos_weight = sp$w1, weighted_leaf_prob = sp$wl
    )
    fit_mat[i, r] <- res_te$fit_seconds
    rss_mat[i, r] <- res_te$rss_after_mib
    if (r == 1L) p_te_list[[i]] <- res_te$probs
  }
}

comp_rows <- vector("list", n_m)
for (i in seq_len(n_m)) {
  sp <- methods_spec[[i]]
  res_val <- fit_predict_rf_omp(
    sp$X, sp$y, X_val,
    n_trees = T_trees, bins = bins, max_depth = max_depth,
    min_leaf = min_leaf, mtry = mtry, num_threads = 8L,
    schedule_type = "dynamic", rng_mode = "per_tree", base_seed = base_seed,
    pos_weight = sp$w1, weighted_leaf_prob = sp$wl
  )
  p_te  <- p_te_list[[i]]
  p_val <- res_val$probs

  m05 <- compute_metrics(y_te, p_te, threshold = 0.5)
  cost_05 <- eval_cost_at_threshold(y_te, p_te, 0.5)

  best_thr <- find_best_cost_threshold(y_val, p_val)
  m_opt <- compute_metrics(y_te, p_te, threshold = best_thr)
  cost_opt <- eval_cost_at_threshold(y_te, p_te, best_thr)

  comp_rows[[i]] <- data.frame(
    method = sp$name,
    train_rows = nrow(sp$X),
    pos_weight = sp$w1,
    weighted_leaf = sp$wl,
    fit_8t_median_sec = median(fit_mat[i, ]),
    rss_mib = median(rss_mat[i, ]),
    roc_auc = m05$roc_auc,
    ap = m05$ap,
    brier = m05$brier,
    recall_05 = m05$recall_05,
    f1_05 = m05$f1_05,
    cost_at_05 = cost_05,
    val_opt_thr = best_thr,
    recall_opt = m_opt$recall_05,
    f1_opt = m_opt$f1_05,
    cost_at_opt = cost_opt,
    stringsAsFactors = FALSE
  )
}
comp_df <- do.call(rbind, comp_rows)
write.csv(comp_df, "results/exp5_method_comparison.csv", row.names = FALSE)
print(comp_df[, c("method", "train_rows", "fit_8t_median_sec", "roc_auc", "brier", "recall_05", "f1_05", "cost_at_05", "cost_at_opt")])

# ------------------------------------------------------------------------------
# B. 融合点：串行 vs 8 线程并行扫描 8 组代价权重帕累托前沿 (w1 = 1.0 .. 5.0)
# ------------------------------------------------------------------------------
cat("[3/4] Running Pareto frontier scan (8 weights: 1.0 to 5.0) in Serial vs 8-Thread OpenMP...\n")
weights_grid <- c(1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0)
frontier_rows <- list()

t_serial_total <- 0.0
t_par8_total   <- 0.0

for (w1 in weights_grid) {
  r1 <- fit_predict_rf_omp(
    X_tr, y_tr, X_te,
    n_trees = T_trees, bins = bins, max_depth = max_depth,
    min_leaf = min_leaf, mtry = mtry, num_threads = 1L,
    schedule_type = "static", rng_mode = "per_tree", base_seed = base_seed,
    pos_weight = w1, weighted_leaf_prob = TRUE
  )
  r8 <- fit_predict_rf_omp(
    X_tr, y_tr, X_te,
    n_trees = T_trees, bins = bins, max_depth = max_depth,
    min_leaf = min_leaf, mtry = mtry, num_threads = 8L,
    schedule_type = "dynamic", rng_mode = "per_tree", base_seed = base_seed,
    pos_weight = w1, weighted_leaf_prob = TRUE
  )
  r8_unbiased <- fit_predict_rf_omp(
    X_tr, y_tr, X_te,
    n_trees = T_trees, bins = bins, max_depth = max_depth,
    min_leaf = min_leaf, mtry = mtry, num_threads = 8L,
    schedule_type = "dynamic", rng_mode = "per_tree", base_seed = base_seed,
    pos_weight = w1, weighted_leaf_prob = FALSE
  )

  max_err <- max(abs(r1$probs - r8$probs))
  stopifnot(max_err < 1e-15)

  m_w <- compute_metrics(y_te, r8$probs, threshold = 0.5)
  m_u <- compute_metrics(y_te, r8_unbiased$probs, threshold = 0.5)
  cost_w <- eval_cost_at_threshold(y_te, r8$probs, 0.5)

  t_serial_total <- t_serial_total + r1$total_seconds
  t_par8_total   <- t_par8_total   + r8$total_seconds

  frontier_rows[[length(frontier_rows) + 1L]] <- data.frame(
    pos_weight = w1,
    serial_1t_sec = r1$total_seconds,
    parallel_8t_sec = r8$total_seconds,
    max_abs_diff_1t_vs_8t = max_err,
    roc_auc_unbiased = m_u$roc_auc,
    brier_unbiased = m_u$brier,
    brier_weighted = m_w$brier,
    recall_05_weighted = m_w$recall_05,
    precision_05_weighted = m_w$precision_05,
    f1_05_weighted = m_w$f1_05,
    cost_05_weighted = cost_w,
    stringsAsFactors = FALSE
  )
}

frontier_df <- do.call(rbind, frontier_rows)
write.csv(frontier_df, "results/exp5_weight_frontier.csv", row.names = FALSE)

cat(sprintf(
  "[4/4] Frontier scan (8 weights x 500 trees): Serial = %.2f s | 8-Thread OpenMP = %.2f s (Speedup = %.2fx)\n",
  t_serial_total, t_par8_total, t_serial_total / t_par8_total
))
cat("Experiment 5 completed successfully!\n")
