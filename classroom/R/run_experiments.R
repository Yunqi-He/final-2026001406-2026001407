# ==============================================================================
# Rcpp + OpenMP 单片随机森林内部并行对照实验
# 实验一：串行 vs 并行的正确性与随机数机制（正面独立树种子 vs 反面线程顺序依赖）
# 实验二：单片森林内部的并行效率与负载均衡（1/2/4/8 线程，static vs dynamic）
# ==============================================================================

suppressPackageStartupMessages(library(Rcpp))
source("R/utils.R")

dir.create("results", showWarnings = FALSE, recursive = TRUE)
dir.create("results/figures", showWarnings = FALSE, recursive = TRUE)

cat("[1/5] Compiling src/rf_openmp.cpp with OpenMP...\n")
compile_t0 <- proc.time()[["elapsed"]]
Rcpp::sourceCpp("src/rf_openmp.cpp")
compile_sec <- proc.time()[["elapsed"]] - compile_t0
cat(sprintf("      Compiled successfully in %.2f s\n", compile_sec))

cat("[2/5] Loading UCI Credit Card Default dataset & quantile binning (bins=32)...\n")
raw_data <- load_credit_data("../data/processed")
bins <- 32L
binned <- bin_features_train_test(raw_data$X_train, raw_data$X_test, bins = bins)
X_tr <- binned$X_train
y_tr <- raw_data$y_train
X_te <- binned$X_test
y_te <- raw_data$y_test

cat(sprintf(
  "      Train: %d rows x %d cols (default rate %.2f%%) | Test: %d rows (default rate %.2f%%)\n",
  nrow(X_tr), ncol(X_tr), 100 * mean(y_tr), nrow(X_te), 100 * mean(y_te)
))

# 统一超参数（与原项目保持可比口径）
max_depth <- 16L
min_leaf  <- 5L
mtry      <- as.integer(floor(sqrt(ncol(X_tr))))  # floor(sqrt(29)) = 5
base_seed <- 20261111L

# 预热（不计入正式计时）
cat("[3/5] Warmup run (20 trees)...\n")
invisible(fit_predict_rf_omp(
  X_tr, y_tr, X_te,
  n_trees = 20L, bins = bins, max_depth = max_depth,
  min_leaf = min_leaf, mtry = mtry, num_threads = 4L,
  schedule_type = "dynamic", rng_mode = "per_tree", base_seed = base_seed
))

# ==============================================================================
# 实验一：串行 vs 并行的正确性与随机数机制对照（T = 500 棵树）
# ==============================================================================
cat("[4/5] Running Experiment 1: Serial vs Parallel Correctness & RNG Control (T = 500)...\n")
T_exp1 <- 500L

# 基准：串行 1 线程（per_tree 独立种子）
res_serial <- fit_predict_rf_omp(
  X_tr, y_tr, X_te,
  n_trees = T_exp1, bins = bins, max_depth = max_depth,
  min_leaf = min_leaf, mtry = mtry, num_threads = 1L,
  schedule_type = "static", rng_mode = "per_tree", base_seed = base_seed
)
p_serial <- res_serial$probs
m_serial <- compute_metrics(y_te, p_serial)

exp1_rows <- list()
add_exp1_row <- function(label, rng_mode, schedule_type, threads, run_id, res_obj, ref_probs, ref_label) {
  probs <- res_obj$probs
  m <- compute_metrics(y_te, probs)
  diff_vec <- abs(probs - ref_probs)
  flips_05 <- sum((probs >= 0.5) != (ref_probs >= 0.5))
  data.frame(
    case_label = label,
    rng_mode = rng_mode,
    schedule = schedule_type,
    threads = threads,
    run_id = run_id,
    compared_to = ref_label,
    max_abs_diff = max(diff_vec),
    mean_abs_diff = mean(diff_vec),
    decision_flips_at_05 = flips_05,
    roc_auc = m$roc_auc,
    ap = m$ap,
    brier = m$brier,
    recall_05 = m$recall_05,
    f1_05 = m$f1_05,
    fit_seconds = res_obj$fit_seconds,
    stringsAsFactors = FALSE
  )
}

exp1_rows[[length(exp1_rows) + 1L]] <- add_exp1_row(
  "serial_1t_per_tree", "per_tree", "static", 1L, 1L, res_serial, p_serial, "serial_1t"
)

# 正面对照：每棵树独立种子，2/4/8 线程 x static/dynamic
for (th in c(2L, 4L, 8L)) {
  for (sched in c("static", "dynamic")) {
    r <- fit_predict_rf_omp(
      X_tr, y_tr, X_te,
      n_trees = T_exp1, bins = bins, max_depth = max_depth,
      min_leaf = min_leaf, mtry = mtry, num_threads = th,
      schedule_type = sched, rng_mode = "per_tree", base_seed = base_seed
    )
    exp1_rows[[length(exp1_rows) + 1L]] <- add_exp1_row(
      sprintf("parallel_%dt_%s_per_tree", th, sched),
      "per_tree", sched, th, 1L, r, p_serial, "serial_1t"
    )
    if (th == 4L && sched == "dynamic") {
      p_pos_4t <- r$probs
    }
  }
}

# 反面对照：不按树绑定种子，仅按线程号初始化 RNG + dynamic 调度
neg_runs <- list()
for (th in c(4L, 8L)) {
  r1 <- fit_predict_rf_omp(
    X_tr, y_tr, X_te,
    n_trees = T_exp1, bins = bins, max_depth = max_depth,
    min_leaf = min_leaf, mtry = mtry, num_threads = th,
    schedule_type = "dynamic", rng_mode = "thread_order_dependent", base_seed = base_seed
  )
  r2 <- fit_predict_rf_omp(
    X_tr, y_tr, X_te,
    n_trees = T_exp1, bins = bins, max_depth = max_depth,
    min_leaf = min_leaf, mtry = mtry, num_threads = th,
    schedule_type = "dynamic", rng_mode = "thread_order_dependent", base_seed = base_seed
  )
  # 与串行基准对比
  exp1_rows[[length(exp1_rows) + 1L]] <- add_exp1_row(
    sprintf("unsafe_%dt_run1_vs_serial", th),
    "thread_order_dependent", "dynamic", th, 1L, r1, p_serial, "serial_1t"
  )
  # 同配置两次重复运行自对比（检验不可复现性）
  exp1_rows[[length(exp1_rows) + 1L]] <- add_exp1_row(
    sprintf("unsafe_%dt_run2_vs_run1", th),
    "thread_order_dependent", "dynamic", th, 2L, r2, r1$probs, sprintf("unsafe_%dt_run1", th)
  )
  if (th == 4L) {
    p_neg_4t_r1 <- r1$probs
    p_neg_4t_r2 <- r2$probs
  }
}

exp1_df <- do.call(rbind, exp1_rows)
write.csv(exp1_df, "results/exp1_rng_correctness.csv", row.names = FALSE)

# 保存逐样本概率对照（用于绘图展示）
sample_compare_df <- data.frame(
  sample_id = seq_along(p_serial),
  y_true = y_te,
  prob_serial_1t = p_serial,
  prob_per_tree_4t = p_pos_4t,
  prob_unsafe_4t_run1 = p_neg_4t_r1,
  prob_unsafe_4t_run2 = p_neg_4t_r2
)
write.csv(sample_compare_df, "results/exp1_sample_predictions.csv", row.names = FALSE)

cat("      Experiment 1 done. Saved results/exp1_rng_correctness.csv\n")

# ==============================================================================
# 实验二：单片森林内部的并行效率与负载均衡（T = 500 & 1000, 1/2/4/8 线程, static vs dynamic）
# ==============================================================================
cat("[5/5] Running Experiment 2: Parallel Efficiency & Load Balancing (static vs dynamic)...\n")

tree_counts <- c(500L, 1000L)
thread_list <- c(1L, 2L, 4L, 8L)
schedules   <- c("static", "dynamic")
n_repeats   <- 5L

raw_rows <- list()
thread_detail_rows <- list()
saved_tree_dist <- FALSE

for (T_cur in tree_counts) {
  for (rep_i in seq_len(n_repeats)) {
    for (th in thread_list) {
      for (sched in schedules) {
        res <- fit_predict_rf_omp(
          X_tr, y_tr, X_te,
          n_trees = T_cur, bins = bins, max_depth = max_depth,
          min_leaf = min_leaf, mtry = mtry, num_threads = th,
          schedule_type = sched, rng_mode = "per_tree", base_seed = base_seed
        )

        tb <- res$thread_busy_sec
        imbalance_ratio <- if (min(tb) > 0) max(tb) / min(tb) else NA_real_
        tail_wait_sec   <- max(tb) - mean(tb)

        raw_rows[[length(raw_rows) + 1L]] <- data.frame(
          n_trees = T_cur,
          schedule = sched,
          threads = th,
          repeat_id = rep_i,
          fit_seconds = res$fit_seconds,
          predict_seconds = res$predict_seconds,
          total_seconds = res$total_seconds,
          rss_before_mib = res$rss_before_mib,
          rss_after_mib = res$rss_after_mib,
          rss_peak_mib = res$rss_peak_mib,
          max_thread_busy_sec = max(tb),
          min_thread_busy_sec = min(tb),
          mean_thread_busy_sec = mean(tb),
          imbalance_ratio = imbalance_ratio,
          tail_wait_sec = tail_wait_sec,
          stringsAsFactors = FALSE
        )

        # 保存最后一次重复的各线程负载明细（T=1000, threads=8）用于负载均衡图
        if (T_cur == 1000L && th == 8L && rep_i == n_repeats) {
          for (tid in seq_len(th)) {
            thread_detail_rows[[length(thread_detail_rows) + 1L]] <- data.frame(
              n_trees = T_cur,
              schedule = sched,
              threads = th,
              thread_id = tid - 1L,
              trees_built = res$thread_tree_count[tid],
              busy_seconds = res$thread_busy_sec[tid],
              stringsAsFactors = FALSE
            )
          }
        }

        # 保存一次 T=1000 串行的单棵树规模与耗时分布，展示为何天然存在负载不均
        if (!saved_tree_dist && T_cur == 1000L && th == 1L && sched == "static" && rep_i == 1L) {
          tree_dist_df <- data.frame(
            tree_id = seq_len(T_cur),
            nodes = res$tree_nodes,
            max_depth = res$tree_depths,
            build_ms = res$tree_build_ms
          )
          write.csv(tree_dist_df, "results/exp2_tree_workload_distribution.csv", row.names = FALSE)
          saved_tree_dist <- TRUE
        }
      }
    }
    cat(sprintf("      Finished T=%4d | repeat %d/%d\n", T_cur, rep_i, n_repeats))
  }
}

exp2_raw <- do.call(rbind, raw_rows)
write.csv(exp2_raw, "results/exp2_parallel_raw.csv", row.names = FALSE)

thread_detail_df <- do.call(rbind, thread_detail_rows)
write.csv(thread_detail_df, "results/exp2_thread_load_8t_T1000.csv", row.names = FALSE)

# 汇总中位数、均值、标准差、加速比、并行效率
summary_rows <- list()
for (T_cur in tree_counts) {
  # 以同 T 下 static 1 线程的 fit_seconds 中位数作为统一串行基准
  base_rows <- exp2_raw[exp2_raw$n_trees == T_cur & exp2_raw$schedule == "static" & exp2_raw$threads == 1L, ]
  t1_fit_med   <- median(base_rows$fit_seconds)
  t1_total_med <- median(base_rows$total_seconds)

  for (sched in schedules) {
    for (th in thread_list) {
      sub <- exp2_raw[exp2_raw$n_trees == T_cur & exp2_raw$schedule == sched & exp2_raw$threads == th, ]
      fit_med   <- median(sub$fit_seconds)
      total_med <- median(sub$total_seconds)
      fit_speedup   <- t1_fit_med / fit_med
      total_speedup <- t1_total_med / total_med

      summary_rows[[length(summary_rows) + 1L]] <- data.frame(
        n_trees = T_cur,
        schedule = sched,
        threads = th,
        fit_median_sec = fit_med,
        fit_mean_sec = mean(sub$fit_seconds),
        fit_sd_sec = sd(sub$fit_seconds),
        predict_median_sec = median(sub$predict_seconds),
        total_median_sec = total_med,
        fit_speedup = fit_speedup,
        fit_efficiency = fit_speedup / th,
        total_speedup = total_speedup,
        total_efficiency = total_speedup / th,
        rss_after_median_mib = median(sub$rss_after_mib),
        rss_peak_max_mib = max(sub$rss_peak_mib),
        imbalance_ratio_median = median(sub$imbalance_ratio),
        tail_wait_median_sec = median(sub$tail_wait_sec),
        stringsAsFactors = FALSE
      )
    }
  }
}

exp2_summary <- do.call(rbind, summary_rows)
write.csv(exp2_summary, "results/exp2_parallel_summary.csv", row.names = FALSE)

cat("All experiments completed successfully!\n")
