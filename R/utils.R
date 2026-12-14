# 数据加载、训练集分箱预处理与违约预测评价指标（零外部包依赖）

load_credit_data <- function(data_dir = "data/processed") {
  df <- read.csv(file.path(data_dir, "dataset.csv"), check.names = FALSE)
  splits <- read.csv(file.path(data_dir, "splits.csv"), stringsAsFactors = FALSE)
  stopifnot(nrow(splits) == nrow(df), !anyDuplicated(splits$row_id),
            identical(sort(splits$row_id), seq_len(nrow(df)) - 1L),
            all(splits$partition %in% c("train", "validation", "test")),
            all(df$target %in% c(0L, 1L)), !anyNA(df))

  train_idx <- splits$row_id[splits$partition == "train"] + 1L
  val_idx   <- splits$row_id[splits$partition == "validation"] + 1L
  test_idx  <- splits$row_id[splits$partition == "test"] + 1L

  feature_cols <- setdiff(names(df), "target")
  X_all <- as.matrix(df[, feature_cols, drop = FALSE])
  y_all <- as.integer(df$target)

  list(
    X_train = X_all[train_idx, , drop = FALSE],
    y_train = y_all[train_idx],
    X_val   = X_all[val_idx, , drop = FALSE],
    y_val   = y_all[val_idx],
    X_test  = X_all[test_idx, , drop = FALSE],
    y_test  = y_all[test_idx],
    feature_names = feature_cols
  )
}

# 仅在训练集上计算分位数切分点，再映射到训练/测试集（严格防数据泄漏）
bin_features_train_test <- function(X_train, X_test, bins = 32L) {
  n_tr <- nrow(X_train)
  n_te <- nrow(X_test)
  p <- ncol(X_train)

  X_tr_bin <- matrix(0L, nrow = n_tr, ncol = p)
  X_te_bin <- matrix(0L, nrow = n_te, ncol = p)

  probs <- seq(0, 1, length.out = bins + 1L)[-c(1L, bins + 1L)]

  for (j in seq_len(p)) {
    col_tr <- X_train[, j]
    col_te <- X_test[, j]
    uniq_vals <- sort(unique(col_tr))

    if (length(uniq_vals) <= 1L) {
      X_tr_bin[, j] <- 0L
      X_te_bin[, j] <- 0L
    } else if (length(uniq_vals) <= bins) {
      # 离散或少量取值特征：直接按中点切分
      cuts <- (uniq_vals[-length(uniq_vals)] + uniq_vals[-1L]) / 2
      X_tr_bin[, j] <- as.integer(findInterval(col_tr, cuts))
      X_te_bin[, j] <- as.integer(findInterval(col_te, cuts))
    } else {
      cuts <- unique(as.numeric(quantile(col_tr, probs = probs, names = FALSE, type = 7)))
      X_tr_bin[, j] <- as.integer(findInterval(col_tr, cuts))
      X_te_bin[, j] <- as.integer(findInterval(col_te, cuts))
    }
  }

  # 确保所有箱号都在 [0, bins - 1]
  X_tr_bin[X_tr_bin >= bins] <- bins - 1L
  X_te_bin[X_te_bin >= bins] <- bins - 1L

  list(X_train = X_tr_bin, X_test = X_te_bin)
}

# ROC-AUC（精确秩和法 / Mann-Whitney U，处理并列值）
compute_roc_auc <- function(y_true, y_prob) {
  pos <- y_true == 1L
  n_pos <- sum(pos)
  n_neg <- length(y_true) - n_pos
  if (n_pos == 0L || n_neg == 0L) return(NA_real_)
  ranks <- rank(y_prob, ties.method = "average")
  (sum(ranks[pos]) - n_pos * (n_pos + 1) / 2) / (as.numeric(n_pos) * as.numeric(n_neg))
}

# Non-interpolated Average Precision, with ties grouped (same as sklearn).
# AP is not the trapezoidal area under the PR curve.
compute_ap <- function(y_true, y_prob) {
  n_pos <- sum(y_true == 1L)
  if (n_pos == 0L) return(NA_real_)
  ord <- order(y_prob, decreasing = TRUE)
  y_ord <- y_true[ord]
  tp <- cumsum(y_ord == 1L)
  ends <- which(!duplicated(y_prob[ord], fromLast = TRUE))
  sum(diff(c(0, tp[ends])) * (tp[ends] / ends)) / n_pos
}

# Brier 分数、固定阈值 0.5 的 Recall / Precision / F1
compute_metrics <- function(y_true, y_prob, threshold = 0.5) {
  pred <- as.integer(y_prob >= threshold)
  tp <- sum(pred == 1L & y_true == 1L)
  fp <- sum(pred == 1L & y_true == 0L)
  fn <- sum(pred == 0L & y_true == 1L)

  prec <- if ((tp + fp) > 0L) tp / (tp + fp) else 0.0
  rec  <- if ((tp + fn) > 0L) tp / (tp + fn) else 0.0
  f1   <- if ((prec + rec) > 0) 2 * prec * rec / (prec + rec) else 0.0

  list(
    roc_auc = compute_roc_auc(y_true, y_prob),
    ap = compute_ap(y_true, y_prob),
    brier = mean((y_prob - y_true)^2),
    precision_05 = prec,
    recall_05 = rec,
    f1_05 = f1
  )
}
