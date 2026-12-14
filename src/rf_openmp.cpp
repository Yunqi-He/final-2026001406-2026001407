// [[Rcpp::plugins(openmp)]]
// [[Rcpp::plugins(cpp17)]]

#include <Rcpp.h>
#include <omp.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <random>
#include <string>
#include <vector>
#ifdef __APPLE__
#include <mach/mach.h>
#include <sys/resource.h>
#endif

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#define PSAPI_VERSION 2
#include <windows.h>
#include <psapi.h>
#endif

using namespace Rcpp;

namespace {

// 紧凑的决策树节点结构（平坦数组存储，缓存友好）
struct Node {
    int feature = -1;       // 分裂特征索引；-1 表示叶节点
    int threshold = -1;     // 直方图分箱阈值：x <= threshold 走左子树
    int left = -1;          // 左子节点下标
    int right = -1;         // 右子节点下标
    double prob = 0.0;      // 叶节点的违约预测概率 P(y = 1)
};

struct Tree {
    std::vector<Node> nodes;
    int max_depth_reached = 0;
    double build_seconds = 0.0;
};

struct SplitResult {
    int feature = -1;
    int threshold = -1;
    double gain = 0.0;
};

// 单节点直方图加权 Gini 分裂（延续 src/histogram_split.cpp 的核心思想，
// 支持内嵌代价敏感正类权重 pos_weight，并在 OpenMP 多线程中安全并行）
SplitResult find_best_split_subset(
    const uint8_t* x_col_major,
    const uint8_t* y,
    int n_total,
    int p,
    const int* idx_begin,
    int n_node,
    int positive,
    int bins,
    int min_leaf,
    double pos_weight,
    const std::vector<int>& candidate_features,
    std::vector<int>& counts,
    std::vector<int>& positives
) {
    SplitResult best;
    const double neg_d = static_cast<double>(n_node - positive);
    const double w_pos = pos_weight * static_cast<double>(positive);
    const double W = w_pos + neg_d;
    const double parent_gini = 2.0 * w_pos * neg_d / (W * W);

    for (int j : candidate_features) {
        std::fill(counts.begin(), counts.end(), 0);
        std::fill(positives.begin(), positives.end(), 0);

        const uint8_t* col = x_col_major + static_cast<size_t>(j) * n_total;
        for (int k = 0; k < n_node; ++k) {
            const int row = idx_begin[k];
            const int b = col[row];
            counts[b] += 1;
            positives[b] += y[row];
        }

        int nl = 0;
        int pl = 0;
        for (int b = 0; b < bins - 1; ++b) {
            nl += counts[b];
            pl += positives[b];
            const int nr = n_node - nl;
            if (nl < min_leaf || nr < min_leaf) continue;
            const int pr = positive - pl;

            const double w_pl = pos_weight * static_cast<double>(pl);
            const double nl_neg = static_cast<double>(nl - pl);
            const double WL = w_pl + nl_neg;

            const double w_pr = pos_weight * static_cast<double>(pr);
            const double nr_neg = static_cast<double>(nr - pr);
            const double WR = w_pr + nr_neg;

            const double weighted_child_gini =
                (2.0 * w_pl * nl_neg / WL +
                 2.0 * w_pr * nr_neg / WR) / W;
            const double gain = parent_gini - weighted_child_gini;

            if (gain > best.gain + 1e-14) {
                best.gain = gain;
                best.feature = j;
                best.threshold = b;
            }
        }
    }
    return best;
}

// 递归构建单棵决策树（原位划分 sample_indices，零额外大数组分配）
void build_node_recursive(
    int node_id,
    int depth,
    int start,
    int end,
    int positive,
    std::vector<int>& indices,
    const uint8_t* x_col_major,
    const uint8_t* y,
    int n_total,
    int p,
    int bins,
    int max_depth,
    int min_leaf,
    int mtry,
    double pos_weight,
    bool weighted_leaf_prob,
    std::mt19937_64& rng,
    std::vector<int>& feat_pool,
    std::vector<int>& cand_feats,
    std::vector<int>& counts,
    std::vector<int>& positives,
    Tree& tree
) {
    const int n_node = end - start;
    if (weighted_leaf_prob) {
        const double wp = pos_weight * static_cast<double>(positive);
        tree.nodes[node_id].prob = wp / (wp + static_cast<double>(n_node - positive));
    } else {
        tree.nodes[node_id].prob = static_cast<double>(positive) / static_cast<double>(n_node);
    }
    if (depth > tree.max_depth_reached) {
        tree.max_depth_reached = depth;
    }

    // 停止条件：达到最大深度、样本过少、或节点已完全纯化
    if (depth >= max_depth || n_node < 2 * min_leaf || positive == 0 || positive == n_node) {
        return;
    }

    // 无放回随机抽取 mtry 个候选特征（部分 Fisher-Yates 洗牌）
    for (int k = 0; k < mtry; ++k) {
        std::uniform_int_distribution<int> dist(k, p - 1);
        int swap_idx = dist(rng);
        std::swap(feat_pool[k], feat_pool[swap_idx]);
        cand_feats[k] = feat_pool[k];
    }

    SplitResult split = find_best_split_subset(
        x_col_major, y, n_total, p,
        indices.data() + start, n_node, positive,
        bins, min_leaf, pos_weight, cand_feats, counts, positives
    );

    if (split.feature < 0 || split.gain <= 1e-14) {
        return;
    }

    // 原位划分样本下标到左/右区间
    const uint8_t* col = x_col_major + static_cast<size_t>(split.feature) * n_total;
    int left_ptr = start;
    int right_ptr = end - 1;
    int left_pos = 0;

    while (left_ptr <= right_ptr) {
        if (col[indices[left_ptr]] <= split.threshold) {
            left_pos += y[indices[left_ptr]];
            left_ptr++;
        } else {
            std::swap(indices[left_ptr], indices[right_ptr]);
            right_ptr--;
        }
    }

    const int mid = left_ptr;
    const int left_n = mid - start;
    const int right_n = end - mid;
    if (left_n < min_leaf || right_n < min_leaf) {
        return;
    }

    const int left_id = static_cast<int>(tree.nodes.size());
    tree.nodes.emplace_back();
    const int right_id = static_cast<int>(tree.nodes.size());
    tree.nodes.emplace_back();

    tree.nodes[node_id].feature = split.feature;
    tree.nodes[node_id].threshold = split.threshold;
    tree.nodes[node_id].left = left_id;
    tree.nodes[node_id].right = right_id;

    build_node_recursive(
        left_id, depth + 1, start, mid, left_pos,
        indices, x_col_major, y, n_total, p, bins, max_depth, min_leaf, mtry,
        pos_weight, weighted_leaf_prob,
        rng, feat_pool, cand_feats, counts, positives, tree
    );
    build_node_recursive(
        right_id, depth + 1, mid, end, positive - left_pos,
        indices, x_col_major, y, n_total, p, bins, max_depth, min_leaf, mtry,
        pos_weight, weighted_leaf_prob,
        rng, feat_pool, cand_feats, counts, positives, tree
    );
}

Tree build_one_tree(
    const uint8_t* x_col_major,
    const uint8_t* y,
    int n_train,
    int p,
    int bins,
    int max_depth,
    int min_leaf,
    int mtry,
    double pos_weight,
    bool weighted_leaf_prob,
    std::mt19937_64& rng
) {
    auto t0 = std::chrono::steady_clock::now();

    // 每棵树独立做 Bootstrap 有放回抽样
    std::vector<int> indices(n_train);
    std::uniform_int_distribution<int> row_dist(0, n_train - 1);
    int total_pos = 0;
    for (int i = 0; i < n_train; ++i) {
        int r = row_dist(rng);
        indices[i] = r;
        total_pos += y[r];
    }

    std::vector<int> feat_pool(p);
    std::iota(feat_pool.begin(), feat_pool.end(), 0);
    std::vector<int> cand_feats(mtry);
    std::vector<int> counts(bins);
    std::vector<int> positives(bins);

    Tree tree;
    tree.nodes.reserve(1024);
    tree.nodes.emplace_back();  // 根节点 id = 0

    build_node_recursive(
        0, 0, 0, n_train, total_pos,
        indices, x_col_major, y, n_train, p, bins, max_depth, min_leaf, mtry,
        pos_weight, weighted_leaf_prob,
        rng, feat_pool, cand_feats, counts, positives, tree
    );

    auto t1 = std::chrono::steady_clock::now();
    tree.build_seconds = std::chrono::duration<double>(t1 - t0).count();
    return tree;
}

inline double predict_tree_sample(
    const Tree& tree,
    const uint8_t* x_test_col_major,
    int n_test,
    int row
) {
    int curr = 0;
    while (tree.nodes[curr].feature >= 0) {
        const Node& nd = tree.nodes[curr];
        uint8_t val = x_test_col_major[static_cast<size_t>(nd.feature) * n_test + row];
        curr = (val <= nd.threshold) ? nd.left : nd.right;
    }
    return tree.nodes[curr].prob;
}

double get_process_rss_mib(bool peak) {
#ifdef __APPLE__
    if (peak) {
        struct rusage usage;
        if (getrusage(RUSAGE_SELF, &usage) == 0) return usage.ru_maxrss / (1024.0 * 1024.0);
    } else {
        mach_task_basic_info_data_t info;
        mach_msg_type_number_t count = MACH_TASK_BASIC_INFO_COUNT;
        if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO,
                      reinterpret_cast<task_info_t>(&info), &count) == KERN_SUCCESS)
            return info.resident_size / (1024.0 * 1024.0);
    }
#endif
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS pmc;
    if (GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc))) {
        SIZE_T bytes = peak ? pmc.PeakWorkingSetSize : pmc.WorkingSetSize;
        return static_cast<double>(bytes) / (1024.0 * 1024.0);
    }
#endif
    return NA_REAL;
}

}  // namespace

// [[Rcpp::export]]
List fit_predict_rf_omp(
    IntegerMatrix x_train,
    IntegerVector y_train,
    IntegerMatrix x_test,
    int n_trees = 500,
    int bins = 32,
    int max_depth = 16,
    int min_leaf = 5,
    int mtry = 5,
    int num_threads = 1,
    std::string schedule_type = "dynamic",
    std::string rng_mode = "per_tree",
    int base_seed = 20261111,
    double pos_weight = 1.0,
    bool weighted_leaf_prob = false
) {
    const int n_train = x_train.nrow();
    const int p = x_train.ncol();
    const int n_test = x_test.nrow();

    if (n_train < 2 || p < 1 || y_train.size() != n_train || x_test.ncol() != p) {
        stop("Invalid matrix dimensions.");
    }
    if (n_trees < 1 || bins < 2 || bins > 255 || max_depth < 1 || min_leaf < 1 || !std::isfinite(pos_weight) || pos_weight <= 0.0) {
        stop("Invalid hyperparameters.");
    }
    if (mtry < 1 || mtry > p) {
        stop("mtry must be between 1 and ncol(x_train).");
    }
    if (num_threads < 1) {
        stop("num_threads must be >= 1.");
    }
    if (schedule_type != "static" && schedule_type != "dynamic") stop("Unknown schedule_type.");
    if (rng_mode != "per_tree" && rng_mode != "thread_order_dependent") stop("Unknown rng_mode.");

    // 在进入 OpenMP 并行区之前，把 R 矩阵复制到紧凑的纯 C++ uint8 数组中（只读共享，线程安全）
    std::vector<uint8_t> x_tr(static_cast<size_t>(n_train) * p);
    for (int j = 0; j < p; ++j) {
        for (int i = 0; i < n_train; ++i) {
            int v = x_train(i, j);
            if (v < 0 || v >= bins) stop("x_train bin out of range.");
            x_tr[static_cast<size_t>(j) * n_train + i] = static_cast<uint8_t>(v);
        }
    }

    std::vector<uint8_t> y_tr(n_train);
    for (int i = 0; i < n_train; ++i) {
        int v = y_train[i];
        if (v != 0 && v != 1) stop("y_train must be binary 0/1.");
        y_tr[i] = static_cast<uint8_t>(v);
    }

    std::vector<uint8_t> x_te(static_cast<size_t>(n_test) * p);
    for (int j = 0; j < p; ++j) {
        for (int i = 0; i < n_test; ++i) {
            int v = x_test(i, j);
            if (v < 0 || v >= bins) stop("x_test bin out of range.");
            x_te[static_cast<size_t>(j) * n_test + i] = static_cast<uint8_t>(v);
        }
    }

    const double rss_before_mib = get_process_rss_mib(false);

#ifdef _WIN32
    // 防止 Windows 11 EcoQoS 在后台终端运行时将单线程进程随机调度到能效核（E-core）
    // 导致 1 线程基准计时出现 3 倍级波动
    SetPriorityClass(GetCurrentProcess(), ABOVE_NORMAL_PRIORITY_CLASS);
#endif

    std::vector<Tree> forest(n_trees);
    std::vector<double> thread_busy_sec(num_threads, 0.0);
    std::vector<int> thread_tree_count(num_threads, 0);

    const bool use_dynamic = (schedule_type == "dynamic");
    const bool per_tree_rng = (rng_mode == "per_tree");

    // ========== 核心阶段 1：单片森林内部并行建树 ==========
    auto fit_t0 = std::chrono::steady_clock::now();

    if (per_tree_rng) {
        // 正面模式：每棵树绑定独立确定性种子 (base_seed + t)
        // 无论线程数、调度策略或执行顺序如何变化，第 t 棵树完全一致
        if (use_dynamic) {
            #pragma omp parallel num_threads(num_threads)
            {
                const int tid = omp_get_thread_num();
                double local_busy = 0.0;
                int local_cnt = 0;

                #pragma omp for schedule(dynamic, 1)
                for (int t = 0; t < n_trees; ++t) {
                    std::mt19937_64 rng(static_cast<uint64_t>(base_seed) + static_cast<uint64_t>(t) * 1000003ULL);
                    forest[t] = build_one_tree(
                        x_tr.data(), y_tr.data(), n_train, p,
                        bins, max_depth, min_leaf, mtry, pos_weight, weighted_leaf_prob, rng
                    );
                    local_busy += forest[t].build_seconds;
                    local_cnt += 1;
                }
                thread_busy_sec[tid] = local_busy;
                thread_tree_count[tid] = local_cnt;
            }
        } else {
            #pragma omp parallel num_threads(num_threads)
            {
                const int tid = omp_get_thread_num();
                double local_busy = 0.0;
                int local_cnt = 0;

                #pragma omp for schedule(static)
                for (int t = 0; t < n_trees; ++t) {
                    std::mt19937_64 rng(static_cast<uint64_t>(base_seed) + static_cast<uint64_t>(t) * 1000003ULL);
                    forest[t] = build_one_tree(
                        x_tr.data(), y_tr.data(), n_train, p,
                        bins, max_depth, min_leaf, mtry, pos_weight, weighted_leaf_prob, rng
                    );
                    local_busy += forest[t].build_seconds;
                    local_cnt += 1;
                }
                thread_busy_sec[tid] = local_busy;
                thread_tree_count[tid] = local_cnt;
            }
        }
    } else {
        // 反面对照模式：不按树绑定种子，而是每个线程按线程号 (base_seed + tid) 维护一条 RNG 流
        // 在 dynamic 调度或线程数变化时，每棵树获得的随机流依赖运行时调度顺序 -> 结果不可复现！
        #pragma omp parallel num_threads(num_threads)
        {
            const int tid = omp_get_thread_num();
            std::mt19937_64 thread_rng(static_cast<uint64_t>(base_seed) + static_cast<uint64_t>(tid) * 1000003ULL);
            double local_busy = 0.0;
            int local_cnt = 0;

            #pragma omp for schedule(dynamic, 1)
            for (int t = 0; t < n_trees; ++t) {
                forest[t] = build_one_tree(
                    x_tr.data(), y_tr.data(), n_train, p,
                    bins, max_depth, min_leaf, mtry, pos_weight, weighted_leaf_prob, thread_rng
                );
                local_busy += forest[t].build_seconds;
                local_cnt += 1;
            }
            thread_busy_sec[tid] = local_busy;
            thread_tree_count[tid] = local_cnt;
        }
    }

    auto fit_t1 = std::chrono::steady_clock::now();
    const double fit_seconds = std::chrono::duration<double>(fit_t1 - fit_t0).count();

    // ========== 核心阶段 2：按样本并行预测（对每个样本按固定 t=0..T-1 累加，消除浮点顺序误差） ==========
    auto pred_t0 = std::chrono::steady_clock::now();
    std::vector<double> probs(n_test, 0.0);

    #pragma omp parallel for schedule(static) num_threads(num_threads)
    for (int block = 0; block < (n_test + 127) / 128; ++block) {
        const int begin = block * 128;
        const int end = std::min(n_test, begin + 128);
        // Tree-major traversal within each sample block improves forest cache locality.
        // Each sample still accumulates trees in exactly t=0,...,T-1 order.
        for (int t = 0; t < n_trees; ++t) {
            for (int i = begin; i < end; ++i)
                probs[i] += predict_tree_sample(forest[t], x_te.data(), n_test, i);
        }
        for (int i = begin; i < end; ++i) probs[i] /= static_cast<double>(n_trees);
    }

    auto pred_t1 = std::chrono::steady_clock::now();
    const double predict_seconds = std::chrono::duration<double>(pred_t1 - pred_t0).count();

    const double rss_after_mib = get_process_rss_mib(false);
    const double rss_peak_mib = get_process_rss_mib(true);

    // 整理每棵树的统计信息（用于分析不同树深/节点数带来的负载不均衡）
    IntegerVector tree_nodes(n_trees);
    IntegerVector tree_depths(n_trees);
    NumericVector tree_build_ms(n_trees);
    for (int t = 0; t < n_trees; ++t) {
        tree_nodes[t] = static_cast<int>(forest[t].nodes.size());
        tree_depths[t] = forest[t].max_depth_reached;
        tree_build_ms[t] = forest[t].build_seconds * 1000.0;
    }

    return List::create(
        Named("probs") = wrap(probs),
        Named("fit_seconds") = fit_seconds,
        Named("predict_seconds") = predict_seconds,
        Named("total_seconds") = fit_seconds + predict_seconds,
        Named("rss_before_mib") = rss_before_mib,
        Named("rss_after_mib") = rss_after_mib,
        Named("rss_peak_mib") = rss_peak_mib,
        Named("thread_busy_sec") = wrap(thread_busy_sec),
        Named("thread_tree_count") = wrap(thread_tree_count),
        Named("tree_nodes") = tree_nodes,
        Named("tree_depths") = tree_depths,
        Named("tree_build_ms") = tree_build_ms,
        Named("omp_max_threads") = omp_get_max_threads()
    );
}
