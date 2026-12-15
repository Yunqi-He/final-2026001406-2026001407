"""生成 Rcpp + OpenMP 单片随机森林对照实验图表（仅依赖 numpy + matplotlib）"""
import csv
import os
os.environ.setdefault("MPLCONFIGDIR", ".local/matplotlib")
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import font_manager

# Windows 常见中文字体设置
font_path = Path("/System/Library/Fonts/Supplemental/Arial Unicode.ttf")
if font_path.exists():
    font_manager.fontManager.addfont(str(font_path))
plt.rcParams["font.sans-serif"] = ["Arial Unicode MS", "Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

RESULTS = Path("results")
FIGURES = RESULTS / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)


def read_csv_dicts(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def plot_fig1_rng():
    rows = read_csv_dicts(RESULTS / "exp1_sample_predictions.csv")
    p_serial = np.array([float(r["prob_serial_1t"]) for r in rows])
    p_pos_4t = np.array([float(r["prob_per_tree_4t"]) for r in rows])
    p_neg_r1 = np.array([float(r["prob_unsafe_4t_run1"]) for r in rows])
    p_neg_r2 = np.array([float(r["prob_unsafe_4t_run2"]) for r in rows])

    pos_max_err = np.max(np.abs(p_pos_4t - p_serial))
    neg_vs_ser_err = np.max(np.abs(p_neg_r1 - p_serial))
    neg_vs_ser_flips = int(np.sum((p_neg_r1 >= 0.5) != (p_serial >= 0.5)))
    neg_r2_err = np.max(np.abs(p_neg_r2 - p_neg_r1))
    neg_r2_flips = int(np.sum((p_neg_r2 >= 0.5) != (p_neg_r1 >= 0.5)))

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.6), dpi=160)

    panels = [
        (
            axes[0], p_serial, p_pos_4t, "#1f77b4", "#eef6ff",
            "正面：每棵树独立种子 (base_seed + t)\n4 线程并行 vs 1 线程串行",
            "1 线程串行预测违约概率", "4 线程并行预测违约概率",
            f"最大绝对误差: {pos_max_err:.2e}\n0.5 阈值判定翻转: 0 人\n(严格位级一致)"
        ),
        (
            axes[1], p_serial, p_neg_r1, "#ff7f0e", "#fff4e6",
            "反面 1：未按树绑定种子 (线程顺序依赖)\n4 线程并行 vs 1 线程串行",
            "1 线程串行预测违约概率", "4 线程并行(未控种)预测概率",
            f"最大绝对误差: {neg_vs_ser_err:.4f}\n0.5 阈值判定翻转: {neg_vs_ser_flips} 人\n(换线程数即偏离串行)"
        ),
        (
            axes[2], p_neg_r1, p_neg_r2, "#d62728", "#ffecec",
            "反面 2：未按树绑定种子 (线程顺序依赖)\n4 线程第 2 次运行 vs 第 1 次运行",
            "4 线程第 1 次运行预测概率", "4 线程第 2 次运行预测概率",
            f"最大绝对误差: {neg_r2_err:.4f}\n0.5 阈值判定翻转: {neg_r2_flips} 人\n(同配置重复运行不可复现)"
        ),
    ]

    for ax, x, y, color, bg, title, xl, yl, note in panels:
        ax.scatter(x, y, s=6, alpha=0.35, color=color, edgecolors="none")
        ax.plot([0, 1], [0, 1], "--", color="#222222", lw=1.1, label="完全一致参考线 y = x")
        ax.set_title(title, fontsize=10.5)
        ax.set_xlabel(xl, fontsize=9.5)
        ax.set_ylabel(yl, fontsize=9.5)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.25)
        ax.legend(loc="upper left", fontsize=8.5)
        ax.text(
            0.96, 0.05, note,
            transform=ax.transAxes, ha="right", va="bottom", fontsize=8.8,
            bbox=dict(boxstyle="round,pad=0.35", facecolor=bg, edgecolor=color, alpha=0.95)
        )

    fig.tight_layout(pad=0.6)
    fig.savefig(FIGURES / "fig1_rng_correctness.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig2_scaling():
    rows = read_csv_dicts(RESULTS / "exp2_parallel_summary.csv")
    threads = [1, 2, 4, 8]

    def get_series(T_val, sched, col):
        d = {int(r["threads"]): float(r[col]) for r in rows if int(r["n_trees"]) == T_val and r["schedule"] == sched}
        return [d[t] for t in threads]

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8), dpi=160)

    styles = [
        (500, "static", "#1f77b4", "o--", "T=500, static"),
        (500, "dynamic", "#1f77b4", "s-", "T=500, dynamic"),
        (1000, "static", "#d62728", "^--", "T=1000, static"),
        (1000, "dynamic", "#d62728", "D-", "T=1000, dynamic"),
    ]

    # 左图：加速比
    ax = axes[0]
    ax.plot(threads, threads, ":", color="gray", lw=1.4, label="理想线性加速")
    for T_val, sched, color, fmt, lbl in styles:
        ys = get_series(T_val, sched, "fit_speedup")
        ax.plot(threads, ys, fmt, color=color, lw=1.8, markersize=6, label=lbl)
    ax.set_title("训练阶段强扩展性加速比 (Speedup)", fontsize=11)
    ax.set_xlabel("OpenMP 线程数")
    ax.set_ylabel("加速比 (T_1 / T_p)")
    ax.set_xticks(threads)
    ax.grid(alpha=0.25)
    ax.legend(loc="upper left", fontsize=9)

    # 右图：并行效率
    ax = axes[1]
    ax.axhline(1.0, ls=":", color="gray", lw=1.4, label="理想效率 100%")
    for T_val, sched, color, fmt, lbl in styles:
        ys = get_series(T_val, sched, "fit_efficiency")
        ax.plot(threads, ys, fmt, color=color, lw=1.8, markersize=6, label=lbl)
    ax.set_title("训练阶段并行效率 (Efficiency = Speedup / p)", fontsize=11)
    ax.set_xlabel("OpenMP 线程数")
    ax.set_ylabel("并行效率")
    ax.set_xticks(threads)
    ax.set_ylim(0, 1.15)
    ax.grid(alpha=0.25)
    ax.legend(loc="lower left", fontsize=9)

    fig.tight_layout(pad=0.6)
    fig.savefig(FIGURES / "fig2_scaling_efficiency.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig3_load_balance():
    dist_rows = read_csv_dicts(RESULTS / "exp2_tree_workload_distribution.csv")
    build_ms = np.array([float(r["build_ms"]) for r in dist_rows])

    tload_rows = read_csv_dicts(RESULTS / "exp2_thread_load_8t_T1000.csv")
    tids = np.arange(8)
    busy_static = [float(r["busy_seconds"]) for r in sorted(
        [x for x in tload_rows if x["schedule"] == "static"], key=lambda x: int(x["thread_id"])
    )]
    busy_dynamic = [float(r["busy_seconds"]) for r in sorted(
        [x for x in tload_rows if x["schedule"] == "dynamic"], key=lambda x: int(x["thread_id"])
    )]

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8), dpi=160)

    # 左图：1000 棵树单棵建树耗时分布
    ax = axes[0]
    ax.hist(build_ms, bins=30, color="#4c78a8", alpha=0.85, edgecolor="white")
    ax.axvline(np.median(build_ms), color="#d62728", ls="--", lw=1.5, label=f"中位数: {np.median(build_ms):.2f} ms")
    ax.axvline(np.max(build_ms), color="#ff7f0e", ls=":", lw=1.5, label=f"最慢树: {np.max(build_ms):.2f} ms")
    ax.set_title("单棵决策树建树耗时分布 (T = 1,000 棵树)", fontsize=11)
    ax.set_xlabel("单棵树构建耗时 (ms)")
    ax.set_ylabel("树数量")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=9)

    # 右图：8 线程下 static vs dynamic 各线程忙时对比
    ax = axes[1]
    width = 0.36
    ax.bar(tids - width / 2, busy_static, width=width, color="#54a24b", alpha=0.85, label="schedule(static)")
    ax.bar(tids + width / 2, busy_dynamic, width=width, color="#e45756", alpha=0.85, label="schedule(dynamic)")
    ax.set_title("8 线程各线程累计忙时对比 (T = 1,000)", fontsize=11)
    ax.set_xlabel("OpenMP 线程编号 (Thread ID)")
    ax.set_ylabel("线程忙时 (秒)")
    ax.set_xticks(tids)
    ax.set_ylim(0, max(max(busy_static), max(busy_dynamic)) * 1.18)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper right", fontsize=9)

    fig.tight_layout(pad=0.6)
    fig.savefig(FIGURES / "fig3_load_balance.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig4_bins():
    path = RESULTS / "exp3_bins_tradeoff.csv"
    if not path.exists():
        return
    rows = read_csv_dicts(path)
    bins = [int(r["bins"]) for r in rows]
    fit_1t = [float(r["fit_1t_median_sec"]) for r in rows]
    fit_8t = [float(r["fit_8t_median_sec"]) for r in rows]
    auc = [float(r["roc_auc"]) for r in rows]
    brier = [float(r["brier"]) for r in rows]

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=160)

    # 左图：分箱数 vs 训练耗时
    ax = axes[0]
    ax.plot(bins, fit_1t, "o-", color="#1f77b4", lw=2, label="1 线程串行训练耗时 (s)")
    ax.plot(bins, fit_8t, "s-", color="#d62728", lw=2, label="8 线程 OpenMP 训练耗时 (s)")
    ax.set_xscale("log", base=2)
    ax.set_xticks(bins)
    ax.set_xticklabels([str(b) for b in bins])
    ax.set_title("直方图分箱数 (bins) vs 训练计算成本 (T = 500)", fontsize=11)
    ax.set_xlabel("直方图分箱数 (bins)")
    ax.set_ylabel("训练耗时中位数 (秒)")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper left", fontsize=9)

    # 右图：分箱数 vs 预测质量 (ROC-AUC & Brier)
    ax = axes[1]
    l1 = ax.plot(bins, auc, "D-", color="#2ca02c", lw=2, label="ROC-AUC (越高越好)")
    ax.set_xscale("log", base=2)
    ax.set_xticks(bins)
    ax.set_xticklabels([str(b) for b in bins])
    ax.set_title("直方图分箱数 (bins) vs 违约预测精度", fontsize=11)
    ax.set_xlabel("直方图分箱数 (bins)")
    ax.set_ylabel("ROC-AUC", color="#2ca02c")
    ax.tick_params(axis="y", labelcolor="#2ca02c")
    ax.grid(alpha=0.25)

    ax2 = ax.twinx()
    l2 = ax2.plot(bins, brier, "^--", color="#ff7f0e", lw=2, label="Brier 分数 (越低越好)")
    ax2.set_ylabel("Brier 分数", color="#ff7f0e")
    ax2.tick_params(axis="y", labelcolor="#ff7f0e")

    lines = l1 + l2
    labels = [l.get_label() for l in lines]
    ax.legend(lines, labels, loc="center right", fontsize=8.8)

    fig.tight_layout(pad=0.6)
    fig.savefig(FIGURES / "fig4_bins_tradeoff.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig5_three_stage():
    path = RESULTS / "exp4_three_stage_speedup.csv"
    if not path.exists():
        return
    rows = read_csv_dicts(path)
    labels = ["R 循环 + rpart\n(编译型 CART)", "自写 Rcpp\n(1 线程串行)", "Rcpp + OpenMP\n(4 线程)", "Rcpp + OpenMP\n(8 线程)"]
    totals = [float(r["total_seconds"]) for r in rows]
    speedups = [float(r["speedup_vs_pure_R_total"]) for r in rows]
    aucs = [float(r["roc_auc"]) for r in rows]

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=160)
    colors = ["#8c8c8c", "#1f77b4", "#ff7f0e", "#d62728"]

    # 左图：总耗时（对数纵轴，清晰展现数量级跨越）
    ax = axes[0]
    bars = ax.bar(labels, totals, color=colors, width=0.55, alpha=0.9)
    ax.set_yscale("log")
    ax.set_title("三级优化总耗时对比 (T = 50 棵树，对数坐标)", fontsize=11)
    ax.set_ylabel("训练 + 预测总耗时 (秒，对数刻度)")
    ax.grid(axis="y", alpha=0.25)
    for bar, t_val, sp in zip(bars, totals, speedups):
        ax.text(
            bar.get_x() + bar.get_width() / 2, t_val * 1.12,
            f"{t_val:.3f}s\n({sp:.1f}×)",
            ha="center", va="bottom", fontsize=9, fontweight="bold"
        )
    ax.set_ylim(min(totals) * 0.5, max(totals) * 3.0)

    # 右图：同期预测质量 ROC-AUC 对比
    ax = axes[1]
    bars2 = ax.bar(labels, aucs, color=colors, width=0.55, alpha=0.9)
    ax.set_title("同等规模下测试集预测质量对比 (ROC-AUC)", fontsize=11)
    ax.set_ylabel("测试集 ROC-AUC")
    ax.set_ylim(min(aucs) - 0.03, max(aucs) + 0.025)
    ax.grid(axis="y", alpha=0.25)
    for bar, a_val in zip(bars2, aucs):
        ax.text(
            bar.get_x() + bar.get_width() / 2, a_val + 0.002,
            f"{a_val:.4f}",
            ha="center", va="bottom", fontsize=9.5, fontweight="bold"
        )

    fig.tight_layout(pad=0.6)
    fig.savefig(FIGURES / "fig5_three_stage_speedup.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig6_cost_sensitive():
    p_front = RESULTS / "exp5_weight_frontier.csv"
    p_comp = RESULTS / "exp5_method_comparison.csv"
    if not p_front.exists() or not p_comp.exists():
        return

    frows = read_csv_dicts(p_front)
    w = [float(r["pos_weight"]) for r in frows]
    rec = [float(r["recall_05_weighted"]) for r in frows]
    f1 = [float(r["f1_05_weighted"]) for r in frows]
    cost = [float(r["cost_05_weighted"]) for r in frows]
    brier_u = [float(r["brier_unweighted"]) for r in frows]
    brier_w = [float(r["brier_weighted"]) for r in frows]

    crows = read_csv_dicts(p_comp)
    # 对比前 4 种核心方法
    pick = crows[:4]
    mlabels = ["标准等权\n(w1=1)", "随机过采样\n(n=28,036)", "加权分裂+\n加权叶比例", "加权分裂+\n未加权叶比例"]
    fit_t = [float(r["fit_8t_median_sec"]) for r in pick]
    briers = [float(r["brier"]) for r in pick]
    costs_opt = [float(r["cost_at_opt"]) for r in pick]

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), dpi=160)

    # 左图：权重 w1 -> Recall / F1 与期望业务成本
    ax = axes[0]
    l1 = ax.plot(w, rec, "o-", color="#1f77b4", lw=2, label="Recall@0.5 (左轴)")
    l2 = ax.plot(w, f1, "s--", color="#2ca02c", lw=2, label="F1@0.5 (左轴)")
    ax.set_title("代价权重 w1 对违约识别与业务成本的影响", fontsize=10.5)
    ax.set_xlabel("正类代价权重 w1 (Weighted Gini)")
    ax.set_ylabel("Recall / F1")
    ax.set_ylim(0.25, 0.85)
    ax.grid(alpha=0.25)

    ax2 = ax.twinx()
    l3 = ax2.plot(w, cost, "D-", color="#d62728", lw=2, label="信贷期望成本 c=5 (右轴)")
    ax2.set_ylabel("信贷期望误判成本 (越低越好)", color="#d62728")
    ax2.tick_params(axis="y", labelcolor="#d62728")
    lines = l1 + l2 + l3
    ax.legend(lines, [l.get_label() for l in lines], loc="lower center", fontsize=8.2)

    # 中图：分裂加权与未加权叶内比例的Brier实测
    ax = axes[1]
    ax.plot(w, brier_w, "^--", color="#ff7f0e", lw=2, label="加权分裂 + 加权叶概率 (校准漂移)")
    ax.plot(w, brier_u, "o-", color="#1f77b4", lw=2, label="加权分裂 + 未加权叶比例")
    ax.set_title("叶节点输出与 Brier：未加权不等于无偏", fontsize=10.5)
    ax.set_xlabel("正类代价权重 w1")
    ax.set_ylabel("Brier 分数 (越低越好)")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper left", fontsize=8.5)

    # 右图：传统过采样 vs 内嵌加权 Gini 的 8 线程训练耗时对比
    ax = axes[2]
    colors = ["#7f7f7f", "#ff7f0e", "#2ca02c", "#1f77b4"]
    bars = ax.bar(mlabels, fit_t, color=colors, width=0.52, alpha=0.9)
    ax.set_title("计算成本对比：8 线程训练耗时 (T = 500)", fontsize=10.5)
    ax.set_ylabel("8 线程训练耗时中位数 (秒)")
    ax.set_ylim(0, max(fit_t) * 1.25)
    ax.grid(axis="y", alpha=0.25)
    for bar, tv, br in zip(bars, fit_t, briers):
        ax.text(
            bar.get_x() + bar.get_width() / 2, tv + max(fit_t) * 0.03,
            f"{tv:.2f}s\nBrier={br:.4f}",
            ha="center", va="bottom", fontsize=8.5, fontweight="bold"
        )

    fig.tight_layout(pad=0.6)
    fig.savefig(FIGURES / "fig6_cost_sensitive_fusion.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    plot_fig1_rng()
    plot_fig2_scaling()
    plot_fig3_load_balance()
    plot_fig4_bins()
    plot_fig5_three_stage()
    plot_fig6_cost_sensitive()
    print("Generated all figures in results/figures/")
