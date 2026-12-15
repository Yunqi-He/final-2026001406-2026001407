# 面向不平衡信用违约预测的随机森林高效实现与并行优化

数据科学中的计算机技能 · 期末项目

[实验报告（8 页）](report.pdf) · [课堂展示（15 页）](slides.pdf) · [macOS 实验记录](results/macOS/) · [Windows 实验记录](results/Windows/)

| 提交信息 | 内容 |
|---|---|
| GitHub 仓库 | [Yunqi-He/final-2026001406-2026001407](https://github.com/Yunqi-He/final-2026001406-2026001407) |
| 实验代码 commit ID | [`cec448bdd7a98184574818f77304d06751bdd9e0`](https://github.com/Yunqi-He/final-2026001406-2026001407/commit/951d5fe44f382017ac6e29984a0d4498044a7f76) |

报告中各项结果对应的脚本和数据文件见[实验记录索引](#从报告定位实验记录)。

## 研究背景与问题提出

信用卡违约预测中，漏判违约客户和误拒正常客户的损失往往不同。在 UCI 信用卡数据集中，违约客户占 22.12%。如果用随机过采样将两类样本补到相同数量，训练集就会从 18,000 条扩至 28,036 条。随机森林每训练一棵树，都要从扩充后的训练集中抽样，并在各节点反复扫描样本、比较候选切分点。训练数百棵树时，这些额外开销会逐棵累积。

我们用 Rcpp 和 OpenMP 实现了直方图随机森林，研究以下两个问题。

1. **如何在保持训练规模的条件下处理类别不平衡？** 在计算 Gini 不纯度时提高违约样本的权重，与随机过采样、平衡随机森林等方法比较，考察风险排序、概率预测和误判成本。
2. **如何减少建树耗时并保证并行结果可复现？** 用直方图减少每个节点需要检查的候选切分点，用 OpenMP 将不同的树分配给多个线程。将随机种子绑定到树，核对线程数和调度方式变化前后的逐样本预测。

## 主要实验结果

**计算效率。** 在 Apple M5 上，训练 500 棵树的中位耗时由静态单线程的 1.211 秒降至动态 8 线程的 0.219 秒，[同机加速 5.52 倍](results/macOS/exp2_parallel_summary.csv)。在另一组[固定种子的 8 线程对照](results/macOS/exp5_method_comparison.csv)中，随机过采样的建树中位耗时为 0.295 秒，分裂与叶均加权时为 0.197 秒。直接加权省去了扩充训练集的步骤，建树时间约少三分之一。

**类别加权的效果。** 我们在同一套建树程序中分别控制分裂权重和叶节点输出，比较三种设置。加权时违约样本的权重为 3，非违约样本的权重为 1，森林始终等权汇总各树的预测。下表为[报告表 2 中五个随机种子的平均结果](results/macOS/modern/quality_summary.csv)。

| 自编森林 | 阈值 0.5 下的召回率 | 测试 AP | Brier 分数 | 在验证集选定阈值后的测试成本 |
|---|---:|---:|---:|---:|
| 等权 | 36.2% | 0.5659 | 0.1339 | 3278.2 |
| 仅分裂加权 | 35.6% | 0.5656 | 0.1337 | 3299.0 |
| 分裂和叶概率均加权 | 51.2% | 0.5665 | 0.1465 | 3287.6 |

后两行使用相同的树结构。只改变叶节点的概率计算方式，默认阈值下的召回率便从 35.6% 升至 51.2%。衡量风险排序的平均精确率（AP）变化很小，概率预测的均方误差（Brier 分数）反而增加。假设漏判代价为误报的 5 倍，各模型分别在验证集上选定阈值后，加权森林的平均测试成本仍略高于等权森林。

## 成员与分工

| 成员 | 主要工作 |
|---|---|
| 陈秀萍（2026001406） | 数据清洗与划分核查、不平衡学习方法及加权 Gini 实验、分箱精度分析、结果解释与报告整理 |
| 何韫琪（2026001407） | Rcpp 与 OpenMP 森林实现、随机数与并行调度、线程扩展性分析、现有软件包的速度对照、编译与运行检查 |
| 两人共同 | 核对核心代码与公式，检查实验条件、正确性和结论的适用范围，审阅报告及展示材料 |

## 项目目录

```text
final-2026001406-2026001407/
├── report.pdf               # 实验报告，含加权分裂与叶概率验证
├── slides.pdf               # 课堂展示幻灯片
├── report/                  # 报告 LaTeX 源码、绘图脚本和插图
├── beamer/                  # 幻灯片 LaTeX 源码、主题和图片
├── results/                 # 课后实验记录、汇总表、图表和日志
│   ├── macOS/               # Apple M5 原始实验结果，供报告使用
│   └── Windows/             # Windows 独立复跑结果及加权验证记录
├── classroom/               # 课堂展示阶段的代码和实验记录
├── R/                       # R 和 Python 实验、绘图与核验脚本
├── src/                     # C++ 直方图分裂和 OpenMP 随机森林实现
├── tests/                   # 森林、节点分裂及叶概率的正确性测试
├── examples/                # 使用模拟数据的小规模示例
├── data/                    # 原始数据、清洗结果和固定划分
├── requirements.txt         # Python 依赖及版本
├── references.json          # 论文和软件文档索引
├── THIRD_PARTY_NOTICES.md   # 外部资源、复用范围及许可
└── README.md                # 项目说明与复现指南
```

## 快速核验

以下命令从项目根目录执行。只核对已保存的实验结果时，需要 Python，无需编译 C++ 或重新训练。建议使用独立的 Python 3.12 或 3.13 环境。

```bash
python -m pip install -r requirements.txt
python R/prepare_data.py
python R/verify_submission.py
```

`prepare_data.py` 从原始 XLS 重建清洗表，逐列比对 `data/processed/dataset.csv`。`verify_submission.py` 检查固定划分的 SHA-256，分别读取两套归档中的 108 万条预测，复算测试 AP、Brier 分数、召回率和误判成本，并核对计时次数、并行一致性、加权验证及文档。通过时可看到 `PASS macOS` 和 `PASS Windows` 等提示。

## 安装与运行

### 环境与依赖

建议使用多核 CPU 和至少 16 GiB 内存，无需 GPU。Apple M5 上完整实验预计用时 10–20 分钟，依据各阶段的运行记录估算，不含安装依赖。实际用时受硬件和后台负载影响。

| 环境 | CPU 与内存 | Python | R 与编译工具 |
|---|---|---|---|
| macOS 26.5 arm64 | Apple M5，4 个性能核、6 个能效核，16 GiB | 3.13.9 | R 4.6.0、Apple clang 21、OpenMP |
| Windows 11 x64 | Intel Core i7-13700H，14 核、20 逻辑处理器，约 32 GiB | 3.12.14 | 主实验用 R 4.3.3 和 Rtools43，深树投票对照用 R 4.5.3 |

Python 依赖见 [requirements.txt](requirements.txt)，主要包括 NumPy 2.3.5、pandas 2.3.3、scikit-learn 1.7.2、imbalanced-learn 0.14.0 和 Matplotlib 3.10.6。两台机器均使用 Rcpp 1.1.2、ranger 0.18.0、randomForest 4.7-1.2 和 fru 1.0.1。rpart 在 macOS 和 Windows 上分别为 4.1.27 和 4.1.23。包版本和会话记录见 [macOS 环境](results/macOS/modern/)及 [Windows 环境](results/Windows/modern/)。

### 编译与小规模示例

Windows 需要与 R 版本匹配的 Rtools。macOS 需要 Xcode 命令行工具和 libomp，若编译器找不到 `omp.h`，可将 `OMP_INCLUDE_DIR` 指向该文件所在目录。[构建脚本](R/setup.R) 通过 `Rcpp::sourceCpp` 编译 C++17 和 OpenMP 代码。

```bash
Rscript R/install_dependencies.R
Rscript examples/small_example.R
```

安装脚本将 R 包放在 `.local/R-library/`，按当前 CRAN 仓库提供的版本安装。完整实验还需要 R 推荐包 `rpart`。Windows 和 macOS 默认安装二进制包，若从源码安装 fru 则需要 Rust 和 Cargo。小例只需要 R、Rcpp 和编译工具，首次运行会自动编译。

[小例](examples/small_example.R) 用种子 42 生成 500 条模拟记录，取 400 条训练、100 条预测，分别用 1 和 4 个线程训练 40 棵树。两次预测的最大绝对差应小于 `1e-15`。程序打印 `PASS`、ROC-AUC、AP、Brier 分数和前 6 条预测。

### 正确性测试

```bash
Rscript tests/test_rf_openmp.R
Rscript tests/check_weighted.R
```

- [森林与基础分裂测试](tests/test_rf_openmp.R) 检查概率范围、纯标签、非法参数、并列分数的 AP，以及静态和动态调度与串行结果的一致性。另用独立 R 程序穷举切分，核对早期等权内核。
- [加权分裂测试](tests/check_weighted.R) 直接调用最终 C++ 内核。20 组模拟数据分别取 4 个类别权重和 2 个最小叶样本数，检查 160 组切分和 320 组叶概率。切分特征与阈值须一致，增益及概率误差容限为 `1e-12`。[逐组结果](results/Windows/check_results.csv) 中最大增益误差为 `2.64 × 10⁻¹⁶`，最大概率误差为 0。

### 完整实验与图表复现

| 目的 | 在项目根目录执行 |
|---|---|
| 重新训练，运行全部测试、计时、汇总和绘图 | `python R/run_all.py` |
| 用 macOS 归档复算指标并重绘 10 幅实验图 | `python R/run_all.py --figures-only --source macOS` |
| 用 Windows 归档执行同样的复算和绘图 | `python R/run_all.py --figures-only --source Windows` |

[统一入口](R/run_all.py) 每次都在独立的临时目录运行，将结果保存到 `.local/runs/<时间戳>/`。其中 `logs/` 记录各阶段输出，`modern/` 保存模型对照，`figures/` 保存实验图。命令不会覆盖两套归档、报告和幻灯片。仅重绘时无需安装 R。

若 `Rscript` 未加入系统路径，可在完整实验命令后加 `--rscript` 并指定可执行文件的绝对路径。Windows 主实验使用的 ranger 包由 R 4.5.3 构建，在 R 4.3.3 中加载时有版本提示。由于 fru 1.0.1 无法在本机 R 4.3.3 加载，fru 和配套的深树 ranger 在独立的 R 4.5.3 中运行。复现该配置时，用 `--fru-rscript` 指定第二个 Rscript，其包库需能加载 fru 和 ranger。若主环境可加载全部依赖，只需一个 R 环境。

## 代码、数据与报告索引

### 数据与实验设置

数据来自 Yeh（2009）的 [Default of Credit Card Clients](https://doi.org/10.24432/C55S3H)。项目保留全部 30,000 条记录，移除 ID 并编码后得到 29 个特征。沿用 [固定划分](data/processed/splits.csv)，训练、验证和测试集分别为 18,000、6,000 和 6,000 条。分箱、标准化和重采样仅使用训练集。[数据说明](data/README.md) 列出了清洗规则和许可。

预测质量对照包含 18 种配置，使用 20261111 至 20261115 五个种子。主设置为 500 棵树、每节点 5 个候选特征、最大深度 16、叶节点至少 5 条记录，自编森林默认 32 箱。平衡随机森林（BRF）的先验修正沿用原模型预测。按平均验证 AP 选模型，各模型在验证集上以 0.005 为步长搜索阈值，最小化 `5 × 漏判数 + 误报数`，并列时取较小阈值。5 倍漏判代价是示例假设。

### 核心实现

[R/utils.R](R/utils.R) 在训练集上确定分箱边界。[src/rf_openmp.cpp](src/rf_openmp.cpp) 提供完整的训练与预测接口 `fit_predict_rf_omp()`。

| 代码位置 | 实现与用途 |
|---|---|
| `find_best_split_subset()` | 逐箱累计样本数和正类数，扫描候选边界，用 `pos_weight` 计算加权 Gini 增益。 |
| `build_node_recursive()` | 递归划分样本。`weighted_leaf_prob` 决定叶节点返回原始比例还是加权比例，可在固定树结构下比较两种输出。 |
| `build_one_tree()` | 完成单棵树的自助抽样和建树。外层 OpenMP 循环按树分配任务，默认随机种子由树编号决定。 |
| `predict_tree_sample()` | 沿树查找叶节点。预测循环按 128 条样本分块，对每条记录按固定树序累加概率。 |

### 从报告定位实验记录

报告的性能数据和四幅图取自 [results/macOS/](results/macOS/)。下表的结果路径均相对该目录，只有第 4.2 节的加权核验单独链接到 Windows 记录。

| 报告位置 | 脚本 | 主要结果文件 |
|---|---|---|
| 第 4 节，数据与正确性 | [数据核验](R/prepare_data.py)、[随机数和并行实验](R/run_experiments.R)、[加权核验](tests/check_weighted.R) | `modern/data_audit.csv`、`exp1_rng_correctness.csv`、[加权核验结果](results/Windows/check_results.csv) |
| 表 1、图 1，速度和预测表现 | [R 基准与选参](R/run_modern_benchmarks.R)、[Python 对照](R/run_imbalanced_benchmarks.py)、[深树对照](R/run_fru_benchmark.R)、[端到端计时](R/profile_preprocessing.R) | `modern/speed_summary.csv`、`modern/quality_all_raw.csv`、`modern/custom_end_to_end.csv` |
| 第 5.2 节，分箱与排序 | [分箱实验](R/run_extra_experiments.R)、[指标复算](R/summarize_modern.py) | `exp3_bins_tradeoff.csv`、`modern/paired_bootstrap_ap.csv` |
| 图 2，并行效率与负载 | [并行实验](R/run_experiments.R) | `exp2_parallel_raw.csv`、`exp2_parallel_summary.csv` |
| 表 2、表 3，类别权重与方法比较 | [汇总与成本分析](R/summarize_modern.py) | `modern/quality_summary.csv`、`modern/cost_sensitivity.csv` |
| 图 3，权重变化 | [权重扫描](R/run_cost_sensitive_exp.R) | `exp5_weight_frontier.csv`、`exp5_method_comparison.csv` |
| 图 4，先验修正与可靠性 | [预测汇总](R/summarize_modern.py)、[报告绘图](report/figures.py) | `modern/predictions_all.csv.gz`，取种子 20261111 的测试预测 |

### 两个平台的结果与局限

| 项目 | [macOS](results/macOS/) | [Windows](results/Windows/) |
|---|---|---|
| 500 棵树训练中位数，静态 1 线程 → 动态 8 线程 | 1.211 → 0.219 秒 | 1.731 → 0.255 秒 |
| 同机加速比 | 5.52 倍 | 6.80 倍 |
| 平均验证 AP 最高的方法 | ranger Gini | BRF 与先验修正版并列 |
| 自编森林选参结果（箱数、最大深度、最小叶样本数） | 16、12、15 | 32、12、5 |

- 上表依据 `exp2_parallel_summary.csv` 中每种设置的 5 次测量。报告表 1 使用独立的 3 轮速度基准。图 1 将每次重采样和训练耗时相加，再取五个种子的中位数。
- 自编森林计量 C++ 建树时间，外部包计量公开接口调用。基准脚本按实验阶段预热，未逐项单独预热所有方法。Windows 上 fru 的 8 线程训练耗时分别为 5.02、4.96、1.66 秒，波动较大。比较速度时应在同一平台内同时查看任务设置和计时范围。
- 两个平台都保留了逐轮计时记录。分箱实验（`exp3_bins_raw.csv`）和方法对比（`exp5_method_raw.csv`）每组测量 3 次，分阶段加速实验（`exp4_stages_raw.csv`）每组测量 5 次，均取中位数。
- 五个种子共用一次数据划分，测试集也曾用于课堂实验。种子间波动仅反映这次划分下的训练差异。分箱可能遗漏有效切分点，其他数据规模及违约比例下的表现仍需检验。

## 报告与展示材料

[报告绘图脚本](report/figures.py) 直接读取归档结果，无需重新训练。

| 命令 | 输出 |
|---|---|
| `python report/figures.py` | 从 macOS 记录重画并更新 `report/figures/` 中的四幅 PDF |
| `python report/figures.py results/Windows` | 另存到 `.local/report-preview/Windows/`，保留报告原图 |

[课堂展示源码](beamer/slides.tex) 用 [课堂记录](classroom/results/) 修订第 8、9、15 页，其余 12 页直接引入 `beamer/assets/unchanged_pages.pdf`。第 9 页使用单独保存的 `beamer/assets/fig6_cost_sensitive_fusion.png`。课堂过采样从少数类有放回抽足目标数，课后实验保留原记录再补足差额。两批计时分开报告。幻灯片中的“无偏叶”仅指叶内未加权比例。

若要重做课堂实验，请在项目副本的 `classroom/` 目录依次运行 `Rscript R/run_experiments.R`、`Rscript R/run_extra_experiments.R`、`Rscript R/run_cost_sensitive_exp.R` 和 `python R/plot_results.py`。这些脚本会改写课堂记录，需保留同级的 `data/` 目录，并确保当前 R 环境能加载 Rcpp 和 rpart。

两份文档均附带编译所需的图片。安装带有 ctex、Beamer 和 unicode-math 的 TeX 发行版及宋体、Times New Roman、STIX Two Math 字体后，从根目录执行以下命令，无需重跑实验。

```bash
cd report
xelatex report.tex
xelatex report.tex
cd ../beamer
xelatex slides.tex
xelatex slides.tex
cd ..
```

输出为 `report/report.pdf` 和 `beamer/slides.pdf`，根目录的交付文件保持原样。[展示材料校验清单](beamer/PRESENTATION_INTEGRITY.json) 记录了原文件的 SHA-256。

## 自主实现、外部资源与 AI 使用声明

**自主实现与复用。** 两位成员编写了 C++ 建树和预测代码、R 与 Python 实验脚本及验证程序。项目沿用前期作业的数据划分、[单节点分裂内核](src/histogram_split.cpp)、[课堂森林实现](classroom/src/rf_openmp.cpp)及展示材料。课后扩展了分块预测、跨平台构建、现有软件包对照、不平衡学习方法比较和独立加权核验。Rcpp 提供 R 与 C++ 的接口，OpenMP 分配建树任务。ranger、fru、randomForest、rpart、scikit-learn 和 imbalanced-learn 用于基准或对照。数据按 CC BY 4.0 许可使用，详见[外部资源与许可](THIRD_PARTY_NOTICES.md)、[参考资料](references.json)和[展示主题许可](beamer/ruc_theme/LICENSE)。

**AI 使用声明（覆盖整个项目）。** 两位成员使用 OpenAI ChatGPT 和 Codex 辅助讨论研究方案与公式、检索文献、编写和调试 R、C++ 与 Python 代码、设计实验、复算指标、分析结果、绘图及整理报告和展示材料。核验工作包括从 XLS 重建数据、用独立 R 实现穷举切分、检查纯标签和并列分数、逐样本比较串并行预测、从保存的预测复算指标、重复计时和逐页核对 PDF。两位成员共同负责核心实现、实验解释和最终结论。
