# 外部资料、代码与许可说明

## 项目实现范围

`src/rf_openmp.cpp`及R数据、评估和实验脚本属于本项目代码，基于既有随机森林、加权Gini和直方图分裂思想实现，非新算法声明。`src/histogram_split.cpp`为项目早期节点内核。核心森林没有嵌入ranger、fru或scikit-learn的树实现代码。

项目从既有课程作业版本发展而来；保留原数据划分、早期节点内核、森林主体和课堂材料，扩展了成熟实现基准、不平衡方法、样本分块预测、macOS构建、指标与已知性质验证。整个项目的AI辅助范围与验证方式见README。

## 调用的外部软件

外部软件以依赖方式安装，压缩包不捆绑其二进制、包缓存或源代码副本。许可分别适用：

| 软件 | 用途 | 许可/出处 |
|---|---|---|
| Rcpp 1.1.2 | R/C++绑定与编译接口 | GPL (>=2)，[Rcpp](https://www.rcpp.org/) |
| ranger 0.18.0 | Gini/Hellinger/ExtraTrees参考森林 | GPL-3，[项目文档](https://imbs-hl.github.io/ranger/) |
| fru 1.0.1 | Rust深树投票森林参考 | GPL-3，[项目](https://gitlab.com/mbq/fru) |
| randomForest 4.7-1.2 | 传统参考森林 | GPL (>=2)，[CRAN](https://cran.r-project.org/package=randomForest) |
| rpart 4.1.27 | 编译型CART的bagging参考 | GPL-2或GPL-3，[项目](https://github.com/bethatkinson/rpart) |
| scikit-learn 1.7.2 | RF/ExtraTrees及评价指标 | BSD-3-Clause，[官方](https://scikit-learn.org/) |
| imbalanced-learn 0.14.0 | ROS/RUS/SMOTE-NC/BRF | MIT，[官方](https://imbalanced-learn.org/) |
| NumPy、pandas、Matplotlib | 数值、数据表及绘图 | 各自发行版许可，见安装包LICENSE |
| XeLaTeX、ctex、fontspec、unicode-math等 | 中文、英文字体和数学公式排版 | TeX Live所含各组件的发行许可 |
| pypdf | PDF结果核验 | 发行版许可，见安装包LICENSE |

精确版本见`results/macOS/modern/R_packages.csv`。Python依赖版本见`requirements.txt`和`results/macOS/modern/python_environment.json`。

## 数据和展示资源

UCI数据按CC BY 4.0许可分发，署名、来源及修改说明见`data/README.md`。该数据许可与代码依赖许可分别适用。

本版沿用课堂展示 PDF 的 12 个原页面，以随附的 Beamer 源码修订第 8、9、15 页。校徽及主题许可保留在 `beamer/ruc_theme/LICENSE`（Copyright 2021 WUWENQUAN）。演示文稿、源文件和计时依据的 SHA-256 见 `beamer/PRESENTATION_INTEGRITY.json`。

Windows 峰值工作集读取使用 psutil（BSD-3-Clause）。论文和官方文档索引见 `references.json`。

Windows 复跑的对应记录保存在项目根目录的 `results/Windows/modern/`。
