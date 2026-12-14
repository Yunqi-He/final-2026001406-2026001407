# 数据来源与预处理

数据：Yeh, I. (2009). *Default of Credit Card Clients* [Dataset]. UCI Machine Learning Repository. DOI：[10.24432/C55S3H](https://doi.org/10.24432/C55S3H)。

官方入口：[UCI 数据页面](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients)。页面注明许可为 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)，允许在署名条件下共享及改编。当前项目分发原始公开研究数据及其清洗版本，无需额外私人数据。

## 文件

- `raw/default_of_credit_card_clients.xls`：UCI原始Excel，30,000条记录、23个解释变量，另含ID与二元目标。
- `processed/dataset.csv`：去除ID，形成29特征与target；原始行顺序不变。
- `processed/splits.csv`：既定的训练18,000、验证6,000、测试6,000划分，row_id从0开始。该划分作为实验输入保留，不重新随机生成。

## 变换规则

1. 读取Excel第二行为列名，保留20个数值或有序原始变量。
2. EDUCATION的0、5、6合并为4；MARRIAGE的0合并为3。
3. SEX、EDUCATION、MARRIAGE分别转为2、4、3列虚拟变量，合计29个特征。
4. 最后一列作为`target`（1表示下月违约）。不删除样本、不填补或合成原始缺失值。
5. 分箱、标准化及类别重采样仅拟合训练分区。SMOTE-NC在实验内部恢复类别、合成并还原特征，不修改原始CSV。

核验命令：`python R/prepare_data.py`。该脚本从XLS重建清洗表并逐列比对现有CSV；带`--write`可按相同规则重写清洗表，不改划分文件。

跨分区存在少量相同特征记录，具体计数与SHA-256见`results/macOS/modern/data_audit_details.json`。处理表不包含客户ID，不能仅凭特征相同断定同一客户。

Windows 复跑的对应记录保存在项目根目录的 `results/Windows/modern/`。
