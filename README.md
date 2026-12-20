# 实验4：Spark 编程

金融大数据处理技术 · 实验4 —— 基于 Spark 的银行客户数据 RDD / SQL / ML 编程。
姓名：黎俊，学号：241275043。

---

## 一、实验概述

本实验在 Spark 框架下，对银行脱敏客户数据（`customer_profile.csv` 客户画像 10 字段、
`customer_finance.csv` 资产交易 12 字段，各 285285 条记录）完成三类编程任务：

| 任务 | 编程模型 | 内容 |
|---|---|---|
| 任务 1 | Spark RDD | 文件合并、机构统计、活跃客户分析 |
| 任务 2 | Spark SQL | 户均资产排名、证件类型 Top3、产品档位画像 |
| 任务 3 | Spark ML | bad_good 二分类风险初筛模型 |

## 二、实验环境

| 组件 | 版本 |
|---|---|
| OS | Ubuntu 22.04 |
| Java | OpenJDK 17 |
| Spark | 3.5.4（local 本地模式） |
| 语言 | Python 3.10 + PySpark |
| 运行方式 | `spark-submit --master local[*]` |

## 三、目录结构

```
lab4/
├── src/            # 实验代码（3 个任务脚本）
│   ├── task1_rdd.py
│   ├── task2_sql.py
│   └── task3_ml.py
├── output/         # 运行结果（result[任务]_[子任务]）
│   ├── result1_1   # 合并后的 21 字段文件
│   ├── result1_2   # 机构统计
│   ├── result1_3   # 活跃客户分析
│   ├── result2_1   # 户均资产 Top10
│   ├── result2_2   # 证件类型 Top3
│   ├── result2_3   # 产品档位画像
│   └── result3_1   # ML 预测结果（客户号,预测,实际）
├── figures/        # 运行截图
├── run.sh          # 一键运行脚本
└── README.md       # 本报告
```

## 四、运行方式

```bash
./run.sh
# 等价于依次执行：
#   spark-submit --master "local[*]" src/task1_rdd.py
#   spark-submit --master "local[*]" src/task2_sql.py
#   spark-submit --master "local[*]" src/task3_ml.py
```

说明：三个脚本不硬编码运行模式，`--master` 由 `spark-submit` 传入——本地开发用
`local[*]`，部署到独立集群则用 `spark://<master>:7077`。

## 五、作业运行成功的页面截图

将三个任务提交到 Spark Standalone 集群（`spark://localhost:7077`）运行后，Master
Web UI（`http://localhost:8080`）显示三个应用均为 **FINISHED** 状态：

![Spark Master Web UI 运行成功截图](figures/spark_ui.png)

---

## 六、任务 1：Spark RDD 编程

### 6.1 文件合并（result1_1）

**设计思路**：分别将两个文件 `textFile` 读为 `(CUST_ID, 其余字段元组)` 的键值 RDD，
再 `join` 按 `CUST_ID` 关联，展平得到 `CUST_ID + 9(profile) + 11(finance) = 21` 个字段，
共 285285 行。

### 6.2 机构统计（result1_2）

**设计思路**：以开户机构 `OPEN_ORG_NUM` 为 key，`map` 发射 `(机构, (1, 资产, 负债,
是否逾期))`，`reduceByKey` 累加客户数、总资产（CUST_ASSET_AMT）、总负债
（CUST_DEBT_AMT）与个贷逾期客户数（bad_good==1），共统计 687 个机构。

### 6.3 活跃客户分析（result1_3）

**设计思路**：活跃判定为 `DR_CNT + CR_CNT >= 1 且 CUST_PRODUCT_CNT >= 2`；按机构
统计活跃客户数与客户总数，计算活跃占比，并按占比从大到小 `sortBy` 排序输出。

**运行结果截图**（任务 1 运行成功 + 各子任务结果）：

![任务1运行](figures/task1.png)

---

## 七、任务 2：Spark SQL 编程

用 `SparkSession` 读取 CSV 并注册临时视图，全部查询用 `spark.sql` 完成。

### 7.1 各机构户均资产排名（result2_1）

**设计思路**：`JOIN` 两表后按机构 `GROUP BY`，`HAVING COUNT(*) >= 100` 过滤小样本机构，
按户均 `AVG(CUST_AUM)` 降序取前 10。

### 7.2 每类证件类型资产前 3 名（result2_2）

**设计思路**：窗口函数 `ROW_NUMBER() OVER (PARTITION BY IDF_TYP_CD ORDER BY
CUST_AUM DESC)` 在每个证件类型内部按 AUM 降序编号，再过滤 `rnk <= 3`，共输出 18 类
证件类型（其中 ZR12、ZR14 分别仅 2、1 个客户，故只输出相应条数，共 51 行）。

### 7.3 产品持有档位与客户质量画像（result2_3）

**设计思路**：用 `CASE WHEN` 将 `CUST_PRODUCT_CNT` 分为 0~1、2~3、4~5、6~8、9~16 五档，
关联资金表后按档统计客户数、坏客户率、户均 AUM、户均流失率（流失率 = 销户次数/开户
次数，分母为 0 记 0）。

**运行结果截图**（任务 2 运行成功 + 各子任务结果）：

![任务2运行](figures/task2.png)

---

## 八、任务 3：Spark ML 编程

**设计思路**：

1. **特征处理与清洗**：`CUST_TENURE_MONTHS` 全为 0（常量列，禁止使用）直接剔除；
   `CUST_ASSET_AMT` 与 `CUST_AUM` 完全重复，二者择一，选用 `CUST_AUM`；`GENDER` 为
   类别特征，用 `StringIndexer` 编码；其余 14 个数值列用 `VectorAssembler` 组装为特征
   向量。
2. **类别不平衡处理**：坏客户仅约 1.7%，训练时为样本按类别加权重（weight =
   total / (2 × 类别数)），避免模型全部预测为 0。
3. **数据划分**：按 7:3 划分训练/测试集，`randomSeed = 42` 固定，保证结果可复现。
4. **模型**：使用 Spark MLlib 自带的 `LogisticRegression`（`spark.ml.classification`）。
5. **评估**：计算 ROC-AUC、PR-AUC、混淆矩阵、Precision、Recall。

**模型评估结果**（测试集 85269 条，坏客户 1473 条）：

| 指标 | 值 |
|---|---|
| randomSeed | 42 |
| ROC-AUC | 0.6776 |
| PR-AUC | 0.0320 |
| 混淆矩阵 | TP=1008，TN=52701，FP=31095，FN=465 |
| Precision | 0.0314 |
| Recall | 0.6843 |

**运行结果截图**（任务 3 运行成功 + 指标 + 预测结果）：

![任务3运行](figures/task3.png)

> 说明：本实验仅限使用 Spark ML 编程，得分高低不是重点。因坏客户占比极低（约 1.7%），
> 模型在默认阈值下 Precision 偏低、Recall 较高，符合强类别不平衡下的预期。

---

## 九、可能的改进之处

1. **特征工程增强**：当前只用数值特征 + GENDER 索引；可对 IDF_TYP_CD、OPEN_ORG_NUM
   等类别特征做 One-Hot 或目标编码，并对金额类特征做分箱/对数变换，提升模型区分度。
2. **阈值与类别权重调优**：可结合业务需求用 `BinaryClassificationEvaluator` 调阈值、
   或改用 `RandomForestClassifier`、`GBTClassifier` 等集成模型，并做交叉验证选参。
3. **采样策略**：当前用类别权重，可改为 SMOTE 过采样 / 欠采样，进一步缓解不平衡。
4. **性能与扩展**：本地模式下数据全部落单机；生产环境应部署到 YARN/Kubernetes 集群，
   配合 Parquet 列式存储、分区与广播变量优化，提升大规模数据下的执行效率。
5. **工程化**：可将特征工程 + 模型封装为 Spark ML `Pipeline`，便于训练/预测流程复用。

---

## 十、提交说明

- `src/`：3 个任务源码；`output/`：7 个结果文件（含 `result1_1` 合并文件 25MB）；
  `figures/`：4 张截图（3 张终端运行截图 + 1 张 Spark Web UI 页面截图）。
- 因本实验使用 PySpark（无 jar 产物），`target/` 目录不适用，故省略。
- 数据文件 `*.csv`（约 26MB）已通过 `.gitignore` 忽略，不入库。
