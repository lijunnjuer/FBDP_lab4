# -*- coding: utf-8 -*-
"""任务3：Spark ML 编程 —— bad_good 二分类风险初筛模型"""
import glob, shutil
from pyspark.sql import SparkSession
from pyspark.sql.types import *
from pyspark.sql.functions import col, when
from pyspark.ml.feature import VectorAssembler, StringIndexer
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.evaluation import BinaryClassificationEvaluator

PROFILE = "customer_profile.csv"
FINANCE = "customer_finance.csv"
OUT = "output"
SEED = 42  # 固定随机种子，保证结果可复现

spark = SparkSession.builder.appName("lab4-task3-ml") \
    .config("spark.hadoop.fs.defaultFS", "file:///").getOrCreate()
spark.sparkContext.setLogLevel("WARN")

profile_schema = StructType([
    StructField("CUST_ID", StringType()), StructField("OPEN_ORG_NUM", StringType()),
    StructField("IDF_TYP_CD", StringType()), StructField("GENDER", StringType()),
    StructField("bad_good", IntegerType()), StructField("CUST_ACCOUNT_CNT", IntegerType()),
    StructField("CUST_PRODUCT_CNT", IntegerType()), StructField("CUST_TENURE_MONTHS", IntegerType()),
    StructField("CUST_ACCOUNT_OPEN_CNT", IntegerType()), StructField("CUST_ACCOUNT_LOST_CNT", IntegerType()),
])
finance_schema = StructType([
    StructField("CUST_ID", StringType()), StructField("CUST_AUM", DoubleType()),
    StructField("CUST_ASSET_AMT", DoubleType()), StructField("CUST_DEBT_AMT", DoubleType()),
    StructField("CUST_SAVING_AMT", DoubleType()), StructField("CUST_FINA_AMT", DoubleType()),
    StructField("CUST_FOND_AMT", DoubleType()), StructField("CUST_NADEBT_AMT", DoubleType()),
    StructField("DR_AMT", DoubleType()), StructField("DR_CNT", IntegerType()),
    StructField("CR_AMT", DoubleType()), StructField("CR_CNT", IntegerType()),
])

profile = spark.read.option("header", "true").schema(profile_schema).csv(PROFILE)
finance = spark.read.option("header", "true").schema(finance_schema).csv(FINANCE)
merged = profile.join(finance, "CUST_ID")

# ---- 特征处理与清洗 ----
# 1) CUST_TENURE_MONTHS 全为 0 常量列，禁止使用 → 不纳入
# 2) CUST_ASSET_AMT 与 CUST_AUM 完全重复 → 二者择一，选用 CUST_AUM
# 3) GENDER 为类别特征 → StringIndexer 编码
numeric_cols = [
    "CUST_ACCOUNT_CNT", "CUST_PRODUCT_CNT", "CUST_ACCOUNT_OPEN_CNT", "CUST_ACCOUNT_LOST_CNT",
    "CUST_AUM", "CUST_DEBT_AMT", "CUST_SAVING_AMT", "CUST_FINA_AMT", "CUST_FOND_AMT",
    "CUST_NADEBT_AMT", "DR_AMT", "DR_CNT", "CR_AMT", "CR_CNT",
]
indexer = StringIndexer(inputCol="GENDER", outputCol="gender_idx", handleInvalid="keep")
assembler = VectorAssembler(inputCols=numeric_cols + ["gender_idx"], outputCol="features")

data = assembler.transform(indexer.fit(merged).transform(merged)) \
    .select("CUST_ID", "bad_good", "features")

# ---- 类别不平衡加权（坏客户约 1.7%）----
total = data.count()
cnt_bad = data.filter(col("bad_good") == 1).count()
cnt_good = total - cnt_bad
w_bad = total / (2.0 * cnt_bad)
w_good = total / (2.0 * cnt_good)
data = data.withColumn("weight", when(col("bad_good") == 1, w_bad).otherwise(w_good))

# ---- 7:3 划分训练/测试集，randomSeed 固定 ----
# 固定分区数，保证 randomSplit 结果在不同环境下可复现
data = data.repartition(8)
train, test = data.randomSplit([0.7, 0.3], seed=SEED)

# ---- 训练逻辑回归（Spark MLlib 自带模型）----
lr = LogisticRegression(featuresCol="features", labelCol="bad_good",
                        weightCol="weight", maxIter=50, regParam=0.01)
model = lr.fit(train)

# ---- 预测（prediction 转为整数 0/1）----
predictions = model.transform(test)
tmp = f"{OUT}/result3_1_tmp"
predictions.select("CUST_ID", col("prediction").cast("int").alias("prediction"), "bad_good") \
    .coalesce(1).write.mode("overwrite").csv(tmp, header=False)
part = glob.glob(tmp + "/part-*")[0]
shutil.move(part, f"{OUT}/result3_1")
shutil.rmtree(tmp)

# ---- 评估指标 ----
roc_auc = BinaryClassificationEvaluator(labelCol="bad_good", metricName="areaUnderROC").evaluate(predictions)
pr_auc = BinaryClassificationEvaluator(labelCol="bad_good", metricName="areaUnderPR").evaluate(predictions)

TP = predictions.filter((col("prediction") == 1) & (col("bad_good") == 1)).count()
TN = predictions.filter((col("prediction") == 0) & (col("bad_good") == 0)).count()
FP = predictions.filter((col("prediction") == 1) & (col("bad_good") == 0)).count()
FN = predictions.filter((col("prediction") == 0) & (col("bad_good") == 1)).count()
precision = TP / (TP + FP) if (TP + FP) else 0.0
recall = TP / (TP + FN) if (TP + FN) else 0.0

print("=" * 50)
print(f"randomSeed = {SEED}")
print(f"训练集 / 测试集 划分比例 = 7:3")
print(f"测试集样本数 = {test.count()}, 其中坏客户 = {TP + FN}")
print(f"ROC-AUC  = {roc_auc:.6f}")
print(f"PR-AUC   = {pr_auc:.6f}")
print(f"混淆矩阵: TP={TP}  TN={TN}  FP={FP}  FN={FN}")
print(f"Precision = {precision:.6f}")
print(f"Recall    = {recall:.6f}")
print("=" * 50)

spark.stop()
print("任务3 完成：result3_1（客户号,预测结果,实际结果）")
