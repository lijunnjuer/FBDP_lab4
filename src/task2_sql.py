# -*- coding: utf-8 -*-
"""任务2：Spark SQL 编程 —— 户均资产排名 / 证件类型Top3 / 产品档位画像"""
from pyspark.sql import SparkSession
from pyspark.sql.types import *
from pyspark.sql.functions import col, avg, count, sum, row_number, when, round as fround
from pyspark.sql.window import Window

PROFILE = "customer_profile.csv"
FINANCE = "customer_finance.csv"
OUT = "output"

spark = SparkSession.builder.appName("lab4-task2-sql") \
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
profile.createOrReplaceTempView("profile")
finance.createOrReplaceTempView("finance")


def save_list(lines, path):
    with open(path, "w") as f:
        for line in lines:
            f.write(line + "\n")


# ---- 2.1 各机构户均资产排名（客户数>=100，户均AUM降序前10）----
sql1 = """
SELECT p.OPEN_ORG_NUM AS org, COUNT(*) AS cnt, AVG(f.CUST_AUM) AS avg_aum
FROM profile p JOIN finance f ON p.CUST_ID = f.CUST_ID
GROUP BY p.OPEN_ORG_NUM
HAVING COUNT(*) >= 100
ORDER BY avg_aum DESC
LIMIT 10
"""
rows1 = spark.sql(sql1).collect()
save_list([f"{r.org} {r.cnt} {r.avg_aum:.2f}" for r in rows1], f"{OUT}/result2_1")

# ---- 2.2 每类证件类型资产前3名客户 ----
sql2 = """
SELECT idf, cust_id, aum FROM (
  SELECT p.IDF_TYP_CD AS idf, p.CUST_ID AS cust_id, f.CUST_AUM AS aum,
         ROW_NUMBER() OVER (PARTITION BY p.IDF_TYP_CD ORDER BY f.CUST_AUM DESC) AS rnk
  FROM profile p JOIN finance f ON p.CUST_ID = f.CUST_ID
) t WHERE rnk <= 3 ORDER BY idf, rnk
"""
rows2 = spark.sql(sql2).collect()
save_list([f"{r.idf} {r.cust_id} {r.aum:.2f}" for r in rows2], f"{OUT}/result2_2")

# ---- 2.3 产品持有档位与客户质量画像 ----
sql3 = """
SELECT tier, COUNT(*) AS cnt,
       AVG(CASE WHEN bad_good=1 THEN 1.0 ELSE 0.0 END)*100 AS bad_rate,
       AVG(aum) AS avg_aum,
       AVG(CASE WHEN open_cnt=0 THEN 0.0 ELSE lost_cnt*1.0/open_cnt END)*100 AS avg_churn_rate
FROM (
  SELECT p.bad_good, p.CUST_PRODUCT_CNT AS prod, f.CUST_AUM AS aum,
         p.CUST_ACCOUNT_OPEN_CNT AS open_cnt, p.CUST_ACCOUNT_LOST_CNT AS lost_cnt,
         CASE WHEN p.CUST_PRODUCT_CNT BETWEEN 0 AND 1 THEN '0~1'
              WHEN p.CUST_PRODUCT_CNT BETWEEN 2 AND 3 THEN '2~3'
              WHEN p.CUST_PRODUCT_CNT BETWEEN 4 AND 5 THEN '4~5'
              WHEN p.CUST_PRODUCT_CNT BETWEEN 6 AND 8 THEN '6~8'
              ELSE '9~16' END AS tier
  FROM profile p JOIN finance f ON p.CUST_ID = f.CUST_ID
) t GROUP BY tier ORDER BY tier
"""
rows3 = spark.sql(sql3).collect()
save_list([f"{r.tier} {r.cnt} {r.bad_rate:.2f}% {r.avg_aum:.2f} {r.avg_churn_rate:.2f}%"
           for r in rows3], f"{OUT}/result2_3")

spark.stop()
print("任务2 完成：result2_1 / result2_2 / result2_3")
