# -*- coding: utf-8 -*-
"""任务1：Spark RDD 编程 —— 文件合并 / 机构统计 / 活跃客户分析"""
import glob, shutil
from pyspark import SparkContext, SparkConf

PROFILE = "customer_profile.csv"
FINANCE = "customer_finance.csv"
OUT = "output"


def save_lines(rdd, path):
    """把 RDD 写为单个 txt 文件（合并 part-* 并清理临时目录）"""
    tmp = path + "_tmp"
    rdd.coalesce(1).saveAsTextFile(tmp)
    part = glob.glob(tmp + "/part-*")[0]
    shutil.move(part, path)
    shutil.rmtree(tmp)


conf = SparkConf().setAppName("lab4-task1-rdd") \
    .set("spark.hadoop.fs.defaultFS", "file:///")
sc = SparkContext(conf=conf)
sc.setLogLevel("WARN")


def parse_profile(line):
    f = line.split(",")
    # 0 CUST_ID, 1 OPEN_ORG_NUM, 2 IDF_TYP_CD, 3 GENDER, 4 bad_good,
    # 5 CUST_ACCOUNT_CNT, 6 CUST_PRODUCT_CNT, 7 CUST_TENURE_MONTHS,
    # 8 CUST_ACCOUNT_OPEN_CNT, 9 CUST_ACCOUNT_LOST_CNT
    return (f[0], (f[1], f[2], f[3], int(f[4]), int(f[5]),
                   int(f[6]), int(f[7]), int(f[8]), int(f[9])))


def parse_finance(line):
    f = line.split(",")
    # 0 CUST_ID, 1 CUST_AUM, 2 CUST_ASSET_AMT, 3 CUST_DEBT_AMT, 4 CUST_SAVING_AMT,
    # 5 CUST_FINA_AMT, 6 CUST_FOND_AMT, 7 CUST_NADEBT_AMT, 8 DR_AMT, 9 DR_CNT,
    # 10 CR_AMT, 11 CR_CNT
    return (f[0], (float(f[1]), float(f[2]), float(f[3]), float(f[4]),
                   float(f[5]), float(f[6]), float(f[7]), float(f[8]),
                   int(f[9]), float(f[10]), int(f[11])))


profile = sc.textFile(PROFILE).filter(lambda x: "CUST_ID" not in x).map(parse_profile)
finance = sc.textFile(FINANCE).filter(lambda x: "CUST_ID" not in x).map(parse_finance)

# ---- 1.1 文件合并：按 CUST_ID join，得到 21 个字段 ----
merged = profile.join(finance)  # (CUST_ID, (profile元组, finance元组))
merged_flat = merged.map(lambda x: (
    x[0],                       # CUST_ID
    x[1][0][0], x[1][0][1], x[1][0][2], x[1][0][3],   # OPEN_ORG_NUM, IDF_TYP_CD, GENDER, bad_good
    x[1][0][4], x[1][0][5], x[1][0][6], x[1][0][7], x[1][0][8],  # 账户/产品/保有/开户/销户
    x[1][1][0], x[1][1][1], x[1][1][2], x[1][1][3],   # AUM, ASSET, DEBT, SAVING
    x[1][1][4], x[1][1][5], x[1][1][6], x[1][1][7],   # FINA, FOND, NADEBT, DR_AMT
    x[1][1][8], x[1][1][9], x[1][1][10]               # DR_CNT, CR_AMT, CR_CNT
))
# 21 个字段：CUST_ID + 9(profile) + 11(finance)
save_lines(merged_flat.map(lambda x: ",".join(str(v) for v in x)), f"{OUT}/result1_1")

# ---- 1.2 机构统计：客户数、总资产、总负债、逾期客户数 ----
# 索引：1=OPEN_ORG_NUM, 4=bad_good, 11=CUST_ASSET_AMT, 12=CUST_DEBT_AMT
def org_stat(x):
    org = x[1]
    asset = x[11]
    debt = x[12]
    overdue = 1 if x[4] == 1 else 0
    return (org, (1, asset, debt, overdue))

org_stats = merged_flat.map(org_stat).reduceByKey(
    lambda a, b: (a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3]))
save_lines(org_stats.map(lambda x: f"{x[0]} {x[1][0]},{x[1][1]:.2f},{x[1][2]:.2f},{x[1][3]}"),
           f"{OUT}/result1_2")

# ---- 1.3 活跃客户分析：DR_CNT+CR_CNT>=1 且 CUST_PRODUCT_CNT>=2 ----
# 索引：1=OPEN_ORG_NUM, 6=CUST_PRODUCT_CNT, 18=DR_CNT, 20=CR_CNT
def active(x):
    org = x[1]
    prod = x[6]
    dr_cnt = x[18]
    cr_cnt = x[20]
    is_active = 1 if (dr_cnt + cr_cnt >= 1 and prod >= 2) else 0
    return (org, (is_active, 1))

active_stats = merged_flat.map(active).reduceByKey(
    lambda a, b: (a[0] + b[0], a[1] + b[1]))
active_result = active_stats.map(
    lambda x: (x[0], x[1][0], x[1][1], x[1][0] * 100.0 / x[1][1])) \
    .sortBy(lambda x: -x[3])
save_lines(active_result.map(lambda x: f"{x[0]} {x[1]} {x[2]} {x[3]:.2f}%"),
           f"{OUT}/result1_3")

sc.stop()
print("任务1 完成：result1_1 / result1_2 / result1_3")
