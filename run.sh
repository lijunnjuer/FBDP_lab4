#!/bin/bash
cd "$(dirname "$0")"
spark-submit --master "local[*]" src/task1_rdd.py
spark-submit --master "local[*]" src/task2_sql.py
spark-submit --master "local[*]" src/task3_ml.py
