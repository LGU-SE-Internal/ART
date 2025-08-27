import pandas as pd
import os
import pickle
import warnings
import polars as pl
from datetime import timedelta
# 过滤特定的 PyTorch 警告
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

dir=r"/mnt/jfs/rcabench-platform-v2/data/rcaeval_re3_ss/front-end_f2_1/simple_metrics.parquet"

df=pl.read_parquet(dir)
# df=df.filter(pl.col("service_name") == "ts-admin-user-service")
min=df["time"].min()
max=df["time"].max()
print(max) # type: ignore
print(min) # type: ignore
duration_seconds = (max - min)  # pyright: ignore[reportOperatorIssue]
print(duration_seconds) # type: ignore
total_seconds = duration_seconds.total_seconds()
print(total_seconds) # type: ignore
duration = timedelta(seconds=total_seconds) # type: ignore
print(duration) # type: ignore
