import pandas as pd
import os
import pickle
import warnings
# 过滤特定的 PyTorch 警告
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

path="data/RCABENCH/samples/test_samples.pkl"


with open(path, 'rb') as f:
    df = pickle.load(f)
print(df[2][1])
print(df[2][0])

print(len(df))

label=pd.read_csv("data/RCABENCH/cases.csv")
print(label.shape)


# # 提取df中的所有时间索引（从列表中取第一个元素）
# df_time_set = {item[0].item() for item in df}  # 使用集合提高查找效率

# # 筛选：只保留第一列时间在df_time_set中的行
# filtered_label_df = label[label.iloc[:, 0].isin(df_time_set)]

# # 重新保存筛选后的结果
# filtered_label_df.to_csv("data/RCABENCH/labels.csv", index=False)

# print(f"筛选完成！原label共{len(label)}行，筛选后剩余{len(filtered_label_df)}行，已重新保存。")