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
print(df[0])
print(df[2][2].shape)
print(df[2][3].shape)


path="data/RCABENCH/samples/train_samples.pkl"


with open(path, 'rb') as f:
    df = pickle.load(f)
print(df[0])
print(df[2][2].shape)
print(df[2][3].shape)

