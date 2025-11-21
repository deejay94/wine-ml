import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn import datasets

sns.set_theme();

###load the data
data = datasets.load_wine()

# print(data.keys())
# print(data["feature_names"])
# print(data["target_names"])
# print(data["target"])

### create dataframe
df = pd.DataFrame(data["data"], columns=data["feature_names"])
# print(df.keys())

df['target'] = data['target']
# print(df.keys())
# print(df.head())

### histogram
df['alcohol'].hist()
plt.xlabel('Alcohol')
plt.ylabel('Frequency')
# plt.show()

df['target_name'] = df['target'].map({0: 'class_0', 1: 'class_1', 2: 'class_2'})

### relationship plots
sns.relplot(x='alcohol', y='target', hue='target_name', data=df)
sns.relplot(x='flavanoids', y='target', hue='target_name', data=df)
# plt.show()

### EDA
sns.pairplot(df, hue="target_name")
# plt.show()



