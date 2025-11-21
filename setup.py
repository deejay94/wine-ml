import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn import datasets
from sklearn.model_selection import train_test_split, cross_val_predict, cross_val_score
from sklearn.linear_model import LogisticRegression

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

### train and test
df_train, df_test = train_test_split(df, test_size=0.25)

X_train = df_train.drop(columns=['target', 'target_name']).values
y_train = df_train['target'].values

# Show feature names to understand what each column represents
# feature_names = df_train.drop(columns=['target', 'target_name']).columns
# print(pd.DataFrame(X_train, columns=feature_names).head())

### create the model
model = LogisticRegression(max_iter=300)

### train and test model
Xt, Xv, yt, yv = train_test_split(X_train, y_train, test_size=0.25)

### fit the model
model.fit(Xt, yt)

### predictions
y_pred = model.predict(Xv)
# print(y_pred)
# print(y_pred == yv)
# print(np.mean(y_pred == yv))

### evaluate model
model = LogisticRegression(max_iter=300)

accuracies = cross_val_score(model, X_train, y_train, cv=5)

print(accuracies)
print(np.mean(accuracies))





