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

# print(accuracies)
# print(np.mean(accuracies))

### what are we getting wrong

y_pred = cross_val_predict(model, X_train, y_train, cv=5)

# print(y_pred)
predicted_correctly = y_pred == y_train
# print(predicted_correctly)
# print(np.mean(predicted_correctly))
print(~predicted_correctly)

### create predictions dataframe

df_predictions = df_train.copy()

df_predictions['correct_predictions'] = predicted_correctly
df_predictions['prediction'] = y_pred
df_predictions["prediction_label"] = df_predictions["prediction"].map({0: 'class_0', 1: 'class_1', 2: 'class_2'})

# Side-by-side plots: predictions vs actual
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

### Model predictions
sns.scatterplot(x="alcohol", y="flavanoids", hue="prediction_label", data=df_predictions, ax=ax1)
ax1.set_title("Model Predictions")
ax1.legend(title="Predicted Wine quality")

### Actual data
sns.scatterplot(x="alcohol", y="flavanoids", hue="target_name", data=df_train, ax=ax2)
ax2.set_title("Actual data")
ax2.legend(title="Actual Wine quality")

plt.tight_layout()
# plt.show()

### plot the incorrect predictions

def plot_incorrect_predictions(df_predictions, x_axis_feature, y_axis_feature):
    fig, axs = plt.subplots(2, 2, figsize=(10, 10))
    axs = axs.flatten()
    sns.scatterplot(x=x_axis_feature, y=y_axis_feature, hue="prediction_label", data=df_predictions, ax=axs[0])
    sns.scatterplot(x=x_axis_feature, y=y_axis_feature, hue="target_name", data=df_predictions, ax=axs[1])
    sns.scatterplot(x=x_axis_feature, y=y_axis_feature, hue="correct_predictions", data=df_predictions, ax=axs[2])
    axs[3].set_visible(False)
    plt.show()

plot_incorrect_predictions(df_predictions, "alcohol", "flavanoids")









