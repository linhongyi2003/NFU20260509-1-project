from sklearn.datasets import load_wine
import pandas as pd

# 載入資料集
wine = load_wine()
df = pd.DataFrame(wine.data, columns=wine.feature_names)
df['target'] = wine.target
print(df.head())

# 選擇感興趣的特徵：alcohol 和 proline
X = df[['alcohol', 'proline']]
print(X.head())

y = df['target']
print(type(y))
print(y.head())