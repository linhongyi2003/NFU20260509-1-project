from sklearn.datasets import load_wine
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier

# 1. 載入資料集
wine = load_wine()
df = pd.DataFrame(wine.data, columns=wine.feature_names)
df['target'] = wine.target

# 2. 選擇特徵與標籤
X = df[['alcohol', 'proline']]
y = df['target']

# 3. 切分訓練集與測試集 (簡報第 22 頁內容)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 4. 建立模型並訓練
clf = KNeighborsClassifier(n_neighbors=3)
clf.fit(X_train, y_train)

print("模型訓練完成！")

# 5. 評估準確度 (簡報第 23 頁內容)
acc = clf.score(X_test, y_test)
print(f"模型準確度: {acc:.2f}")