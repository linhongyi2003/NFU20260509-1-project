from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import load_wine
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.neighbors import KNeighborsClassifier

# 1. 載入資料集
wine = load_wine()
df = pd.DataFrame(wine.data, columns=wine.feature_names)
df['target'] = wine.target

# 2. 選擇特徵與標籤
X = df[['alcohol', 'proline']]
y = df['target']

# 3. 切分訓練集與測試集 (這裡依簡報調整參數：test_size=0.25, random_state=4)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=4
)

# 4. 建立包含標準化的 Pipeline 模型 (第 27 頁核心優化)
knn_ss = make_pipeline(
    StandardScaler(),
    RandomForestClassifier()
)

# 5. 訓練與評估
knn_ss.fit(X_train, y_train)
acc = knn_ss.score(X_test, y_test)

print("Accuracy after scaling:", acc)
# 畫出特徵重要性 (Feature Importance) 的長條圖
import matplotlib.pyplot as plt
import numpy as np
# 獲取模型中的特徵重要性     
feature_importance = knn_ss.named_steps['randomforestclassifier'].feature_importances_
# 繪製長條圖
plt.bar(X.columns, feature_importance)
plt.xlabel('Features')
plt.ylabel('Importance')
plt.title('Feature Importance')
plt.show()