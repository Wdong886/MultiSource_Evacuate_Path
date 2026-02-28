import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import r2_score
from sklearn.feature_selection import RFE
from scipy import stats

# 加载数据
file_path = r'D:\博士\IMU定位\final\PersonDeadReckoning\data\1\1_combined_excel.xlsx'  # 替换为你的文件路径
df = pd.read_excel(file_path, sheet_name='Sheet1', engine='openpyxl')

# 特征选择（前93列作为特征，倒数第二列作为目标变量）
X = df.iloc[:, :93]  # 特征
y = df.iloc[:, -2]   # 目标变量

# 异常值剔除（使用Z-score方法）
z_scores = np.abs(stats.zscore(X))
X = X[(z_scores < 3).all(axis=1)]
y = y[X.index]  # 对应的y也要删去

# 数据分割（80%训练集，20%测试集）
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 特征标准化（可选，但通常可以提高模型性能）
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 使用RFE（递归特征消除）进行特征选择
rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
rfe = RFE(estimator=rf_model, n_features_to_select=50)  # 选择前50个最重要的特征
X_train_selected = rfe.fit_transform(X_train_scaled, y_train)
X_test_selected = rfe.transform(X_test_scaled)

# 使用随机森林回归模型
rf_model.fit(X_train_selected, y_train)
y_pred_rf = rf_model.predict(X_test_selected)
r2_rf = r2_score(y_test, y_pred_rf)
print(f'随机森林回归模型 R-squared: {r2_rf:.4f}')

# 使用梯度提升回归模型
gb_model = GradientBoostingRegressor(n_estimators=100, random_state=42)
gb_model.fit(X_train_selected, y_train)
y_pred_gb = gb_model.predict(X_test_selected)
r2_gb = r2_score(y_test, y_pred_gb)
print(f'梯度提升回归模型 R-squared: {r2_gb:.4f}')
