import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, StackingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler
import xgboost as xgb
import lightgbm as lgb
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

# 特征标准化
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 使用RFE（递归特征消除）进行特征选择
rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
rfe = RFE(estimator=rf_model, n_features_to_select=50)  # 选择前50个最重要的特征
X_train_selected = rfe.fit_transform(X_train_scaled, y_train)
X_test_selected = rfe.transform(X_test_scaled)

# 1. **超参数调优（GridSearchCV）对梯度提升回归进行优化**
param_grid = {
    'n_estimators': [100, 200, 300],  # 树的数量
    'learning_rate': [0.01, 0.05, 0.1],  # 学习率
    'max_depth': [3, 4, 5],  # 每棵树的最大深度
    'subsample': [0.8, 0.9, 1.0],  # 训练集子样本比例
}

gb_model = GradientBoostingRegressor(random_state=42)
grid_search = GridSearchCV(estimator=gb_model, param_grid=param_grid, cv=3, n_jobs=-1, scoring='r2')
grid_search.fit(X_train_selected, y_train)
print(f'最佳梯度提升回归超参数: {grid_search.best_params_}')
best_gb_model = grid_search.best_estimator_

# 使用最佳参数训练并评估模型
y_pred_gb = best_gb_model.predict(X_test_selected)
r2_gb = r2_score(y_test, y_pred_gb)
print(f'调优后的梯度提升回归模型 R-squared: {r2_gb:.4f}')


# 2. **使用XGBoost回归模型**
xgb_model = xgb.XGBRegressor(objective='reg:squarederror', random_state=42)
xgb_model.fit(X_train_selected, y_train)
y_pred_xgb = xgb_model.predict(X_test_selected)
r2_xgb = r2_score(y_test, y_pred_xgb)
print(f'XGBoost回归模型 R-squared: {r2_xgb:.4f}')


# 3. **使用LightGBM回归模型**
lgb_model = lgb.LGBMRegressor(random_state=42)
lgb_model.fit(X_train_selected, y_train)
y_pred_lgb = lgb_model.predict(X_test_selected)
r2_lgb = r2_score(y_test, y_pred_lgb)
print(f'LightGBM回归模型 R-squared: {r2_lgb:.4f}')


# 4. **堆叠回归（Stacking）模型**
# 定义基础模型
base_learners = [
    ('rf', RandomForestRegressor(n_estimators=100, random_state=42)),
    ('gb', GradientBoostingRegressor(n_estimators=100, random_state=42)),
    ('xgb', xgb.XGBRegressor(objective='reg:squarederror', random_state=42)),
    ('lgb', lgb.LGBMRegressor(random_state=42))
]

# 定义元学习器（使用线性回归）
meta_learner = LinearRegression()

# 创建堆叠回归模型
stacked_model = StackingRegressor(estimators=base_learners, final_estimator=meta_learner)
stacked_model.fit(X_train_selected, y_train)

# 预测
y_pred_stack = stacked_model.predict(X_test_selected)
r2_stack = r2_score(y_test, y_pred_stack)
print(f'堆叠回归模型 R-squared: {r2_stack:.4f}')
