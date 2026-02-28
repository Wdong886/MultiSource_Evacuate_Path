import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, StackingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor
from catboost import CatBoostRegressor
import xgboost as xgb
import lightgbm as lgb
import optuna

# ------------------- 1. 数据加载与预处理 -------------------

# 加载数据
file_path = r'D:\博士\IMU定位\final\PersonDeadReckoning\data\1\1_combined_excel.xlsx'  # 替换为你的文件路径
df = pd.read_excel(file_path, sheet_name='Sheet1', engine='openpyxl')

# 特征选择（前93列作为特征，倒数第二列作为目标变量）
X = df.iloc[:, :93]  # 特征
y = df.iloc[:, -2]  # 目标变量

# 异常值剔除（使用Z-score方法）
from scipy import stats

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
from sklearn.feature_selection import RFE

rfe = RFE(estimator=rf_model, n_features_to_select=50)  # 选择前50个最重要的特征
X_train_selected = rfe.fit_transform(X_train_scaled, y_train)
X_test_selected = rfe.transform(X_test_scaled)

# ------------------- 2. 神经网络回归模型（MLPRegressor） -------------------

# 定义MLP回归模型
mlp_model = MLPRegressor(hidden_layer_sizes=(100, 100), max_iter=1000, random_state=42)

# 训练并评估MLP模型
mlp_model.fit(X_train_selected, y_train)
y_pred_mlp = mlp_model.predict(X_test_selected)
r2_mlp = r2_score(y_test, y_pred_mlp)
print(f'MLP回归模型 R-squared: {r2_mlp:.4f}')

# ------------------- 3. 使用CatBoost回归模型 -------------------

# 定义CatBoost回归模型
catboost_model = CatBoostRegressor(iterations=1000, depth=6, learning_rate=0.05, random_seed=42, silent=True)

# 训练并评估CatBoost模型
catboost_model.fit(X_train_selected, y_train)
y_pred_catboost = catboost_model.predict(X_test_selected)
r2_catboost = r2_score(y_test, y_pred_catboost)
print(f'CatBoost回归模型 R-squared: {r2_catboost:.4f}')


# ------------------- 4. 使用XGBoost与超参数优化 -------------------

# 超参数调优（XGBoost使用Optuna）
def objective(trial):
    params = {
        'objective': 'reg:squarederror',
        'n_estimators': trial.suggest_int('n_estimators', 100, 500),
        'learning_rate': trial.suggest_loguniform('learning_rate', 1e-3, 1e-1),
        'max_depth': trial.suggest_int('max_depth', 3, 10),
        'min_child_weight': trial.suggest_int('min_child_weight', 1, 10),
        'subsample': trial.suggest_uniform('subsample', 0.7, 1.0),
    }

    model = xgb.XGBRegressor(**params, random_state=42)
    model.fit(X_train_selected, y_train)
    y_pred = model.predict(X_test_selected)
    return r2_score(y_test, y_pred)


# 使用Optuna进行超参数优化
study = optuna.create_study(direction='maximize')
study.optimize(objective, n_trials=50)

# 打印优化后的超参数
print(f'XGBoost优化后的超参数: {study.best_params}')

# 使用最佳参数训练XGBoost模型
best_xgb_model = xgb.XGBRegressor(**study.best_params, random_state=42)
best_xgb_model.fit(X_train_selected, y_train)
y_pred_xgb_best = best_xgb_model.predict(X_test_selected)
r2_xgb_best = r2_score(y_test, y_pred_xgb_best)
print(f'优化后的XGBoost回归模型 R-squared: {r2_xgb_best:.4f}')

# ------------------- 5. 使用LightGBM回归模型 -------------------

# 定义LightGBM回归模型
lgb_model = lgb.LGBMRegressor(random_state=42)
lgb_model.fit(X_train_selected, y_train)
y_pred_lgb = lgb_model.predict(X_test_selected)
r2_lgb = r2_score(y_test, y_pred_lgb)
print(f'LightGBM回归模型 R-squared: {r2_lgb:.4f}')

# ------------------- 6. 堆叠回归（Stacking）优化 -------------------

# 更新堆叠模型，加入新模型
base_learners = [
    ('rf', RandomForestRegressor(n_estimators=100, random_state=42)),
    ('gb', GradientBoostingRegressor(n_estimators=100, random_state=42)),
    ('xgb', best_xgb_model),  # 使用优化后的XGBoost
    ('lgb', lgb.LGBMRegressor(random_state=42)),
    ('mlp', mlp_model),  # 加入MLP回归
    ('catboost', catboost_model),  # 加入CatBoost回归
]

meta_learner = LinearRegression()
stacked_model = StackingRegressor(estimators=base_learners, final_estimator=meta_learner)

# 训练堆叠模型
stacked_model.fit(X_train_selected, y_train)

# 预测
y_pred_stack = stacked_model.predict(X_test_selected)
r2_stack = r2_score(y_test, y_pred_stack)
print(f'堆叠回归优化后模型 R-squared: {r2_stack:.4f}')
