import pandas as pd
import numpy as np
import time
import xgboost as xgb  # 需先安装：pip install xgboost
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, precision_score,
                             recall_score, f1_score, classification_report)

# ===================== 1. 配置参数（需根据实际情况修改） =====================
CSV_FILE_PATH = "../Feature_Select_ex/Ex3_sample.csv"  # 替换为你的CSV文件路径
RANDOM_SEED = 42  # 随机种子（保证结果可复现）
TEST_SIZE = 0.2  # 测试集占比（20%）
# XGBoost核心参数（分类任务专用）
N_ESTIMATORS = 100  # 迭代次数（弱学习器数量）
MAX_DEPTH = 6       # 树最大深度（XGBoost默认6，控制过拟合）
LEARNING_RATE = 0.1 # 学习率（越小越稳定，需配合n_estimators）
SUBSAMPLE = 0.7     # 训练样本采样率（防止过拟合）
COLSAMPLE_BYTREE = 0.8  # 特征采样率（防止过拟合）
N_JOBS = -1         # 使用所有CPU核心加速

# ===================== 2. 读取数据并分离特征/标签 =====================
# 读取CSV文件
df = pd.read_csv(CSV_FILE_PATH)
print(f"数据总行数：{len(df)}，总列数：{len(df.columns)}")

# 分离特征（第三列到倒数第二列）和标签（最后一列）
X = df.iloc[:, 2:-1]  # 第三列索引为2，倒数第二列索引为-2
y = df.iloc[:, -1]    # 最后一列是标签

# 校验并转换标签为整数类型（XGBoost要求标签为数值型）
y = pd.factorize(y)[0] if not np.issubdtype(y.dtype, np.integer) else y
NUM_CLASS = len(np.unique(y))  # 重新计算标签类别数
OBJECTIVE = "binary:logistic" if NUM_CLASS == 2 else "multi:softmax"

# 填充缺失值（XGBoost可处理缺失值，但显式填充更稳定）
X = X.fillna(X.mean())  # 数值特征用均值填充

print(f"特征维度：{X.shape}，标签类别数：{NUM_CLASS}")
print(f"标签分布：\n{pd.Series(y).value_counts()}")

# ===================== 3. 数据预处理（XGBoost对缩放不敏感，标准化可选） =====================
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 分割训练集/测试集（分层抽样保证标签分布一致）
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=TEST_SIZE, random_state=RANDOM_SEED, stratify=y
)

# ===================== 4. 训练XGBoost模型并统计效率 =====================
# 初始化XGBoost分类器（适配全版本）
xgb_model = xgb.XGBClassifier(
    objective=OBJECTIVE,        # 任务类型：二分类/多分类
    num_class=NUM_CLASS if NUM_CLASS > 2 else None,  # 多分类时指定类别数
    n_estimators=N_ESTIMATORS,
    max_depth=MAX_DEPTH,
    learning_rate=LEARNING_RATE,
    subsample=SUBSAMPLE,
    colsample_bytree=COLSAMPLE_BYTREE,
    random_state=RANDOM_SEED,
    n_jobs=N_JOBS,              # 多线程加速
    verbosity=0,                # 0=静默，1=打印训练信息
    eval_metric="mlogloss" if NUM_CLASS > 2 else "logloss"  # 评估指标
)

# 训练计时（XGBoost训练耗时与迭代次数、样本量正相关）
train_start = time.time()
# 移除不兼容的early_stopping_rounds参数（核心修复点）
xgb_model.fit(
    X_train, y_train,
    eval_set=[(X_test, y_test)],  # 监控测试集指标（可选）
    verbose=False  # 关闭训练过程打印
)
train_end = time.time()
train_time = train_end - train_start

# 预测计时
predict_start = time.time()
y_pred = xgb_model.predict(X_test)
predict_end = time.time()
predict_time = predict_end - predict_start

# ===================== 5. 计算分类评估指标 =====================
# 适配多分类/二分类：weighted平均平衡类别不平衡
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
recall = recall_score(y_test, y_pred, average='weighted', zero_division=0)
f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)

# ===================== 6. 输出结果 =====================
print("\n" + "="*50)
print("XGBoost模型评估结果")
print("="*50)
# 效率指标
print(f"\n【训练/预测效率】")
print(f"训练耗时：{train_time:.4f} 秒（与迭代次数、样本量强相关）")
print(f"预测耗时：{predict_time:.6f} 秒")
print(f"单样本预测耗时：{predict_time / len(X_test):.8f} 秒/样本")

# 核心分类指标
print(f"\n【核心分类指标（weighted平均）】")
print(f"准确率 (Accuracy)：{accuracy:.4f}")
print(f"精确率 (Precision)：{precision:.4f}")
print(f"召回率 (Recall)：{recall:.4f}")
print(f"F1-score：{f1:.4f}")

# 按类别详细评估报告
print(f"\n【按类别详细评估报告】")
print(classification_report(y_test, y_pred, zero_division=0))

# 可选：输出特征重要性（XGBoost核心优势，分析关键特征）
print(f"\n【Top 10 重要特征（按贡献度排序）】")
feature_names = X.columns  # 特征名
feature_importance = xgb_model.feature_importances_
# 按重要性排序
sorted_idx = np.argsort(feature_importance)[-10:]
for idx in sorted_idx:
    print(f"{feature_names[idx]}: {feature_importance[idx]:.4f}")

# 输出XGBoost关键参数
print(f"\n【XGBoost模型参数】")
print(f"迭代次数：{N_ESTIMATORS}，树最大深度：{MAX_DEPTH}，学习率：{LEARNING_RATE}")
print(f"任务类型：{'二分类' if NUM_CLASS == 2 else f'多分类（{NUM_CLASS}类）'}")