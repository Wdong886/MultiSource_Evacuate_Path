import pandas as pd
import numpy as np
import time
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier  # 随机森林分类器
from sklearn.preprocessing import StandardScaler  # 随机森林对缩放不敏感，可选保留
from sklearn.metrics import (accuracy_score, precision_score,
                             recall_score, f1_score, classification_report)

# ===================== 1. 配置参数（需根据实际情况修改） =====================
CSV_FILE_PATH = "../Feature_Select_ex/Ex3_sample.csv"  # 替换为你的CSV文件路径
RANDOM_SEED = 42  # 随机种子（保证结果可复现）
TEST_SIZE = 0.2  # 测试集占比（20%）
# 随机森林核心参数
N_ESTIMATORS = 100  # 决策树数量（越多效果越好，但耗时增加）
MAX_DEPTH = None    # 树最大深度（None=不限制，可设数值如10/20避免过拟合）
MIN_SAMPLES_SPLIT = 2  # 节点分裂最小样本数
MIN_SAMPLES_LEAF = 1   # 叶节点最小样本数
N_JOBS = -1  # 使用所有CPU核心加速训练/预测

# ===================== 2. 读取数据并分离特征/标签 =====================
# 读取CSV文件
df = pd.read_csv(CSV_FILE_PATH)
print(f"数据总行数：{len(df)}，总列数：{len(df.columns)}")

# 分离特征（第三列到倒数第二列）和标签（最后一列）
X = df.iloc[:, 2:-1]  # 第三列索引为2，倒数第二列索引为-2
y = df.iloc[:, -1]    # 最后一列是标签

# 填充缺失值（随机森林可处理少量缺失值，但建议显式填充）
X = X.fillna(X.mean())  # 数值特征用均值填充，分类特征用众数填充

print(f"特征维度：{X.shape}，标签类别数：{len(np.unique(y))}")
print(f"标签分布：\n{y.value_counts()}")

# ===================== 3. 数据预处理（随机森林对缩放不敏感，标准化可选） =====================
# 注：随机森林基于决策树，无需标准化；若保留标准化，不影响结果（仅增加少量耗时）
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 分割训练集/测试集（分层抽样保证标签分布一致）
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=TEST_SIZE, random_state=RANDOM_SEED, stratify=y
)

# ===================== 4. 训练随机森林模型并统计效率 =====================
# 初始化随机森林模型
rf_model = RandomForestClassifier(
    n_estimators=N_ESTIMATORS,
    max_depth=MAX_DEPTH,
    min_samples_split=MIN_SAMPLES_SPLIT,
    min_samples_leaf=MIN_SAMPLES_LEAF,
    random_state=RANDOM_SEED,
    n_jobs=N_JOBS,  # 多线程加速
    verbose=0  # 0=静默，1=打印训练进度
)

# 训练计时（随机森林训练耗时与树数量、样本量正相关）
train_start = time.time()
rf_model.fit(X_train, y_train)
train_end = time.time()
train_time = train_end - train_start

# 预测计时
predict_start = time.time()
y_pred = rf_model.predict(X_test)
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
print("随机森林模型评估结果")
print("="*50)
# 效率指标
print(f"\n【训练/预测效率】")
print(f"训练耗时：{train_time:.4f} 秒（与决策树数量、样本量强相关）")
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

# 可选：输出特征重要性（随机森林独有的优势，分析关键特征）
print(f"\n【Top 10 重要特征（按贡献度排序）】")
feature_names = X.columns  # 特征名
feature_importance = rf_model.feature_importances_
# 按重要性排序
sorted_idx = np.argsort(feature_importance)[-10:]
for idx in sorted_idx:
    print(f"{feature_names[idx]}: {feature_importance[idx]:.4f}")

# 输出随机森林关键参数
print(f"\n【随机森林模型参数】")
print(f"决策树数量：{N_ESTIMATORS}，最大树深度：{MAX_DEPTH}，CPU核心数：{N_JOBS}")