import pandas as pd
import numpy as np
import time
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, precision_score,
                             recall_score, f1_score, classification_report)

# ===================== 1. 配置参数（需根据实际情况修改） =====================
CSV_FILE_PATH = "../Feature_Select_ex/Ex3_sample.csv"  # 替换为你的CSV文件路径
K_VALUE = 5  # KNN的邻居数（可根据网格搜索调整，默认5）
RANDOM_SEED = 42  # 随机种子（保证结果可复现）
TEST_SIZE = 0.2  # 测试集占比（20%）

# ===================== 2. 读取数据并分离特征/标签 =====================
# 读取CSV文件
df = pd.read_csv(CSV_FILE_PATH)
print(f"数据总行数：{len(df)}，总列数：{len(df.columns)}")

# 分离特征（第三列到倒数第二列）和标签（最后一列）
X = df.iloc[:, 2:-1]  # 第三列索引为2，倒数第二列索引为-2
y = df.iloc[:, -1]    # 最后一列是标签

print(f"特征维度：{X.shape}，标签类别数：{len(np.unique(y))}")
print(f"标签分布：\n{y.value_counts()}")

# ===================== 3. 数据预处理（KNN对特征缩放敏感，必须标准化） =====================
scaler = StandardScaler()  # 标准化：均值0，方差1
X_scaled = scaler.fit_transform(X)

# 分割训练集/测试集
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=TEST_SIZE, random_state=RANDOM_SEED, stratify=y  # stratify保证标签分布一致
)

# ===================== 4. 训练KNN模型并统计效率 =====================
# 初始化模型
knn_model = KNeighborsClassifier(n_neighbors=K_VALUE, n_jobs=-1)  # n_jobs=-1使用所有CPU核心加速

# 训练计时
train_start = time.time()
knn_model.fit(X_train, y_train)  # KNN无显式"训练"，fit仅存储训练数据，耗时为数据存储时间
train_end = time.time()
train_time = train_end - train_start

# 预测计时
predict_start = time.time()
y_pred = knn_model.predict(X_test)
predict_end = time.time()
predict_time = predict_end - predict_start

# ===================== 5. 计算分类评估指标 =====================
# 适配多分类/二分类：多分类时用weighted平均（平衡类别不平衡）
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)  # zero_division避免无预测样本时报错
recall = recall_score(y_test, y_pred, average='weighted', zero_division=0)
f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)

# ===================== 6. 输出结果 =====================
print("\n" + "="*50)
print("KNN模型评估结果")
print("="*50)
# 效率指标
print(f"\n【训练/预测效率】")
print(f"训练耗时：{train_time:.6f} 秒（KNN无训练过程，仅为数据存储耗时）")
print(f"预测耗时：{predict_time:.6f} 秒")
print(f"单样本预测耗时：{predict_time / len(X_test):.8f} 秒/样本")

# 分类指标
print(f"\n【核心分类指标（weighted平均）】")
print(f"准确率 (Accuracy)：{accuracy:.4f}")
print(f"精确率 (Precision)：{precision:.4f}")
print(f"召回率 (Recall)：{recall:.4f}")
print(f"F1-score：{f1:.4f}")

# 详细分类报告（按类别展示）
print(f"\n【按类别详细评估报告】")
print(classification_report(y_test, y_pred, zero_division=0))