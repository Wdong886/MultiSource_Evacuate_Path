import pandas as pd
import numpy as np
import time
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC  # SVM分类器
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, precision_score,
                             recall_score, f1_score, classification_report)

# ===================== 1. 配置参数（需根据实际情况修改） =====================
CSV_FILE_PATH = "../Feature_Select_ex/Ex3_sample.csv"  # 替换为你的CSV文件路径
RANDOM_SEED = 42  # 随机种子（保证结果可复现）
TEST_SIZE = 0.2  # 测试集占比（20%）
# SVM核心参数（可根据数据调整）
SVM_KERNEL = "rbf"  # 核函数：rbf(高斯核)/linear(线性核)/poly(多项式核)/sigmoid
SVM_C = 1.0  # 正则化强度（C越小，正则化越强，避免过拟合）
SVM_GAMMA = "scale"  # 核函数系数（scale=1/(n_features*X.var())，auto=1/n_features）

# ===================== 2. 读取数据并分离特征/标签 =====================
# 读取CSV文件
df = pd.read_csv(CSV_FILE_PATH)
print(f"数据总行数：{len(df)}，总列数：{len(df.columns)}")

# 分离特征（第三列到倒数第二列）和标签（最后一列）
X = df.iloc[:, 2:-1]  # 第三列索引为2，倒数第二列索引为-2
y = df.iloc[:, -1]    # 最后一列是标签

print(f"特征维度：{X.shape}，标签类别数：{len(np.unique(y))}")
print(f"标签分布：\n{y.value_counts()}")

# ===================== 3. 数据预处理（SVM对特征缩放敏感，必须标准化） =====================
# 填充缺失值（SVM无法处理缺失值，可选均值/中位数填充）
X = X.fillna(X.mean())  # 数值特征用均值填充，分类特征需单独处理（如众数）
scaler = StandardScaler()  # 标准化：均值0，方差1（SVM核心预处理步骤）
X_scaled = scaler.fit_transform(X)

# 分割训练集/测试集（分层抽样保证标签分布一致）
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=TEST_SIZE, random_state=RANDOM_SEED, stratify=y
)

# ===================== 4. 训练SVM模型并统计效率 =====================
# 初始化SVM模型（根据数据规模选择核函数：大数据集建议用linear核）
# verbose=1打印训练过程，probability=False关闭概率估计（加速训练）
svm_model = SVC(
    kernel=SVM_KERNEL,
    C=SVM_C,
    gamma=SVM_GAMMA,
    random_state=RANDOM_SEED,
    verbose=0,  # 0=静默，1=打印训练信息
    probability=False  # 若需概率预测设为True，会增加耗时
)

# 训练计时（SVM有显式训练过程，耗时远高于KNN）
train_start = time.time()
svm_model.fit(X_train, y_train)
train_end = time.time()
train_time = train_end - train_start

# 预测计时
predict_start = time.time()
y_pred = svm_model.predict(X_test)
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
print("SVM模型评估结果")
print("="*50)
# 效率指标
print(f"\n【训练/预测效率】")
print(f"训练耗时：{train_time:.4f} 秒（SVM训练为核心耗时，与数据量/核函数强相关）")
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

# 可选：输出SVM关键参数
print(f"\n【SVM模型参数】")
print(f"核函数：{SVM_KERNEL}，正则化系数C：{SVM_C}，gamma：{SVM_GAMMA}")
if SVM_KERNEL == "linear":
    print(f"线性SVM支持向量数：{len(svm_model.support_)}")
else:
    print(f"非线性SVM支持向量数：{len(svm_model.support_)}")