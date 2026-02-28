import pandas as pd
import numpy as np
import time
import warnings

warnings.filterwarnings('ignore')  # 屏蔽无关警告
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import SGDClassifier  # 替换SVC，适配大数据集
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score,
                             recall_score, f1_score, classification_report)
import xgboost as xgb

# ===================== 1. 配置全局参数 =====================
CSV_FILE_PATH = "../Feature_Select_ex/Ex3_sample.csv"  # 你的CSV文件路径
RANDOM_SEED = 42  # 随机种子（保证结果可复现）
TEST_SIZE = 0.2  # 测试集占比（20%）
N_FOLDS = 3  # 降低折数减少训练耗时（适配14万样本）
VERBOSE = False  # 是否打印详细日志

# 基模型参数配置（核心修复：替换SVC为SGDClassifier）
BASE_MODEL_PARAMS = {
    "knn": {"n_neighbors": 5, "n_jobs": -1},
    "svm": {  # 用SGDClassifier模拟线性SVM，支持多线程+大数据
        "loss": "hinge",  # hinge损失=线性SVM
        "penalty": "l2",
        "alpha": 0.0001,  # 正则化强度
        "max_iter": 5000,
        "n_jobs": -1,
        "random_state": RANDOM_SEED
    },
    "rf": {
        "n_estimators": 50, "max_depth": 8, "n_jobs": -1,
        "random_state": RANDOM_SEED, "verbose": 0
    },
    "xgb": {
        "n_estimators": 50, "max_depth": 6, "learning_rate": 0.1,
        "n_jobs": -1, "random_state": RANDOM_SEED, "verbosity": 0
    }
}

# ===================== 2. 数据读取与预处理 =====================
# 读取数据
df = pd.read_csv(CSV_FILE_PATH)
print(f"数据总行数：{len(df)}，总列数：{len(df.columns)}")

# 分离特征（第三列到倒数第二列）和标签（最后一列）- 转Numpy数组修复索引问题
X = df.iloc[:, 2:-1].values
y = df.iloc[:, -1].values

# 标签标准化（转为整数类型）
if not np.issubdtype(y.dtype, np.integer):
    y = pd.factorize(y)[0]
NUM_CLASS = len(np.unique(y))
print(f"特征维度：{X.shape}，标签类别数：{NUM_CLASS}")
print(f"标签分布：\n{pd.Series(y).value_counts()}")

# 填充缺失值 + 标准化
X = np.nan_to_num(X, nan=np.nanmean(X))
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 划分主训练集/测试集（分层抽样）
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=TEST_SIZE, random_state=RANDOM_SEED, stratify=y
)
# 确保所有数据都是Numpy数组
X_train = np.array(X_train)
X_test = np.array(X_test)
y_train = np.array(y_train)
y_test = np.array(y_test)


# ===================== 3. 定义堆叠集成核心函数 =====================
def train_base_models(X_train, y_train, X_test, n_folds=N_FOLDS, random_seed=RANDOM_SEED):
    """
    训练基模型，生成元特征（训练集的交叉验证预测 + 测试集的平均预测）
    """
    n_base_models = len(BASE_MODEL_PARAMS)
    meta_train = np.zeros((X_train.shape[0], n_base_models * NUM_CLASS))
    meta_test = np.zeros((X_test.shape[0], n_base_models * NUM_CLASS))
    base_models = []
    total_train_time = 0

    # 分层KFold
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=random_seed)

    # 遍历每个基模型
    for model_idx, (model_name, params) in enumerate(BASE_MODEL_PARAMS.items()):
        print(f"\n正在训练基模型：{model_name}")
        fold_test_probs = []
        fold_train_time = 0

        # 交叉验证生成训练集元特征
        for fold_idx, (train_idx, val_idx) in enumerate(skf.split(X_train, y_train)):
            X_fold_tr = X_train[train_idx]
            y_fold_tr = y_train[train_idx]
            X_fold_val = X_train[val_idx]

            # 初始化基模型（核心修复：SGDClassifier替代SVC）
            if model_name == "knn":
                model = KNeighborsClassifier(**params)
            elif model_name == "svm":
                # SGDClassifier模拟线性SVM，需额外处理概率输出
                model = SGDClassifier(**params)
            elif model_name == "rf":
                model = RandomForestClassifier(**params)
            elif model_name == "xgb":
                model = xgb.XGBClassifier(
                    objective="multi:softprob",
                    num_class=NUM_CLASS,
                    **params
                )

            # 训练折内模型并计时
            start = time.time()
            model.fit(X_fold_tr, y_fold_tr)
            fold_time = time.time() - start
            fold_train_time += fold_time

            # 生成验证集元特征（概率）- 适配不同模型的概率输出
            if model_name == "svm":
                # SGDClassifier无predict_proba，用决策函数转概率（简易版）
                val_decision = model.decision_function(X_fold_val)
                # 决策函数转概率（softmax归一化）
                val_probs = np.exp(val_decision) / np.sum(np.exp(val_decision), axis=1, keepdims=True)
            else:
                val_probs = model.predict_proba(X_fold_val)
            meta_train[val_idx, model_idx * NUM_CLASS:(model_idx + 1) * NUM_CLASS] = val_probs

            # 生成测试集折预测
            if model_name == "svm":
                test_decision = model.decision_function(X_test)
                test_probs = np.exp(test_decision) / np.sum(np.exp(test_decision), axis=1, keepdims=True)
            else:
                test_probs = model.predict_proba(X_test)
            fold_test_probs.append(test_probs)

        # 测试集元特征：取各折平均值
        meta_test[:, model_idx * NUM_CLASS:(model_idx + 1) * NUM_CLASS] = np.mean(fold_test_probs, axis=0)

        # 训练完整的基模型
        start = time.time()
        if model_name == "knn":
            full_model = KNeighborsClassifier(**params)
        elif model_name == "svm":
            full_model = SGDClassifier(**params)
        elif model_name == "rf":
            full_model = RandomForestClassifier(**params)
        elif model_name == "xgb":
            full_model = xgb.XGBClassifier(objective="multi:softprob", num_class=NUM_CLASS, **params)

        full_model.fit(X_train, y_train)
        total_train_time += fold_train_time + (time.time() - start)
        base_models.append(full_model)

    return meta_train, meta_test, base_models, total_train_time


# ===================== 4. 训练基模型并生成元特征 =====================
print("=" * 50 + "\n开始训练基模型（KNN/SVM/随机森林/XGBoost）")
start_base = time.time()
meta_train, meta_test, base_models, base_train_time = train_base_models(X_train, y_train, X_test)
base_total_time = time.time() - start_base
print(f"\n基模型总训练耗时（含交叉验证）：{base_total_time:.4f} 秒")

# ===================== 5. 训练元模型（逻辑回归） =====================
print("\n" + "=" * 50 + "\n开始训练元模型（逻辑回归）")
meta_model = LogisticRegression(
    multi_class="multinomial",
    solver="lbfgs",
    n_jobs=-1,
    random_state=RANDOM_SEED,
    max_iter=1000,
    C=1.0
)

# 训练元模型并计时
start_meta = time.time()
meta_model.fit(meta_train, y_train)
meta_train_time = time.time() - start_meta
print(f"元模型训练耗时：{meta_train_time:.4f} 秒")

# ===================== 6. 集成模型预测与效率统计 =====================
# 总训练耗时
total_train_time = base_total_time + meta_train_time

# 预测计时
start_pred = time.time()
# 用完整基模型生成测试集元特征
final_meta_test = np.zeros_like(meta_test)
for idx, model in enumerate(base_models):
    if list(BASE_MODEL_PARAMS.keys())[idx] == "svm":
        test_decision = model.decision_function(X_test)
        test_probs = np.exp(test_decision) / np.sum(np.exp(test_decision), axis=1, keepdims=True)
    else:
        test_probs = model.predict_proba(X_test)
    final_meta_test[:, idx * NUM_CLASS:(idx + 1) * NUM_CLASS] = test_probs

# 元模型最终预测
y_pred = meta_model.predict(final_meta_test)
total_pred_time = time.time() - start_pred

# ===================== 7. 计算评估指标 =====================
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
recall = recall_score(y_test, y_pred, average='weighted', zero_division=0)
f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)

# ===================== 8. 输出最终结果 =====================
print("\n" + "=" * 60)
print("堆叠集成学习模型评估结果（基模型：KNN/SVM/随机森林/XGBoost | 元模型：逻辑回归）")
print("=" * 60)

# 效率指标
print(f"\n【训练/预测效率】")
print(f"基模型训练耗时：{base_total_time:.4f} 秒")
print(f"元模型训练耗时：{meta_train_time:.4f} 秒")
print(f"集成模型总训练耗时：{total_train_time:.4f} 秒")
print(f"集成模型预测耗时：{total_pred_time:.6f} 秒")
print(f"单样本预测耗时：{total_pred_time / len(X_test):.8f} 秒/样本")

# 核心分类指标
print(f"\n【核心分类指标（weighted平均）】")
print(f"准确率 (Accuracy)：{accuracy:.4f}")
print(f"精确率 (Precision)：{precision:.4f}")
print(f"召回率 (Recall)：{recall:.4f}")
print(f"F1-score：{f1:.4f}")

# 按类别详细评估报告
print(f"\n【按类别详细评估报告】")
print(classification_report(y_test, y_pred, zero_division=0))

# 输出模型配置
print(f"\n【集成模型配置】")
print(f"基模型：{list(BASE_MODEL_PARAMS.keys())} | 元模型：逻辑回归")
print(f"交叉验证折数：{N_FOLDS} | 标签类别数：{NUM_CLASS}")
print(f"特征维度：{X_train.shape[1]} | 训练集样本数：{len(X_train)} | 测试集样本数：{len(X_test)}")