import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization, ELU
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

# ------------------- 1. 数据加载与预处理 -------------------
# 加载数据
file_path = r'D:\博士\IMU定位\final\PersonDeadReckoning\data\1\1_combined_excel.xlsx'  # 替换为你的文件路径
df = pd.read_excel(file_path, sheet_name='Sheet1', engine='openpyxl')

# 特征选择（前93列作为特征，倒数第二列作为目标变量）
X = df.iloc[:, :90]  # 特征
y = df.iloc[:, -2]   # 目标变量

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

# ------------------- 2. 构建优化后的深度神经网络（DNN）模型 -------------------

model = Sequential()

# 第一层：输入层 + 隐藏层 + BatchNormalization + ELU激活函数
model.add(Dense(1024, input_dim=X_train_scaled.shape[1]))
model.add(ELU())  # 使用ELU激活函数
model.add(Dropout(0.4))  # 增加Dropout，防止过拟合
model.add(BatchNormalization())

# 第二层：隐藏层
model.add(Dense(512))
model.add(ELU())  # 使用ELU激活函数
model.add(Dropout(0.4))  # 增加Dropout
model.add(BatchNormalization())

# 第三层：隐藏层
model.add(Dense(256))
model.add(ELU())  # 使用ELU激活函数
model.add(Dropout(0.4))  # 增加Dropout
model.add(BatchNormalization())

# 第四层：隐藏层
model.add(Dense(128))
model.add(ELU())  # 使用ELU激活函数
model.add(Dropout(0.4))  # 增加Dropout
model.add(BatchNormalization())

# 输出层：单一节点用于回归
model.add(Dense(1))

# ------------------- 3. 编译和训练模型 -------------------

# 使用 Adam 优化器，设置学习率
optimizer = Adam(learning_rate=0.001)

# 编译模型，设置损失函数和评估指标
model.compile(optimizer=optimizer, loss='mean_squared_error', metrics=['mae'])

# 使用早期停止（EarlyStopping）和学习率衰减（ReduceLROnPlateau）
early_stopping = EarlyStopping(monitor='val_loss', patience=50, restore_best_weights=True)
lr_scheduler = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=20, min_lr=1e-6)

# 训练模型
history = model.fit(X_train_scaled, y_train, epochs=500, batch_size=64, validation_data=(X_test_scaled, y_test),
                    verbose=1, callbacks=[early_stopping, lr_scheduler])

# ------------------- 4. 预测与评估 -------------------

# 预测
y_pred_dnn = model.predict(X_test_scaled)

# 评估模型
r2_dnn = r2_score(y_test, y_pred_dnn)
print(f'优化后的深度神经网络回归模型 R-squared: {r2_dnn:.4f}')
