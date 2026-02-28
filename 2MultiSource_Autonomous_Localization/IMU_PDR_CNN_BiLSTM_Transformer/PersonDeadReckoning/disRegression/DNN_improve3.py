import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization, LeakyReLU
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

# ------------------- 1. 数据加载与预处理 -------------------
file_path = r'D:\博士\IMU定位\final\PersonDeadReckoning\data\1\1_combined_excel.xlsx'  # 替换为你的文件路径
df = pd.read_excel(file_path, sheet_name='Sheet1', engine='openpyxl')

X = df.iloc[:, :90]  # 特征
y = df.iloc[:, -2]   # 目标变量

from scipy import stats
z_scores = np.abs(stats.zscore(X))
X = X[(z_scores < 3).all(axis=1)]
y = y[X.index]  # 对应的y也要删去

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ------------------- 2. 构建优化后的深度神经网络 -------------------
model = Sequential()

model.add(Dense(1024, input_dim=X_train_scaled.shape[1]))
model.add(LeakyReLU(alpha=0.1))  # 使用LeakyReLU激活函数
model.add(Dropout(0.3))  # 减少Dropout率
model.add(BatchNormalization())

model.add(Dense(512))
model.add(LeakyReLU(alpha=0.1))  # 使用LeakyReLU激活函数
model.add(Dropout(0.3))  # 减少Dropout率
model.add(BatchNormalization())

model.add(Dense(256))
model.add(LeakyReLU(alpha=0.1))  # 使用LeakyReLU激活函数
model.add(Dropout(0.3))  # 减少Dropout率
model.add(BatchNormalization())

model.add(Dense(1))

# ------------------- 3. 编译和训练模型 -------------------
optimizer = Adam(learning_rate=0.0001)  # 将学习率进一步减小

model.compile(optimizer=optimizer, loss='mean_squared_error', metrics=['mae'])

early_stopping = EarlyStopping(monitor='val_loss', patience=100, restore_best_weights=True)
lr_scheduler = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=20, min_lr=1e-6)

history = model.fit(X_train_scaled, y_train, epochs=1000, batch_size=32, validation_data=(X_test_scaled, y_test),
                    verbose=1, callbacks=[early_stopping, lr_scheduler])

# ------------------- 4. 预测与评估 -------------------
y_pred_dnn = model.predict(X_test_scaled)
r2_dnn = r2_score(y_test, y_pred_dnn)
print(f'优化后的深度神经网络回归模型 R-squared: {r2_dnn:.4f}')
