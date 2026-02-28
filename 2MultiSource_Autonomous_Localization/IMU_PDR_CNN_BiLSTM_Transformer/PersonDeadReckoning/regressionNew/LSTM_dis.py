import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Masking
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.optimizers import Adam
from tensorflow.keras import backend as K


# 1. 读取数据
file_name=r'D:\博士\IMU定位\final\PersonDeadReckoning\data\EstimatedPositions_error\dan_bag2_EstimatedPositions_error.xlsx'
data = pd.read_excel(file_name, sheet_name='Sheet1', engine='openpyxl')


# 2. 检查缺失值，并删除或填充缺失值
if data.isna().sum().any():
    data = data.dropna()  # 或者用 data.fillna(method='ffill') 填充

# 3. 提取特征和目标变量
X = data.iloc[:, 2:28].values  # 特征列
y = data['dis_error'].values  # 目标列

# 4. 特征标准化
scaler = StandardScaler()
X = scaler.fit_transform(X)  # 整体标准化

# 5. 构建时序数据
sequences = []
y_sequences = []

# 遍历数据，创建每条记录的时序数据
for i in range(1, len(data)):
    if not pd.isna(y[i]):  # 只有当dis_error存在时才处理
        sequence = X[:i, :]  # 从第1行到第i行
        sequences.append(sequence)
        y_sequences.append(y[i])  # 对应的dis_error值

# 6. 填充或截断序列，使得所有序列长度一致
sequences_padded = pad_sequences(sequences, padding='post', dtype='float32')

# 7. 特征标准化
sequences_padded = np.array([scaler.fit_transform(seq) for seq in sequences_padded])

# 8. 将数据拆分为训练集和测试集
train_size = int(0.8 * len(sequences_padded))  # 80%的数据用于训练
X_train, X_test = sequences_padded[:train_size], sequences_padded[train_size:]
y_train, y_test = np.array(y_sequences[:train_size]), np.array(y_sequences[train_size:])

# 9. 定义 R² 计算函数
def r2_score(y_true, y_pred):
    SS_res = K.sum(K.square(y_true - y_pred))  # 残差平方和
    SS_tot = K.sum(K.square(y_true - K.mean(y_true)))  # 总平方和
    return 1 - SS_res / (SS_tot + K.epsilon())  # 加入 epsilon 防止除零错误

# 10. 构建 LSTM 模型
model = Sequential([
    Masking(mask_value=0., input_shape=(X_train.shape[1], X_train.shape[2])),
    LSTM(64, activation='relu', return_sequences=False),
    Dense(1)  # 输出 1 个连续值
])

# 11. 编译模型，使用 R² 作为评估指标
model.compile(optimizer=Adam(learning_rate=0.0001),
              loss='mean_absolute_error',
              metrics=[r2_score])  # 额外添加 R² 评估

# 12. 训练模型
model.fit(X_train, y_train, epochs=20, batch_size=32, validation_data=(X_test, y_test))

# 13. 评估模型
loss, r2 = model.evaluate(X_test, y_test)
print(f'Model loss: {loss}')
print(f'Model R2: {r2:.4f}')  # 输出 R² 值
