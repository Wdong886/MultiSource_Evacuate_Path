import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import tensorflow as tf
from keras.models import Model
from keras.layers import Input, Conv1D, MaxPooling1D, Dropout, BatchNormalization, Bidirectional, LSTM, \
    GlobalAveragePooling1D, GlobalMaxPooling1D, Concatenate, Dense
from sklearn.metrics import r2_score

# 数据路径和参数
folder_path = '../data/bag'
sequence_length = 200

# 数据加载与序列化
all_data = []
all_targets = []

for file_name in os.listdir(folder_path):
    if file_name.endswith('.xlsx'):
        file_path = os.path.join(folder_path, file_name)
        df = pd.read_excel(file_path, engine='openpyxl')
        # 选择特征列（根据实际需要调整列索引）
        features = df.iloc[:, [2, 3, 4, 14, 15, 16, 20, 21, 22, 23, 24, 25, 26, 27]].values.astype(float)
        targets = df.iloc[:, -2].values.astype(float)
        # 分割成长度为 sequence_length 的序列
        for i in range(0, len(features), sequence_length):
            if i + sequence_length <= len(features):
                all_data.append(features[i:i + sequence_length])
                all_targets.append(targets[i + sequence_length - 1])

# 转换成 NumPy 数组
X = np.array(all_data)
y = np.array(all_targets)
print("------------------------")
print("样本数:", len(y))
print("------------------------")

# 目标变量归一化
y_scaler = StandardScaler()
y = y_scaler.fit_transform(y.reshape(-1, 1)).flatten()
# 特征标准化
scaler = StandardScaler()
num_features = X.shape[2]
X = X.reshape(-1, num_features)
X = scaler.fit_transform(X)
X = X.reshape(-1, sequence_length, num_features)


# 划分训练集和验证集
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

import tensorflow as tf
from keras.models import Model
from keras.layers import Input, Conv1D, MaxPooling1D, Dropout, BatchNormalization, MultiHeadAttention, Add, \
    LayerNormalization, GlobalAveragePooling1D, GlobalMaxPooling1D, Concatenate, Dense


def build_model_scheme_2(input_shape):
    inputs = Input(shape=input_shape)

    # CNN 层
    x = Conv1D(64, kernel_size=3, padding='same', activation='relu')(inputs)
    x = BatchNormalization()(x)
    x = Conv1D(128, kernel_size=3, padding='same', activation='relu')(x)
    x = BatchNormalization()(x)
    x = MaxPooling1D(pool_size=2)(x)
    x = Dropout(0.4)(x)

    # Transformer 模块
    attn_output = MultiHeadAttention(num_heads=8, key_dim=64)(x, x)
    x = LayerNormalization()(Add()([x, attn_output]))

    # 前馈网络（用于调整维度）
    ffn = Dense(512, activation='gelu')(x)
    ffn = Dense(x.shape[-1])(ffn)
    x = LayerNormalization()(Add()([x, ffn]))

    # 多尺度特征融合
    gap = GlobalAveragePooling1D()(x)
    gmp = GlobalMaxPooling1D()(x)
    x = Concatenate()([gap, gmp])

    # 输出层
    outputs = Dense(1, kernel_initializer='he_normal',
                    bias_initializer=tf.keras.initializers.Constant(5.0))(x)
    return Model(inputs, outputs)


model_scheme_2 = build_model_scheme_2((sequence_length, num_features))
optimizer = tf.keras.optimizers.Adam(learning_rate=0.0005)
model_scheme_2.compile(optimizer=optimizer, loss='mse', metrics=['mae'])

# 回调函数
from keras.callbacks import ReduceLROnPlateau, EarlyStopping

early_stopping = EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True, verbose=1)
reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-6, verbose=1)


# 训练与评估
history_2 = model_scheme_2.fit(X_train, y_train,
                               validation_data=(X_val, y_val),
                               epochs=500,
                               batch_size=32,
                               callbacks=[early_stopping, reduce_lr],
                               verbose=1)


# 模型评估
loss, mae = model_scheme_2.evaluate(X_val, y_val, verbose=0)
# 预测 & 反归一化
y_pred = model_scheme_2.predict(X_val)
y_pred = y_scaler.inverse_transform(y_pred)
y_val = y_scaler.inverse_transform(y_val.reshape(-1, 1))

# 计算 R² 值
r2 = r2_score(y_val, y_pred)
print(f'CNN_Transformer 验证集 MSE: {loss:.4f}, MAE: {mae:.4f}')
print(f'验证集 R2 值: {r2:.4f}')
