import pandas as pd
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score

# 加载数据
file_path = r'D:\博士\IMU定位\final\PersonDeadReckoning\data\1\1_combined_excel.xlsx'  # 替换为你的文件路径
df = pd.read_excel(file_path, sheet_name='Sheet1', engine='openpyxl')

# 特征选择（前93列作为特征，倒数第二列作为目标变量）
X = df.iloc[:, :93]  # 特征
y = df.iloc[:, -2]   # 目标变量

# 数据分割（80%训练集，20%测试集）
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 特征标准化（可选，但通常可以提高模型性能）
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 构建神经网络模型
model_nn = Sequential()
model_nn.add(Dense(64, input_dim=X_train_scaled.shape[1], activation='relu'))  # 输入层，64个神经元
model_nn.add(Dense(32, activation='relu'))  # 隐藏层，32个神经元
model_nn.add(Dense(1))  # 输出层，1个神经元

# 编译模型
model_nn.compile(optimizer='adam', loss='mse')

# 训练模型
model_nn.fit(X_train_scaled, y_train, epochs=200, batch_size=32, verbose=1)

# 预测
y_pred_nn = model_nn.predict(X_test_scaled)

# 评估模型的R平方值
r2_nn = r2_score(y_test, y_pred_nn)
print(f'神经网络回归模型 R-squared: {r2_nn:.4f}')
