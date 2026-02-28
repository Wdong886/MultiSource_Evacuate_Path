import os
import pandas as pd
import math


# 定义计算距离误差和方向误差的函数
def calculate_errors(row):
    if pd.notna(row['Estimated X']) and pd.notna(row['Estimated Y']):
        pos_x = row['pos_x']
        pos_y = row['pos_y']
        est_x = row['Estimated X']
        est_y = row['Estimated Y']

        # 计算距离误差
        dis_error = math.sqrt((pos_x - est_x) ** 2 + (pos_y - est_y) ** 2)

        # 计算方向误差
        dir_error = math.atan2(est_y - pos_y, est_x - pos_x) - math.atan2(pos_y, pos_x)

        return dis_error, dir_error
    else:
        return None, None


# 设置文件夹路径
folder_path = r'D:\博士\IMU定位\final\PersonDeadReckoning\data\EstimatedPositions'  # 替换为你的文件夹路径
outputdir_path=r'D:\博士\IMU定位\final\PersonDeadReckoning\data\EstimatedPositions_error'
# 遍历文件夹中的所有 Excel 文件
for filename in os.listdir(folder_path):
    if filename.endswith('.xlsx'):  # 只处理 .xlsx 文件
        file_path = os.path.join(folder_path, filename)

        # 读取 Excel 文件
        df = pd.read_excel(file_path, sheet_name='Sheet1', engine='openpyxl')

        # 应用计算函数并增加新列
        df[['dis_error', 'dir_error']] = df.apply(calculate_errors, axis=1, result_type='expand')

        # 保存为新的 Excel 文件，文件名为原始文件名 + 'error'
        output_file_path = os.path.join(outputdir_path, f"{os.path.splitext(filename)[0]}_error.xlsx")
        df.to_excel(output_file_path, index=False)

        print(f"计算结果已保存到 {output_file_path}")
