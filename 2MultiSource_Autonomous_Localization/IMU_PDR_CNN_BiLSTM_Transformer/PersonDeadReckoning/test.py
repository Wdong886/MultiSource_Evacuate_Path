import pandas as pd
import math

# 读取 Excel 文件
file_path = r'C:\Users\wdong\Desktop\test22.xlsx'  # 替换为你的文件路径
df = pd.read_excel(file_path, sheet_name='Sheet1', engine='openpyxl')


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


# 应用计算函数并增加新列
df[['dis_error', 'dir_error']] = df.apply(calculate_errors, axis=1, result_type='expand')

# 保存为新的 Excel 文件
output_file_path = r'C:\Users\wdong\Desktop\test22_with_errors.xlsx'  # 新文件的路径
df.to_excel(output_file_path, index=False)

print(f"计算结果已保存到 {output_file_path}")