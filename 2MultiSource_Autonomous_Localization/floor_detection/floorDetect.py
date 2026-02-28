# 导入必要库
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter, find_peaks
import warnings
import os

# 抑制无关警告
warnings.filterwarnings('ignore')

# --------------------------
# 1. 数据解析：读取四个独立CSV文件
# --------------------------
def parse_separate_csv(acc_path, gyro_path, mag_path, pres_path):
    """
    解析加速度计、陀螺仪、磁力计、气压计CSV数据
    CSV列要求：
    加速度计：app_ts, acc_x, acc_y, acc_z
    陀螺仪：app_ts, gyr_x, gyr_y, gyr_z
    磁力计：app_ts, mag_x, mag_y, mag_z
    气压计：app_ts, pres
    """
    # 读取加速度
    try:
        df_acc = pd.read_csv(acc_path)
        acc_cols = ['app_ts', 'acc_x', 'acc_y', 'acc_z']
        if not all(c in df_acc.columns for c in acc_cols):
            raise ValueError(f'加速度文件必须包含{acc_cols}')
        df_acc = df_acc[acc_cols].sort_values('app_ts').reset_index(drop=True)
    except Exception as e:
        raise RuntimeError(f'读取加速度失败：{e}')

    # 读取陀螺仪
    try:
        df_gyro = pd.read_csv(gyro_path)
        gyro_cols = ['app_ts', 'gyr_x', 'gyr_y', 'gyr_z']
        if not all(c in df_gyro.columns for c in gyro_cols):
            raise ValueError(f'陀螺仪文件必须包含{gyro_cols}')
        df_gyro = df_gyro[gyro_cols].sort_values('app_ts').reset_index(drop=True)
    except Exception as e:
        raise RuntimeError(f'读取陀螺仪失败：{e}')

    # 读取磁力计
    try:
        df_mag = pd.read_csv(mag_path)
        if 'app_ts' not in df_mag.columns:
            raise ValueError('磁力计必须包含app_ts')
        df_mag = df_mag.sort_values('app_ts').reset_index(drop=True)
    except Exception as e:
        raise RuntimeError(f'读取磁力计失败：{e}')

    # 读取气压计
    try:
        df_pres = pd.read_csv(pres_path)
        pres_cols = ['app_ts', 'pres']
        if not all(c in df_pres.columns for c in pres_cols):
            raise ValueError(f'气压计必须包含{pres_cols}')
        df_pres = df_pres[pres_cols].sort_values('app_ts').reset_index(drop=True)
    except Exception as e:
        raise RuntimeError(f'读取气压计失败：{e}')

    # 时间对齐
    t_min = max(df_pres.app_ts.min(), df_acc.app_ts.min(), df_gyro.app_ts.min())
    t_max = min(df_pres.app_ts.max(), df_acc.app_ts.max(), df_gyro.app_ts.max())

    df_pres = df_pres[(df_pres.app_ts >= t_min) & (df_pres.app_ts <= t_max)]
    df_acc = df_acc[(df_acc.app_ts >= t_min) & (df_acc.app_ts <= t_max)]
    df_gyro = df_gyro[(df_gyro.app_ts >= t_min) & (df_gyro.app_ts <= t_max)]
    df_mag = df_mag[(df_mag.app_ts >= t_min) & (df_mag.app_ts <= t_max)]

    return df_pres, df_acc, df_gyro, df_mag

# --------------------------
# 2. IMU动作验证：上下楼判断
# --------------------------
def get_imu_features(df_acc, df_gyro, target_ts, direction, window=0.5):
    acc_win = df_acc[(df_acc.app_ts >= target_ts - window) & (df_acc.app_ts <= target_ts + window)]
    gyro_win = df_gyro[(df_gyro.app_ts >= target_ts - window) & (df_gyro.app_ts <= target_ts + window)]

    if len(acc_win) < 3 or len(gyro_win) < 3:
        return len(acc_win) + len(gyro_win) > 3

    # 加速度平滑
    acc_z = savgol_filter(acc_win.acc_z, 3, 1)
    if direction == 'up':
        has_acc = len(find_peaks(acc_z, height=10.0)[0]) > 0
    else:
        has_acc = len(find_peaks(-acc_z, height=0.3)[0]) > 0

    # 陀螺仪俯仰角
    gyro_y = savgol_filter(gyro_win.gyr_y, 3, 1)
    pitch = np.rad2deg(gyro_y)
    if direction == 'up':
        has_gyro = (pitch > 1.0).any()
    else:
        has_gyro = (pitch < -3.0).any()

    return has_acc or has_gyro

# --------------------------
# 3. 楼层检测主逻辑
# --------------------------
def detect_floors(df_pres, df_acc, df_gyro, pressure_threshold=0.25):
    # 初始基准
    init = df_pres.iloc[:10]
    base_p = init.pres.mean()
    base_t = init.app_ts.iloc[-1]

    # 气压平滑
    df_pres['pres_smoothed'] = savgol_filter(df_pres.pres, 7, 2)

    current_floor = 1
    floors = [1]
    times = [base_t]
    changes = [0.0]
    base_hist = [(base_t, base_p)]
    last_t = base_t
    interval = 1.2

    for _, row in df_pres.iloc[10:].iterrows():
        t = row.app_ts
        p = row.pres_smoothed
        dp = base_p - p

        if t - last_t < interval:
            continue

        if abs(dp) >= pressure_threshold:
            direct = 'up' if dp > 0 else 'down'
            if get_imu_features(df_acc, df_gyro, t, direct):
                current_floor += 1 if direct == 'up' else -1
                floors.append(current_floor)
                times.append(t)
                changes.append(round(dp, 3))
                base_p = p
                base_hist.append((t, base_p))
                last_t = t
                print(f'到达 {current_floor} 层，{direct}，气压差 {dp:.3f} mbar')

    return {
        'confirmed_floors': floors,
        'confirmed_moments': times,
        'confirmed_changes': changes,
        'baseline_history': base_hist,
        'final_floor': current_floor,
        'total_changes': len(floors)-1
    }

# --------------------------
# 4. 绘图：4张独立图，保存WMF矢量格式
# --------------------------
def plot_results(df_pres, df_acc, df_gyro, result, save_dir="楼层检测结果_WMF", dpi=300):
    plt.rcParams.update({
        'font.family': ['SimSun', 'Times New Roman'],
        'axes.unicode_minus': False,
        'figure.titlesize': 24,
        'axes.titlesize': 20,
        'axes.labelsize': 18,
        'xtick.labelsize': 16,
        'ytick.labelsize': 16,
        'legend.fontsize': 14,
    })
    plt.ioff()

    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    floors = result['confirmed_floors']
    moments = result['confirmed_moments']
    changes = result['confirmed_changes']
    base_hist = result['baseline_history']
    threshold = 0.25

    # ===================== 图1：气压变化 =====================
    fig1, ax1 = plt.subplots(figsize=(16,8))
    ax1.plot(df_pres.app_ts, df_pres.pres, 'lightgray', lw=1, label='原始气压')
    ax1.plot(df_pres.app_ts, df_pres.pres_smoothed, 'blue', lw=1.5, label='平滑气压')
    bt, bp = zip(*base_hist)
    ax1.step(bt, bp, 'g', where='post', lw=2, label='基准气压')
    for t, p in base_hist:
        ax1.axhline(p+threshold, c='r', ls='--', alpha=0.3)
        ax1.axhline(p-threshold, c='r', ls='--', alpha=0.3)
    for i in range(1, len(floors)):
        t = moments[i]
        f = floors[i]
        dp = changes[i]
        pv = df_pres[df_pres.app_ts>=t].pres_smoothed.iloc[0]
        ax1.scatter(t, pv, c='r', s=100)
        ax1.text(t, pv+0.2, f'{f}层\nΔP={dp:.3f}', ha='center', c='r', fontweight='bold')
    ax1.set_title('气压变化曲线', fontweight='bold')
    ax1.set_ylabel('气压 (mbar)', fontweight='bold')
    ax1.set_xlabel('时间 (s)', fontweight='bold')
    ax1.legend()
    ax1.grid(alpha=0.3)
    fig1.savefig(os.path.join(save_dir, '1_气压变化曲线.wmf'), format='wmf', bbox_inches='tight', facecolor='w')
    fig1.savefig(os.path.join(save_dir, '1_气压变化曲线.png'), dpi=dpi, bbox_inches='tight', facecolor='w')
    plt.close(fig1)

    # ===================== 图2：垂直加速度 =====================
    fig2, ax2 = plt.subplots(figsize=(16,8))
    acc_z = savgol_filter(df_acc.acc_z, 3, 1)
    ax2.plot(df_acc.app_ts, acc_z, 'orange', lw=1.5, label='垂直加速度')
    ax2.axhline(10.0, c='r', ls='--', alpha=0.5, label='上楼阈值')
    ax2.axhline(9.5, c='blue', ls='--', alpha=0.5, label='下楼阈值')
    ax2.axhline(9.8, c='k', ls='-', alpha=0.3, label='标准重力')
    for t in moments[1:]:
        idx = df_acc[df_acc.app_ts>=t].index[0]
        ax2.scatter(t, acc_z[idx], c='r', s=80)
    ax2.set_title('垂直加速度曲线', fontweight='bold')
    ax2.set_ylabel('加速度 (m/s²)', fontweight='bold')
    ax2.set_xlabel('时间 (s)', fontweight='bold')
    ax2.legend()
    ax2.grid(alpha=0.3)
    fig2.savefig(os.path.join(save_dir, '2_垂直加速度曲线.wmf'), format='wmf', bbox_inches='tight', facecolor='w')
    fig2.savefig(os.path.join(save_dir, '2_垂直加速度曲线.png'), dpi=dpi, bbox_inches='tight', facecolor='w')
    plt.close(fig2)

    # ===================== 图3：俯仰角速度 =====================
    fig3, ax3 = plt.subplots(figsize=(16,8))
    gyro_y = savgol_filter(df_gyro.gyr_y, 3, 1)
    pitch = np.rad2deg(gyro_y)
    ax3.plot(df_gyro.app_ts, pitch, 'g', lw=1.5, label='俯仰角速度')
    ax3.axhline(1.0, c='r', ls='--', alpha=0.5, label='上楼阈值')
    ax3.axhline(-3.0, c='blue', ls='--', alpha=0.5, label='下楼阈值')
    ax3.axhline(0, c='k', ls='-', alpha=0.3)
    for t in moments[1:]:
        idx = df_gyro[df_gyro.app_ts>=t].index[0]
        ax3.scatter(t, pitch[idx], c='r', s=80)
    ax3.set_title('俯仰角速度曲线', fontweight='bold')
    ax3.set_ylabel('俯仰角速度 (°/s)', fontweight='bold')
    ax3.set_xlabel('时间 (s)', fontweight='bold')
    ax3.legend()
    ax3.grid(alpha=0.3)
    fig3.savefig(os.path.join(save_dir, '3_俯仰角速度曲线.wmf'), format='wmf', bbox_inches='tight', facecolor='w')
    fig3.savefig(os.path.join(save_dir, '3_俯仰角速度曲线.png'), dpi=dpi, bbox_inches='tight', facecolor='w')
    plt.close(fig3)

    # ===================== 图4：楼层轨迹 =====================
    fig4, ax4 = plt.subplots(figsize=(16,8))
    ax4.step(moments, floors, 'purple', where='post', lw=2.5, label='楼层轨迹')
    for t, f in zip(moments, floors):
        ax4.scatter(t, f, c='purple', s=100)
        ax4.text(t, f+0.2, f'{f}层', ha='center', c='purple', fontweight='bold')
    ax4.set_title('楼层变化轨迹', fontweight='bold')
    ax4.set_ylabel('当前楼层', fontweight='bold')
    ax4.set_xlabel('时间 (s)', fontweight='bold')
    ax4.legend()
    ax4.grid(alpha=0.3)
    fig4.savefig(os.path.join(save_dir, '4_楼层变化轨迹.wmf'), format='wmf', bbox_inches='tight', facecolor='w')
    fig4.savefig(os.path.join(save_dir, '4_楼层变化轨迹.png'), dpi=dpi, bbox_inches='tight', facecolor='w')
    plt.close(fig4)

    print(f'所有图片已保存到文件夹：{os.path.abspath(save_dir)}')
    print('✅ WMF 矢量图可直接插入Word，放大不失真')

# --------------------------
# 5. 主程序入口
# --------------------------
def main(acc_path, gyro_path, mag_path, pres_path, pressure_threshold=0.42):
    print('='*50)
    print('开始解析数据...')
    df_pres, df_acc, df_gyro, df_mag = parse_separate_csv(acc_path, gyro_path, mag_path, pres_path)

    print('开始楼层检测...')
    res = detect_floors(df_pres, df_acc, df_gyro, pressure_threshold)

    print('='*50)
    print(f'初始楼层：1层')
    print(f'最终楼层：{res["final_floor"]}层')
    print(f'变化次数：{res["total_changes"]}次')

    print('开始出图...')
    plot_results(df_pres, df_acc, df_gyro, res)
    print('='*50)
    print('全部完成！')

# ===================== 请在这里改你的文件路径 =====================
if __name__ == '__main__':
    ACC_PATH  = r"C:\Users\wdong\Desktop\My_Experiment\Accelerometer.csv"
    GYR_PATH  = r"C:\Users\wdong\Desktop\My_Experiment\Gyroscope.csv"
    MAG_PATH  = r"C:\Users\wdong\Desktop\My_Experiment\Magnetometer.csv"
    PRES_PATH = r"C:\Users\wdong\Desktop\My_Experiment\qiyaji.csv"

    main(ACC_PATH, GYR_PATH, MAG_PATH, PRES_PATH)