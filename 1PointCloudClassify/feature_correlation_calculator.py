#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
feature_correlation_complete.py
计算所有特征间皮尔逊相关系数 + 筛选高相关性特征对 + 绘制相关性热力图
适配超大CSV文件（流式计算，分块读取）
- 新增：去除特征名前缀"F_"
- 新增：热力图DPI提升至300
"""
import os
import numpy as np
import pandas as pd
from math import sqrt
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns

# --------------- 核心配置 --------------
MERGED_CSV = "sample/sample3.csv"  # 你的CSV文件路径
OUT_DIR = "outputs/feature_correlation"  # 结果输出目录
CHUNKSIZE = 200_000  # 分块大小（根据内存调整）
HIGH_CORR_THRESHOLD = 0.8  # 高相关性阈值（|r| > 此值）
# 热力图配置
PLOT_FIGSIZE = (16, 14)  # 热力图尺寸（特征多则调大）
PLOT_DPI = 300  # 分辨率提升至300DPI
PLOT_CMAP = "coolwarm"  # 配色方案（coolwarm/Blues/RdBu）
PLOT_ANNOT = False  # 是否显示系数值（特征多建议设False）
PLOT_ANNOT_FMT = ".2f"  # 数值格式
PLOT_FONT_SIZE = 8  # 坐标轴字体大小
# --------------------------------------

# 初始化配置
os.makedirs(OUT_DIR, exist_ok=True)
# 设置matplotlib中文显示（如需）
plt.rcParams["font.sans-serif"] = ["SimHei"]  # 显示中文
plt.rcParams["axes.unicode_minus"] = False  # 显示负号
sns.set_style("whitegrid")


def get_feature_cols(csv_path):
    """识别CSV中的特征列 + 去除特征名前缀"F_"""
    head = pd.read_csv(csv_path, nrows=0)
    cols = list(head.columns)
    if len(cols) < 4:
        raise ValueError("CSV列不足（需要至少 X,Y,Z,feature...,label）")

    # 识别原始特征列（第9列到倒数第2列）
    raw_feature_cols = cols[8:-1]
    # 去除特征名前的"F_"前缀（兼容非F_开头的特征名）
    clean_feature_cols = []
    for col in raw_feature_cols:
        if col.startswith("F_") and len(col) > 2:
            clean_col = col[2:]  # 去除前两个字符"F_"
        else:
            clean_col = col  # 非F_开头则保留原名
        clean_feature_cols.append(clean_col)

    print(f"识别到 {len(clean_feature_cols)} 个特征列（已去除'F_'前缀）")
    # 返回原始列名（用于读取CSV）和清洗后的列名（用于输出/可视化）
    return raw_feature_cols, clean_feature_cols


def streaming_feature_correlation(csv_path, raw_feature_cols, chunksize=200_000):
    """
    流式计算所有特征间的皮尔逊相关系数矩阵（单遍扫描，处理缺失值）
    返回：相关性矩阵
    """
    m = len(raw_feature_cols)
    print(f"\n开始流式计算 {m} 个特征间的皮尔逊相关系数")
    print(f"分块大小：{chunksize} | 有效样本筛选：无任何特征缺失")

    # 初始化统计变量（float64保证计算精度）
    n_total = 0  # 有效样本数（无缺失值）
    sum_x = np.zeros(m, dtype=np.float64)  # 各特征求和
    sum_x2 = np.zeros(m, dtype=np.float64)  # 各特征平方和
    sum_xy = np.zeros((m, m), dtype=np.float64)  # 特征间乘积和

    # 分块读取CSV（仅加载原始特征列，节省内存）
    reader = pd.read_csv(
        csv_path,
        usecols=raw_feature_cols,
        chunksize=chunksize,
        dtype={col: np.float32 for col in raw_feature_cols}
    )

    # 逐块统计
    for chunk in tqdm(reader, desc="处理数据块", unit="chunk"):
        # 移除含缺失值的行（仅保留全有效样本）
        chunk_clean = chunk.dropna(axis=0, how="any")
        if len(chunk_clean) == 0:
            continue

        # 转换为float64计算
        X = chunk_clean.to_numpy(dtype=np.float64)
        n_chunk = len(X)
        n_total += n_chunk

        # 更新统计量
        sum_x += X.sum(axis=0)  # 特征求和
        sum_x2 += (X ** 2).sum(axis=0)  # 特征平方和
        sum_xy += X.T @ X  # 特征间乘积和（矩阵乘法）

    # 校验有效样本数
    if n_total < 2:
        raise ValueError(f"有效样本数不足（仅{n_total}个），无法计算相关性")

    # 计算皮尔逊相关系数矩阵
    mean_x = sum_x / n_total  # 各特征均值
    cov_matrix = (sum_xy - n_total * np.outer(mean_x, mean_x)) / (n_total - 1)  # 协方差矩阵
    std_x = np.sqrt(np.diag(cov_matrix))  # 各特征标准差
    corr_matrix = cov_matrix / np.outer(std_x, std_x)  # 相关系数矩阵

    # 数值修正：限制在[-1,1]，替换NaN为0
    corr_matrix = np.clip(corr_matrix, -1.0, 1.0)
    corr_matrix[np.isnan(corr_matrix)] = 0.0

    print(f"\n计算完成！有效样本数：{n_total:,}")
    return corr_matrix


def filter_high_correlation_pairs(corr_matrix, clean_feature_names, threshold=0.8):
    """
    筛选高相关性特征对（排除自身相关、重复对）
    使用清洗后的特征名输出
    返回：高相关性特征对的DataFrame
    """
    print(f"\n筛选高相关性特征对（|r| > {threshold}）")
    high_corr_pairs = []
    n_features = len(clean_feature_names)

    # 遍历上三角矩阵（避免重复对，如A-B和B-A只保留一个）
    for i in range(n_features):
        for j in range(i + 1, n_features):
            corr_val = corr_matrix[i, j]
            abs_corr = abs(corr_val)
            if abs_corr > threshold:
                high_corr_pairs.append({
                    "feature1": clean_feature_names[i],
                    "feature2": clean_feature_names[j],
                    "correlation": corr_val,
                    "abs_correlation": abs_corr,
                    "correlation_type": "正相关" if corr_val > 0 else "负相关"
                })

    # 转换为DataFrame并排序
    high_corr_df = pd.DataFrame(high_corr_pairs)
    if not high_corr_df.empty:
        high_corr_df = high_corr_df.sort_values("abs_correlation", ascending=False)
        print(f"共筛选出 {len(high_corr_df)} 对高相关性特征")
    else:
        print("未发现高相关性特征对")

    return high_corr_df


def plot_correlation_heatmap(corr_matrix, clean_feature_names, save_path):
    """绘制特征相关性热力图（使用清洗后的特征名）"""
    print(f"\n绘制相关性热力图（尺寸：{PLOT_FIGSIZE} | DPI：{PLOT_DPI}）")

    # 创建画布
    plt.figure(figsize=PLOT_FIGSIZE, dpi=PLOT_DPI)

    # 绘制热力图
    sns.heatmap(
        corr_matrix,
        annot=PLOT_ANNOT,  # 是否显示系数值
        annot_kws={"size": PLOT_FONT_SIZE - 2},  # 数值字体大小
        fmt=PLOT_ANNOT_FMT,  # 数值格式
        cmap=PLOT_CMAP,  # 配色
        vmin=-1, vmax=1,  # 颜色范围（固定为皮尔逊系数范围）
        xticklabels=clean_feature_names,  # x轴标签（清洗后的特征名）
        yticklabels=clean_feature_names,  # y轴标签（清洗后的特征名）
        square=True,  # 正方形单元格
        linewidths=0.1,  # 单元格边框
        cbar_kws={"shrink": 0.8}  # 颜色条缩放
    )

    # 优化样式
    plt.title("All Features Pearson Correlation Matrix", fontsize=PLOT_FONT_SIZE + 4, pad=20)
    plt.xticks(rotation=45, ha="right", fontsize=PLOT_FONT_SIZE)  # 旋转x轴标签
    plt.yticks(rotation=0, fontsize=PLOT_FONT_SIZE)  # y轴标签不旋转
    plt.tight_layout()  # 自动调整布局

    # 保存图片
    plt.savefig(save_path, bbox_inches="tight")
    plt.close()
    print(f"热力图已保存至：{save_path}")


def main():
    # 1. 识别特征列 + 清洗特征名（去除F_前缀）
    raw_feature_cols, clean_feature_cols = get_feature_cols(MERGED_CSV)

    # 2. 流式计算特征间相关性矩阵（使用原始列名读取，保证数据正确）
    corr_matrix = streaming_feature_correlation(
        MERGED_CSV, raw_feature_cols, CHUNKSIZE
    )

    # 3. 保存完整相关性矩阵（使用清洗后的特征名作为索引/列名）
    corr_df = pd.DataFrame(
        corr_matrix,
        index=clean_feature_cols,
        columns=clean_feature_cols
    )
    full_corr_path = os.path.join(OUT_DIR, "all_features_pearson_correlation.csv")
    corr_df.to_csv(full_corr_path, index=True, encoding="utf-8")
    print(f"\n完整相关性矩阵已保存至：{full_corr_path}")

    # 4. 筛选并保存高相关性特征对（使用清洗后的特征名）
    high_corr_df = filter_high_correlation_pairs(
        corr_matrix, clean_feature_cols, HIGH_CORR_THRESHOLD
    )
    if not high_corr_df.empty:
        high_corr_path = os.path.join(OUT_DIR, "high_correlation_feature_pairs.csv")
        high_corr_df.to_csv(high_corr_path, index=False, encoding="utf-8")
        print(f"高相关性特征对已保存至：{high_corr_path}")
        # 打印前10对高相关特征（便于快速查看）
        print("\n前10对最高相关性特征：")
        print(high_corr_df.head(10).to_string(index=False))

    # 5. 绘制并保存相关性热力图（使用清洗后的特征名，300DPI）
    heatmap_path = os.path.join(OUT_DIR, "feature_correlation_heatmap.png")
    plot_correlation_heatmap(corr_matrix, clean_feature_cols, heatmap_path)

    print("\n===== 所有任务完成 =====")
    print(f"结果输出目录：{OUT_DIR}")
    print(f"关键改动：特征名已去除'F_'前缀 | 热力图DPI={PLOT_DPI}")


if __name__ == "__main__":
    main()