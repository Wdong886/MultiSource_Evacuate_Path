#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
feature_importance_rf.py
随机森林特征重要性分析（替代皮尔逊相关系数）
- 修复中文显示/乱码问题（强制 FontProperties）
- 去除特征名前缀"F_"
- 绘制特征重要性直方图（300DPI）
- 适配超大CSV（支持采样）
- 修复 X_list/y_list 初始化 导致的 ValueError
"""

import os
import numpy as np
import pandas as pd
from tqdm import tqdm
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from matplotlib.font_manager import FontProperties
import matplotlib.font_manager as font_manager

# ================= 核心配置 =================
MERGED_CSV = "sample/sample3.csv"
OUT_DIR = "outputs/feature_importance"
CHUNKSIZE = 200_000
SAMPLE_RATIO = 1.0
RANDOM_STATE = 42

RF_N_ESTIMATORS = 100
RF_MAX_DEPTH = None
RF_N_JOBS = -1

TOP_N_FEATURES = 64
PLOT_FIGSIZE = (14, 8)
PLOT_DPI = 300
PLOT_FONT_SIZE = 9
PLOT_COLOR = "#2E86AB"

CHINESE_FONT_NAMES = [
    "SimHei",
    "Microsoft YaHei",
    "PingFang SC",
    "Heiti TC",
    "WenQuanYi Micro Hei",
    "Noto Sans CJK"
]

os.makedirs(OUT_DIR, exist_ok=True)

# ============ 中文字体配置（关键修复）============
FONT_PROP = None

def setup_chinese_font():
    """
    强制修复 matplotlib 中文乱码：
    - 清理字体缓存
    - 扫描系统字体文件
    - 使用 FontProperties 明确指定字体
    """
    global FONT_PROP

    # 1. 清理 matplotlib 字体缓存
    cache_dir = matplotlib.get_cachedir()
    try:
        for f in os.listdir(cache_dir):
            if f.lower().startswith("fontlist"):
                try:
                    os.remove(os.path.join(cache_dir, f))
                except Exception:
                    pass
        print(f"已清理 matplotlib 字体缓存：{cache_dir}")
    except Exception as e:
        print("字体缓存清理失败（可忽略）：", e)

    # 2. 扫描系统字体文件
    font_files = []
    try:
        font_files += font_manager.findSystemFonts(fontext="ttf")
        font_files += font_manager.findSystemFonts(fontext="ttc")
    except Exception:
        # 兜底使用 fontManager 列表
        fm = font_manager.FontManager()
        font_files = [f.fname for f in fm.ttflist]

    name_to_path = {}
    for fpath in font_files:
        try:
            name = FontProperties(fname=fpath).get_name()
            if name:
                name_to_path[name.lower()] = fpath
        except Exception:
            continue

    # 3. 查找可用中文字体
    selected_path = None
    for cname in CHINESE_FONT_NAMES:
        for sys_name, path in name_to_path.items():
            if cname.lower() in sys_name:
                selected_path = path
                break
        if selected_path:
            break

    # 4. 应用字体
    if selected_path:
        try:
            font_manager.fontManager.addfont(selected_path)
            if hasattr(font_manager, "_rebuild"):
                try:
                    font_manager._rebuild()
                except Exception:
                    pass
        except Exception:
            pass

        try:
            FONT_PROP = FontProperties(fname=selected_path)
            real_name = FONT_PROP.get_name()
            plt.rcParams.update({
                "font.family": real_name,
                "font.sans-serif": [real_name],
                "axes.unicode_minus": False,
                "figure.facecolor": "white",
                "savefig.facecolor": "white"
            })
            print(f"已启用中文字体：{real_name}（{selected_path}）")
        except Exception:
            FONT_PROP = None
            print("加载选中字体失败，回退到默认字体（可能仍有乱码）")
    else:
        print("⚠ 未检测到系统中文字体，可能仍会乱码")
        FONT_PROP = None

setup_chinese_font()
sns.set_style("whitegrid")
# ===========================================


def get_feature_label_cols(csv_path):
    head = pd.read_csv(csv_path, nrows=0)
    cols = list(head.columns)

    if len(cols) < 4:
        raise ValueError("CSV 列数过少，无法识别特征/标签列（期望至少 4 列）")

    raw_feature_cols = cols[8:-1]
    label_col = cols[-1]

    clean_feature_cols = [
        c[2:] if c.startswith("F_") else c for c in raw_feature_cols
    ]

    print(f"识别到 {len(clean_feature_cols)} 个特征")
    print(f"标签列：{label_col}")
    return raw_feature_cols, clean_feature_cols, label_col


def load_data_for_rf(csv_path, raw_feature_cols, label_col, chunksize, sample_ratio):
    """
    分块加载数据（适配大文件）+ 可选采样 + 处理缺失值
    返回：X, y
    """
    print(f"\n开始加载数据（chunksize={chunksize}, sample_ratio={sample_ratio}）")

    # 初始化容器（修复：分别初始化两个列表）
    X_list = []
    y_list = []

    # 如果没有特征列，提前报错
    if not raw_feature_cols:
        raise ValueError("未检测到特征列（raw_feature_cols 为空）")

    # 建 dtype 映射：当列很多时可能会消耗内存，若报 dtype 错误可删除 dtype 参数
    dtype_map = {c: np.float32 for c in raw_feature_cols}

    reader = pd.read_csv(
        csv_path,
        usecols=raw_feature_cols + [label_col],
        chunksize=chunksize,
        dtype=dtype_map
    )

    any_chunk = False
    for chunk in tqdm(reader, desc="读取数据块"):
        any_chunk = True
        # drop 缺失
        chunk_clean = chunk.dropna(axis=0, how="any")
        if len(chunk_clean) == 0:
            continue

        # 采样
        if sample_ratio < 1.0:
            chunk_sample = chunk_clean.sample(frac=sample_ratio, random_state=RANDOM_STATE)
        else:
            chunk_sample = chunk_clean

        # 分离
        X_chunk = chunk_sample[raw_feature_cols].to_numpy(dtype=np.float32)
        y_chunk = chunk_sample[label_col].to_numpy(dtype=np.int32)

        X_list.append(X_chunk)
        y_list.append(y_chunk)

    if not any_chunk:
        raise ValueError("未能读取到任何数据块。请检查 CSV 路径或文件是否为空。")

    if not X_list:
        raise ValueError("所有数据块在清洗后为空（可能全部含缺失），请检查数据或调整采样/缺失处理策略。")

    X = np.concatenate(X_list, axis=0)
    y = np.concatenate(y_list, axis=0)

    print(f"数据加载完成：X={X.shape}, y={y.shape}")
    return X, y


def calculate_rf_feature_importance(X, y, clean_feature_cols):
    print(f"\n训练随机森林（n_estimators={RF_N_ESTIMATORS}）")
    rf = RandomForestClassifier(
        n_estimators=RF_N_ESTIMATORS,
        max_depth=RF_MAX_DEPTH,
        n_jobs=RF_N_JOBS,
        random_state=RANDOM_STATE
    )
    rf.fit(X, y)

    df = pd.DataFrame({
        "feature_name": clean_feature_cols,
        "importance": rf.feature_importances_
    }).sort_values("importance", ascending=False).reset_index(drop=True)

    df = df[df["importance"] > 1e-8].reset_index(drop=True)
    print(f"特征重要性计算完成（有效特征数={len(df)})")
    return df, rf


def plot_feature_importance(feat_imp_df, save_path):
    plot_df = feat_imp_df.head(TOP_N_FEATURES).copy()

    plt.figure(figsize=PLOT_FIGSIZE, dpi=PLOT_DPI)
    ax = sns.barplot(
        data=plot_df,
        x="importance",
        y="feature_name",
        color=PLOT_COLOR,
        edgecolor="black",
        linewidth=0.5
    )

    # 添加数值标签（若 FONT_PROP=None 则不传 fontproperties）
    max_imp = plot_df["importance"].max() if not plot_df["importance"].empty else 0.0
    for i, v in enumerate(plot_df["importance"]):
        if FONT_PROP is not None:
            ax.text(
                v + max_imp * 0.01,
                i,
                f"{v:.4f}",
                va="center",
                fontsize=PLOT_FONT_SIZE - 1,
                fontproperties=FONT_PROP
            )
        else:
            ax.text(
                v + max_imp * 0.01,
                i,
                f"{v:.4f}",
                va="center",
                fontsize=PLOT_FONT_SIZE - 1
            )

    if FONT_PROP is not None:
        ax.set_title("特征重要性（随机森林）", fontproperties=FONT_PROP, fontsize=PLOT_FONT_SIZE + 2, pad=20)
        ax.set_xlabel("特征重要性", fontproperties=FONT_PROP)
        ax.set_ylabel("特征名称", fontproperties=FONT_PROP)
        for lbl in ax.get_yticklabels():
            lbl.set_fontproperties(FONT_PROP)
        for lbl in ax.get_xticklabels():
            lbl.set_fontproperties(FONT_PROP)
    else:
        ax.set_title("特征重要性（随机森林）", fontsize=PLOT_FONT_SIZE + 2, pad=20)
        ax.set_xlabel("特征重要性")
        ax.set_ylabel("特征名称")
        plt.xticks(fontsize=PLOT_FONT_SIZE - 1)
        plt.yticks(fontsize=PLOT_FONT_SIZE - 1)

    plt.xlim(0, max_imp * 1.1 if max_imp > 0 else 1)
    plt.tight_layout()
    plt.savefig(save_path, dpi=PLOT_DPI, bbox_inches="tight")
    plt.close()

    print(f"特征重要性图已保存：{save_path}")


def main():
    raw_cols, clean_cols, label_col = get_feature_label_cols(MERGED_CSV)
    X, y = load_data_for_rf(MERGED_CSV, raw_cols, label_col, CHUNKSIZE, SAMPLE_RATIO)
    feat_imp_df, _ = calculate_rf_feature_importance(X, y, clean_cols)

    csv_out = os.path.join(OUT_DIR, "rf_feature_importance.csv")
    feat_imp_df.to_csv(csv_out, index=False, encoding="utf-8")
    print(f"特征重要性 CSV 已保存：{csv_out}")

    img_out = os.path.join(OUT_DIR, f"rf_feature_importance_top{TOP_N_FEATURES}.png")
    plot_feature_importance(feat_imp_df, img_out)

    print("\n前10个最重要特征：")
    print(feat_imp_df.head(10).to_string(index=False))
    print("\n===== 全部完成 =====")


if __name__ == "__main__":
    main()
