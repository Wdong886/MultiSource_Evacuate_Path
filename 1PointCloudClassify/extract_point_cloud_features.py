#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
extract_pointcloud_features_fpfh_interp.py

功能：
- 在原始（或全局下采样后）的彩色点云上，按块提取逐点特征（坐标/颜色/法线/PCA统计/局部颜色统计/高度等）；
- 在下采样点云上计算 FPFH（节省内存/速度），并将 FPFH 插值回原始点（kNN 加权平均）；
- 支持分块处理、进度条、增量写 CSV，避免内存耗尽。

使用：
- 修改 CONFIG 区的路径和参数，然后运行： python extract_pointcloud_features_fpfh_interp.py
依赖：
  pip install open3d numpy scipy pandas tqdm
（建议使用 conda-forge 安装 open3d 避免导入问题）
"""

import time, os, sys
import numpy as np
import pandas as pd
import colorsys
from scipy.spatial import cKDTree
from tqdm import tqdm

# friendly import open3d
try:
    import open3d as o3d
except Exception as e:
    print("无法导入 open3d：", repr(e))
    print("建议使用 conda-forge 安装：conda install -c conda-forge open3d")
    sys.exit(1)

# -------------------------
# CONFIG（直接在此修改参数）
# -------------------------
INPUT_PATH = "data/2.pcd"          # 输入点云
OUTPUT_PATH = "2_features_output-FPFH.csv"     # 输出 CSV，若存在会被覆盖

# 全局可选下采样（0 表示不下采样；若点云过大可开启）
GLOBAL_VOXEL_SIZE = 0   # meters, e.g. 0.0 or 0.02

# 法线估计参数（应用于原始点云）
NORMAL_RADIUS = 0.5      # meters
NORMAL_MAX_NN = 50

# PCA / 局部统计 邻域（优先使用 PCA_K）
PCA_K = 30               # int (e.g. 30) or None
PCA_RADIUS = None        # 若使用半径则把 PCA_K 设为 None 并指定半径

# FPFH 特征参数（在下采样点云上计算）
COMPUTE_FPFH = True
FPFH_DOWNSAMPLE = True
FPFH_VOXEL_SIZE = 1   # 下采样体素大小用于 FPFH（若 FPFH_DOWNSAMPLE=False 则在当前点云上计算）
FPFH_RADIUS = 0.1        # 用于 FPFH 的搜索半径（米）
FPFH_MAX_NN = 100
FPFH_INTERP_K = 3        # 将下采样 FPFH 插值回原始点时使用的最近邻数量（k）

# 分块与内存控制
CHUNK_SIZE = 200_000     # 每块点数，按内存调整（越大越快、占用越多）
TQDM_NCOLS = 100

# -------------------------
# End CONFIG
# -------------------------

def log(msg):
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)

def rgb_to_hsv_array(rgb01):
    hsv = np.zeros_like(rgb01)
    for i in range(rgb01.shape[0]):
        r,g,b = rgb01[i]
        hsv[i] = colorsys.rgb_to_hsv(float(r), float(g), float(b))
    return hsv

def eigen_features_from_lambdas(lambdas):
    eps = 1e-12
    s = lambdas.sum(axis=1) + eps
    l1 = lambdas[:,0]; l2 = lambdas[:,1]; l3 = lambdas[:,2]
    linearity = (l1 - l2) / (l1 + eps)
    planarity = (l2 - l3) / (l1 + eps)
    sphericity = l3 / (l1 + eps)
    omnivariance = (l1 * l2 * l3 + eps) ** (1.0/3.0)
    anisotropy = (l1 - l3) / (l1 + eps)
    p1 = l1 / s; p2 = l2 / s; p3 = l3 / s
    pe = np.stack([p1,p2,p3], axis=1)
    with np.errstate(divide='ignore', invalid='ignore'):
        ent = -np.nansum(pe * np.log(pe + 1e-12), axis=1)
    surface_var = l3 / s
    return {
        "lambda1": l1, "lambda2": l2, "lambda3": l3,
        "linearity": linearity, "planarity": planarity, "sphericity": sphericity,
        "omnivariance": omnivariance, "anisotropy": anisotropy, "eigenentropy": ent,
        "surface_variation": surface_var
    }

def compute_fpfh_on_downsampled(pcd_in, voxel_size, radius, max_nn):
    """
    在 pcd_in 的下采样副本上计算 FPFH（更鲁棒）。
    返回: down_pts (M,3), down_cols (M,3), fpfh_arr (M,33)
    如果下采样后点数过少或 FPFH 计算失败，会返回 down_fpfh 为 None，
    调用方可选择退回到在当前点云上直接计算。
    """
    # 1) 下采样（如果 voxel_size <= 0 则使用一个小的默认值）
    if voxel_size is None or voxel_size <= 0:
        vs = 0.02
    else:
        vs = float(voxel_size)
    pcd_down = pcd_in.voxel_down_sample(voxel_size=vs)
    n_down = len(pcd_down.points)
    log(f"FPFH 下采样: voxel={vs}, 下采样后点数={n_down}")

    if n_down < 5:
        log("下采样后点数太少 ( < 5 )，放弃下采样 FPFH 计算，返回 None（调用者可改为在原点云上计算）")
        down_pts = np.asarray(pcd_down.points) if n_down>0 else np.zeros((0,3))
        down_cols = np.asarray(pcd_down.colors) if pcd_down.has_colors() else np.zeros((down_pts.shape[0],3))
        return down_pts, down_cols, None

    # 2) 如果无颜色，尝试从原始 pcd_in 投影颜色（nearest）
    if not pcd_down.has_colors() and pcd_in.has_colors():
        try:
            tree_full = cKDTree(np.asarray(pcd_in.points))
            down_pts = np.asarray(pcd_down.points)
            _, idx = tree_full.query(down_pts, k=1)
            cols_down = np.asarray(pcd_in.colors)[idx]
            pcd_down.colors = o3d.utility.Vector3dVector(cols_down)
            log("为下采样点填充颜色（nearest 投影）")
        except Exception as e:
            log(f"填充下采样颜色时出错: {e}")

    # 3) 调整 radius 与 max_nn 以适配下采样后的尺度
    if radius is None or radius <= 0:
        r_use = max(0.1, vs * 2.5)
    else:
        r_use = float(radius)
        if r_use < vs * 2.5:
            log(f"警告：FPFH 半径 ({r_use}) 小于推荐值 (voxel*2.5 = {vs*2.5})，已自动调整为推荐值")
            r_use = vs * 2.5

    max_nn_use = min(int(max_nn), max(10, n_down-1))

    log(f"估计法线: radius={r_use}, max_nn={max_nn_use}")
    pcd_down.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=r_use, max_nn=max_nn_use))
    pcd_down.normalize_normals()

    # 4) 检查法线是否有效（任意一个法线非零）
    normals_down = np.asarray(pcd_down.normals)
    if normals_down.size == 0 or np.allclose(normals_down, 0):
        log("下采样点云法线估计失败（所有法线近似为 0），放弃下采样 FPFH 计算")
        down_pts = np.asarray(pcd_down.points)
        down_cols = np.asarray(pcd_down.colors) if pcd_down.has_colors() else np.zeros((down_pts.shape[0],3))
        return down_pts, down_cols, None

    # 5) 计算 FPFH
    try:
        log("开始计算下采样点云的 FPFH ...")
        fpfh = o3d.pipelines.registration.compute_fpfh_feature(
            pcd_down,
            o3d.geometry.KDTreeSearchParamHybrid(radius=r_use, max_nn=max_nn_use)
        )
        fpfh_arr = np.asarray(fpfh.data).T  # (M,33)
    except Exception as e:
        log(f"计算 FPFH 时出现异常: {e}")
        down_pts = np.asarray(pcd_down.points)
        down_cols = np.asarray(pcd_down.colors) if pcd_down.has_colors() else np.zeros((down_pts.shape[0],3))
        return down_pts, down_cols, None

    # 6) 检查结果有效性
    if fpfh_arr.size == 0 or np.isnan(fpfh_arr).any() or np.allclose(fpfh_arr, 0):
        log("注意：下采样 FPFH 中包含 NaN 或全部为 0，认为计算失败，将返回 None")
        down_pts = np.asarray(pcd_down.points)
        down_cols = np.asarray(pcd_down.colors) if pcd_down.has_colors() else np.zeros((down_pts.shape[0],3))
        return down_pts, down_cols, None

    down_pts = np.asarray(pcd_down.points)
    down_cols = np.asarray(pcd_down.colors) if pcd_down.has_colors() else np.zeros((down_pts.shape[0],3))
    log(f"下采样 FPFH 完成，shape={fpfh_arr.shape}")
    return down_pts, down_cols, fpfh_arr

def interp_fpfh_for_chunk(pts_chunk, down_pts, down_fpfh, k=3, eps=1e-8):
    """
    对 pts_chunk (m,3) 做 kNN 到 down_pts，然后用 1/(dist+eps) 权重平均 down_fpfh (M,33) -> 返回 (m,33)
    """
    tree = cKDTree(down_pts)
    # query returns shapes (m,k) distances and indices
    dists, idxs = tree.query(pts_chunk, k=k)
    # handle k==1 case: ensure dims
    if k == 1:
        dists = dists.reshape(-1,1)
        idxs = idxs.reshape(-1,1)
    m = pts_chunk.shape[0]
    fpfh_dim = down_fpfh.shape[1]
    out = np.zeros((m, fpfh_dim), dtype=np.float64)
    for i in range(m):
        inds = idxs[i]
        ds = dists[i].astype(np.float64)
        # if any dist == 0, use that neighbor directly (avoid division by zero)
        zero_mask = (ds <= eps)
        if zero_mask.any():
            # pick first zero-dist neighbor
            j0 = int(inds[zero_mask][0])
            out[i] = down_fpfh[j0]
            continue
        weights = 1.0 / (ds + eps)
        wsum = weights.sum()
        vals = down_fpfh[inds]  # (k, dim)
        out[i] = (weights.reshape(-1,1) * vals).sum(axis=0) / wsum
    return out

def main():
    t_start = time.time()
    log("==== 特征提取（含下采样FPFH并插值回原始点）开始 ====")
    log(f"CONFIG: INPUT={INPUT_PATH}, OUTPUT={OUTPUT_PATH}, GLOBAL_VOXEL_SIZE={GLOBAL_VOXEL_SIZE}, NORMAL_RADIUS={NORMAL_RADIUS}, PCA_K={PCA_K}, PCA_RADIUS={PCA_RADIUS}, COMPUTE_FPFH={COMPUTE_FPFH}, FPFH_DOWNSAMPLE={FPFH_DOWNSAMPLE}, FPFH_VOXEL_SIZE={FPFH_VOXEL_SIZE}")

    # 读取点云（原始）
    if not os.path.exists(INPUT_PATH):
        raise FileNotFoundError(f"输入点云不存在: {INPUT_PATH}")
    log("加载点云（Open3D）...")
    pcd_full = o3d.io.read_point_cloud(INPUT_PATH)
    if len(pcd_full.points) == 0:
        raise RuntimeError("输入点云为空")
    log(f"原始点数: {len(pcd_full.points)}")

    # 可选全局下采样（如果你想整个流程都运行在下采样点上，可设置 GLOBAL_VOXEL_SIZE > 0）
    if GLOBAL_VOXEL_SIZE and GLOBAL_VOXEL_SIZE > 0.0:
        log(f"对全体点云做体素下采样：voxel={GLOBAL_VOXEL_SIZE}")
        pcd = pcd_full.voxel_down_sample(voxel_size=GLOBAL_VOXEL_SIZE)
    else:
        pcd = pcd_full  # 使用原始数据进行逐点特征（但 FPFH 仍可在额外的下采样副本上计算）
    N = len(pcd.points)
    log(f"处理点云点数（用于逐点特征）: {N}")

    # 保证颜色
    if not pcd.has_colors():
        log("警告：点云无颜色，将填充为 0")
        pcd.colors = o3d.utility.Vector3dVector(np.zeros((len(pcd.points),3)))
    cols = np.asarray(pcd.colors)
    if cols.size > 0 and cols.max() > 1.001:
        cols = cols / 255.0
        pcd.colors = o3d.utility.Vector3dVector(cols)

    # 估计法线（用于逐点 verticality、以及后续PCA里的法向量参考）
    log("估计原始点云法线 ...")
    pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=NORMAL_RADIUS, max_nn=NORMAL_MAX_NN))
    pcd.normalize_normals()
    normals = np.asarray(pcd.normals)
    pts = np.asarray(pcd.points)
    cols = np.asarray(pcd.colors)

    # 准备 FPFH：在下采样点云上计算（节省内存）
    down_pts = None; down_cols = None; down_fpfh = None
    if COMPUTE_FPFH:
        # 如果指定要在下采样点云上计算
        if FPFH_DOWNSAMPLE:
            log("准备在下采样点云上计算 FPFH ...")
            # 使用原始完整点云 pcd_full 构建下采样（这样可保留更多细节）
            base_for_down = pcd_full
            down_pts, down_cols, down_fpfh = compute_fpfh_on_downsampled(base_for_down, FPFH_VOXEL_SIZE, FPFH_RADIUS, FPFH_MAX_NN)

            if down_fpfh is None:
                log("下采样 FPFH 计算失败或结果无效，尝试在当前点云上直接计算 FPFH（不下采样）...")
                # 在当前处理点云上直接计算（注意设置 radius/max_nn 参考）
                effective_radius = max(FPFH_RADIUS if FPFH_RADIUS and FPFH_RADIUS>0 else 0.1, (FPFH_VOXEL_SIZE if FPFH_VOXEL_SIZE and FPFH_VOXEL_SIZE>0 else 0.02) * 2.5)
                effective_max_nn = min(FPFH_MAX_NN, max(10, len(pcd.points)-1))
                log(f"直接计算 FPFH（当前点云）：radius={effective_radius}, max_nn={effective_max_nn}")
                pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=effective_radius, max_nn=effective_max_nn))
                pcd.normalize_normals()
                fpfh = o3d.pipelines.registration.compute_fpfh_feature(
                    pcd,
                    o3d.geometry.KDTreeSearchParamHybrid(radius=effective_radius, max_nn=effective_max_nn)
                )
                down_pts = np.asarray(pcd.points)
                down_cols = np.asarray(pcd.colors) if pcd.has_colors() else np.zeros((len(down_pts),3))
                down_fpfh = np.asarray(fpfh.data).T
                log(f"直接在当前点云上计算 FPFH 完成，shape={down_fpfh.shape}")
        else:
            # 在当前处理点云 pcd 上直接计算 FPFH（当点数不大时）
            log("在当前点云上直接计算 FPFH ...")
            effective_radius = max(FPFH_RADIUS if FPFH_RADIUS and FPFH_RADIUS>0 else 0.1, (FPFH_VOXEL_SIZE if FPFH_VOXEL_SIZE and FPFH_VOXEL_SIZE>0 else 0.02) * 2.5)
            effective_max_nn = min(FPFH_MAX_NN, max(10, len(pcd.points)-1))
            log(f"直接计算 FPFH（当前点云）：radius={effective_radius}, max_nn={effective_max_nn}")
            pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=effective_radius, max_nn=effective_max_nn))
            pcd.normalize_normals()
            fpfh = o3d.pipelines.registration.compute_fpfh_feature(
                pcd,
                o3d.geometry.KDTreeSearchParamHybrid(radius=effective_radius, max_nn=effective_max_nn)
            )
            down_pts = np.asarray(pcd.points)
            down_cols = np.asarray(pcd.colors) if pcd.has_colors() else np.zeros((len(down_pts),3))
            down_fpfh = np.asarray(fpfh.data).T

        # 最终检查
        if down_fpfh is None:
            raise RuntimeError("无法计算有效的 FPFH（下采样与直接计算均失败），请尝试减小 FPFH_VOXEL_SIZE、增大 FPFH_RADIUS 或检查点云密度/颜色/法线。")

        # 建立下采样点的 KDTree 以便插值
        log("为下采样点建立 KDTree（用于 FPFH 插值）...")
        down_kdt = cKDTree(down_pts)

    # 建立全局 KDTree（用于局部 kNN）
    log("为逐点邻域查询建立 KDTree ...")
    global_kdt = cKDTree(pts)

    # 初始化输出 CSV（写 header）
    # 构建列名（含或不含 fpfh）
    base_col_names = [
        "X","Y","Z","R","G","B",
        "nx","ny","nz",
        "lambda1","lambda2","lambda3",
        "linearity","planarity","sphericity","omnivariance","anisotropy","eigenentropy","surface_variation",
        "verticality","local_count","height","local_height_mean","local_height_std",
        "local_r_mean","local_g_mean","local_b_mean",
        "local_r_std","local_g_std","local_b_std",
        "local_h_mean","local_s_mean","local_v_mean"
    ]
    if COMPUTE_FPFH and down_fpfh is not None:
        fpfh_cols = [f"fpfh_{i}" for i in range(down_fpfh.shape[1])]
        col_names = base_col_names + fpfh_cols
    else:
        col_names = base_col_names

    # 写入 header（覆盖旧文件）
    pd.DataFrame(columns=col_names).to_csv(OUTPUT_PATH, index=False)
    log(f"输出 CSV 初始化: {OUTPUT_PATH}")

    # chunk processing
    if PCA_K is None and PCA_RADIUS is None:
        raise ValueError("请在 CONFIG 设置 PCA_K 或 PCA_RADIUS 中的一个")

    # we will use PCA_K kNN mode in chunked loop
    if PCA_K is None:
        raise NotImplementedError("此脚本的块处理目前仅实现 PCA_K 模式（设置 PCA_K 为整数）")

    kk = PCA_K + 1  # 包含自身
    n_chunks = (N + CHUNK_SIZE - 1) // CHUNK_SIZE
    log(f"开始按块处理：N={N}, chunk_size={CHUNK_SIZE}, chunks={n_chunks}, k={PCA_K}")

    min_z_global = np.min(pts[:,2])

    for ci in range(n_chunks):
        sidx = ci * CHUNK_SIZE
        eidx = min((ci+1)*CHUNK_SIZE, N)
        log(f"处理块 {ci+1}/{n_chunks}：索引 [{sidx}:{eidx}) ({eidx-sidx} 点)")
        pts_chunk = pts[sidx:eidx]
        cols_chunk = cols[sidx:eidx]
        normals_chunk = normals[sidx:eidx]

        # 批量查询 kNN（cKDTree.query 不使用 n_jobs 参数以兼容旧 SciPy）
        dists, nn_idx = global_kdt.query(pts_chunk, k=kk)
        # 统一形状：当 kk==1 时 ensure 2D
        if kk == 1:
            dists = dists.reshape(-1,1); nn_idx = nn_idx.reshape(-1,1)

        m = pts_chunk.shape[0]
        rows = []
        # 若要插值 FPFH：为本块 pts_chunk 查询 down_kdt（批量）
        if COMPUTE_FPFH and down_fpfh is not None:
            # 批量 query k for interpolation (FPFH_INTERP_K)
            f_dists, f_idx = down_kdt.query(pts_chunk, k=FPFH_INTERP_K)
            # ensure shape
            if FPFH_INTERP_K == 1:
                f_dists = f_dists.reshape(-1,1); f_idx = f_idx.reshape(-1,1)
            # prepare weights etc in vectorized form in loop below
        else:
            f_dists = None; f_idx = None

        for i in range(m):
            global_idx = sidx + i
            nbrs = nn_idx[i]
            # ensure iterable
            if np.isscalar(nbrs):
                nbrs = np.array([int(nbrs)])
            else:
                nbrs = np.array([int(x) for x in nbrs])
            # drop self index if present
            nbrs = nbrs[nbrs != global_idx]
            local_count = int(len(nbrs))

            # PCA on neighbor pts -> eigenvalues
            if local_count >= 3:
                nbr_pts = pts[nbrs]
                centroid = nbr_pts.mean(axis=0)
                cov = np.cov((nbr_pts - centroid).T)
                if cov.shape == (3,3):
                    w, _ = np.linalg.eigh(cov)
                    w = np.clip(w, 0.0, None)
                    w = np.sort(w)[::-1]
                    lam1, lam2, lam3 = float(w[0]), float(w[1]), float(w[2])
                else:
                    lam1 = lam2 = lam3 = 0.0
            else:
                lam1 = lam2 = lam3 = 0.0

            s = lam1 + lam2 + lam3 + 1e-12
            linearity = (lam1 - lam2) / (lam1 + 1e-12) if lam1 > 0 else 0.0
            planarity = (lam2 - lam3) / (lam1 + 1e-12) if lam1 > 0 else 0.0
            sphericity = (lam3 / (lam1 + 1e-12)) if lam1 > 0 else 0.0
            omnivariance = (lam1 * lam2 * lam3 + 1e-12) ** (1.0/3.0)
            anisotropy = (lam1 - lam3) / (lam1 + 1e-12) if lam1 > 0 else 0.0
            p1 = lam1 / s; p2 = lam2 / s; p3 = lam3 / s
            with np.errstate(divide='ignore', invalid='ignore'):
                eigenentropy = -np.nansum(np.array([p1,p2,p3]) * np.log(np.array([p1,p2,p3]) + 1e-12))
            surface_variation = lam3 / s

            # local height stats
            height = float(pts_chunk[i,2] - min_z_global)
            if local_count >= 1:
                nbr_z = pts[nbrs,2] - min_z_global
                local_height_mean = float(np.mean(nbr_z))
                local_height_std = float(np.std(nbr_z))
            else:
                local_height_mean = height
                local_height_std = 0.0

            # color stats (use global colors array)
            if local_count >= 1:
                nbr_cols = cols[nbrs]
                local_r_mean = float(np.mean(nbr_cols[:,0])); local_g_mean = float(np.mean(nbr_cols[:,1])); local_b_mean = float(np.mean(nbr_cols[:,2]))
                local_r_std = float(np.std(nbr_cols[:,0])); local_g_std = float(np.std(nbr_cols[:,1])); local_b_std = float(np.std(nbr_cols[:,2]))
                local_hsv_mean = rgb_to_hsv_array(nbr_cols).mean(axis=0)
            else:
                local_r_mean = float(cols_chunk[i,0]); local_g_mean = float(cols_chunk[i,1]); local_b_mean = float(cols_chunk[i,2])
                local_r_std = local_g_std = local_b_std = 0.0
                local_hsv_mean = rgb_to_hsv_array(cols_chunk[i:i+1])[0]

            # verticality from normals
            verticality = abs(float(normals_chunk[i,2]))

            # assemble base row
            row = [
                float(pts_chunk[i,0]), float(pts_chunk[i,1]), float(pts_chunk[i,2]),
                int(np.clip(cols_chunk[i,0]*255,0,255)), int(np.clip(cols_chunk[i,1]*255,0,255)), int(np.clip(cols_chunk[i,2]*255,0,255)),
                float(normals_chunk[i,0]), float(normals_chunk[i,1]), float(normals_chunk[i,2]),
                lam1, lam2, lam3,
                linearity, planarity, sphericity, omnivariance, anisotropy, eigenentropy, surface_variation,
                verticality, local_count, height, local_height_mean, local_height_std,
                local_r_mean, local_g_mean, local_b_mean,
                local_r_std, local_g_std, local_b_std,
                float(local_hsv_mean[0]), float(local_hsv_mean[1]), float(local_hsv_mean[2])
            ]

            # 插值 FPFH（若启用）
            if COMPUTE_FPFH and down_fpfh is not None:
                # get indices/distances for this point precomputed in f_idx/f_dists
                inds = f_idx[i]  # shape (k,)
                ds = f_dists[i].astype(np.float64)
                if FPFH_INTERP_K == 1:
                    inds = np.array([int(inds)])
                    ds = np.array([ds])
                # if exact zero dist exists, pick nearest
                zero_mask = (ds <= 1e-8)
                if zero_mask.any():
                    j0 = int(inds[zero_mask][0])
                    interp = down_fpfh[j0]
                else:
                    weights = 1.0 / (ds + 1e-8)
                    vals = down_fpfh[inds]  # (k,dim)
                    interp = (weights.reshape(-1,1) * vals).sum(axis=0) / weights.sum()
                row.extend([float(x) for x in interp])
            # append row
            rows.append(row)

        # append chunk to CSV (无 header)
        df_chunk = pd.DataFrame(rows, columns=col_names)
        df_chunk.to_csv(OUTPUT_PATH, mode='a', header=False, index=False)
        log(f"块 {ci+1}/{n_chunks} 写入完成，写入行数: {len(rows)}")

    log(f"全部完成，输出: {OUTPUT_PATH}，总耗时: {time.time()-t_start:.2f}s")
    log("如果需要在下采样点上也保留原始 FPFH 数值，请在 CONFIG 中调整 FPFH_VOXEL_SIZE 并重新运行。")

if __name__ == "__main__":
    main()
