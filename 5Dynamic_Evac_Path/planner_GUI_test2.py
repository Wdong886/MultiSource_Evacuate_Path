#!/usr/bin/env python3
"""
第六章：基于多源感知与时变路网的城市综合体动态疏散路径规划
交互式疏散模拟系统（新增火源+烟雾持续上升）
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter
from matplotlib.colors import LinearSegmentedColormap
import cv2
from copy import deepcopy
import time
import random
import json
import heapq

from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
                             QPushButton, QLabel, QSlider, QComboBox, QGroupBox, QFileDialog,
                             QTableWidget, QTableWidgetItem, QHeaderView, QCheckBox, QInputDialog,
                             QSpinBox)
from PyQt5.QtCore import Qt, QTimer, QPoint
from PyQt5.QtGui import QColor, QBrush, QPen, QPainter, QCursor, QImage, QTransform
import sys

# ----------------- 配置参数 (根据实际环境调整) -----------------
GRID_DIR = 'evac_output_inline2'
OCCUPANCY_GRID = os.path.join(GRID_DIR, 'occupancy_grid.npy')
EXITS_MASK = os.path.join(GRID_DIR, 'exits_mask.npy')
STAIRS_MASK = os.path.join(GRID_DIR, 'stairs_mask.npy')

# 仿真参数
RESOLUTION = 0.5  # 网格分辨率 (米/格)
AGENT_RADIUS = 0.3
TIME_STEP = 1.0
SIMULATION_TIME = 500
NUM_AGENTS = 50  # 减少默认人数，便于观察拥堵

# 烟雾扩散参数（修改：调整衰减率让浓度持续上升，初始浓度50ppm）
FIRE_SOURCES = []  # 初始化为空列表，支持多火源
SMOKE_DECAY_RATE = 0.00005  # 极低衰减率，保证浓度上升
SMOKE_GEN_RATE = 200.0  # 每次生成的烟雾量
SMOKE_INIT_CONCENTRATION = 50.0  # 火源初始烟雾浓度
SMOKE_DIFFUSION_SIGMA = 2.0    # 扩散强度
SMOKE_DANGER_THRESHOLD = 500  # 危险阈值（与初始浓度一致）
FIRE_BUFFER_ZONE = 5  # 火源缓冲带（周边2格也禁止进入）

# 拥堵密度参数
DENSITY_LOW_THRESH = 0.2  # 低密度阈值 (人/m²)
DENSITY_MID_THRESH = 0.5  # 中密度阈值
DENSITY_HIGH_THRESH = 1.0  # 高密度（拥堵）阈值
DENSITY_ALPHA = 0.4  # 密度图透明度

# 通行能力参数
BASE_CAPACITY = 1.5
DENSITY_THRESHOLD = 0.5
DENSITY_CAPACITY_FACTOR = 0.8

# 路径规划权重（进一步提高烟雾权重）
ALPHA = 20.0  # 烟雾权重
BETA = 0.3  # 通行能力权重
GAMMA = 0.1  # 距离权重


# 评价指标存储
RESULTS = {
    'agent_paths': [],
    'smoke_exposure': [],
    'safety_score': [],
    'time_to_exit': []
}


# ----------------- 模拟核心类 -----------------
class EvacuationSimulator:
    def __init__(self):
        self.occ_grid, self.free_grid, self.exits, self.stairs = self.load_grid()
        self.agent_positions = []
        self.exit_positions = []
        #self.exit_positions_for_agents = []
        self.smoke_map = np.zeros(self.occ_grid.shape)
        self.density_map = np.zeros(self.occ_grid.shape)
        self.capacity_map = np.zeros(self.occ_grid.shape)
        self.agent_paths = [[] for _ in range(NUM_AGENTS)]
        self.simulating = False
        self.current_time = 0
        self.simulation_timer = None
        self.reset_results()
        # 初始化人员（首次启动时）
        self.initialize_agents()
        self.initialize_exit_positions()
        self.initialize_exit_assignments()
        # 标记是否是首次生成烟雾（确保初始浓度50ppm）
        self.first_smoke_generation = True

        # 新增伤亡状态管理
        self.dead_agents = [False] * NUM_AGENTS  # 人员伤亡状态
        self.escaped_agents = [False] * NUM_AGENTS  # 疏散成功状态

    def load_grid(self):
        """加载网格地图"""
        occ_grid = np.load(OCCUPANCY_GRID) if os.path.exists(OCCUPANCY_GRID) else np.zeros((100, 100))
        exits = np.load(EXITS_MASK) if os.path.exists(EXITS_MASK) else np.zeros_like(occ_grid)
        stairs = np.load(STAIRS_MASK) if os.path.exists(STAIRS_MASK) else np.zeros_like(occ_grid)

        # 强制添加一个出口（避免无出口导致人员被困）
        if np.sum(exits) == 0:
            exits[-5, -5] = 1  # 在网格右下角添加出口
            np.save(EXITS_MASK, exits)

        free_grid = 1 - occ_grid
        free_grid[exits == 1] = 2
        free_grid[stairs == 1] = 3
        return occ_grid, free_grid, exits, stairs

    def reset_results(self):
        """重置结果存储"""
        RESULTS['agent_paths'] = [[] for _ in range(NUM_AGENTS)]
        RESULTS['smoke_exposure'] = [0.0] * NUM_AGENTS
        RESULTS['safety_score'] = [0.0] * NUM_AGENTS
        RESULTS['time_to_exit'] = []

    def initialize_agents(self):
        """初始化人员位置（避开所有火源和出口）"""
        global NUM_AGENTS
        H, W = self.occ_grid.shape
        self.agent_positions = []

        # 排除火源及缓冲带、出口、障碍物的区域
        forbidden_mask = np.zeros((H, W), dtype=bool)
        # 标记所有火源及缓冲带
        for (x, y) in FIRE_SOURCES:
            for dx in range(-FIRE_BUFFER_ZONE, FIRE_BUFFER_ZONE + 1):
                for dy in range(-FIRE_BUFFER_ZONE, FIRE_BUFFER_ZONE + 1):
                    nx, ny = x + dx, y + dy
                    if 0 <= nx < H and 0 <= ny < W:
                        forbidden_mask[nx, ny] = True
        # 标记出口和障碍物
        forbidden_mask[self.free_grid == 2] = True  # 出口
        forbidden_mask[self.occ_grid == 1] = True  # 障碍物

        # 有效区域：非禁止区域
        valid_positions = np.argwhere(~forbidden_mask)
        valid_count = len(valid_positions)

        if NUM_AGENTS > valid_count:
            NUM_AGENTS = valid_count
            self.reset_results()

        # 随机选择位置
        selected_indices = random.sample(range(valid_count), NUM_AGENTS)
        for idx in selected_indices:
            x, y = valid_positions[idx]
            self.agent_positions.append((int(x), int(y)))

        # 关键修复：初始化路径，包含初始位置
        self.agent_paths = [[pos] for pos in self.agent_positions]

    def adjust_agents_out_of_fire_zone(self):
        """仅调整落在新增火源缓冲带内的人员位置（不重置所有人员）"""
        H, W = self.occ_grid.shape
        # 生成新的禁止区域（所有火源+缓冲带）
        forbidden_mask = np.zeros((H, W), dtype=bool)
        for (x, y) in FIRE_SOURCES:
            for dx in range(-FIRE_BUFFER_ZONE, FIRE_BUFFER_ZONE + 1):
                for dy in range(-FIRE_BUFFER_ZONE, FIRE_BUFFER_ZONE + 1):
                    nx, ny = x + dx, y + dy
                    if 0 <= nx < H and 0 <= ny < W:
                        forbidden_mask[nx, ny] = True
        forbidden_mask[self.free_grid == 2] = True  # 出口
        forbidden_mask[self.occ_grid == 1] = True  # 障碍物

        # 有效区域
        valid_positions = np.argwhere(~forbidden_mask)
        if len(valid_positions) == 0:
            return

        # 检查每个人员是否在火源缓冲带内，若是则重新分配位置
        for i in range(len(self.agent_positions)):
            x, y = self.agent_positions[i]
            if forbidden_mask[x, y]:
                # 随机选一个有效位置替换
                new_pos = valid_positions[random.randint(0, len(valid_positions) - 1)]
                self.agent_positions[i] = (int(new_pos[0]), int(new_pos[1]))

    def initialize_exit_positions(self):
        """初始化出口位置（确保出口未被烟雾覆盖）"""
        self.exit_positions = [tuple(coord) for coord in np.argwhere(self.free_grid == 2)]
        # 移除被烟雾覆盖的出口（避免人员前往危险出口）
        self.exit_positions = [pos for pos in self.exit_positions
                               if self.smoke_map[pos[0], pos[1]] <= SMOKE_DANGER_THRESHOLD]

        if not self.exit_positions:
            # 如果所有出口都被烟雾覆盖，添加一个安全出口
            self.exit_positions = [(self.free_grid.shape[0] - 5, self.free_grid.shape[1] - 5)]
            print("警告：所有出口被烟雾覆盖，添加安全出口")

    def initialize_exit_assignments(self):
        """为每个人员分配最近的出口"""
        self.exit_positions_for_agents = []
        for i in range(NUM_AGENTS):
            min_dist = float('inf')
            closest_exit = None
            for exit_pos in self.exit_positions:
                dist = self.manhattan_distance(self.agent_positions[i], exit_pos)
                if dist < min_dist:
                    min_dist = dist
                    closest_exit = exit_pos
            self.exit_positions_for_agents.append(closest_exit)

    def manhattan_distance(self, pos1, pos2):
        """曼哈顿距离"""
        return abs(pos1[0] - pos2[0]) + abs(pos1[1] - pos2[1])

    def generate_smoke_map(self, initial_smoke=None):
        """生成烟雾浓度分布（修改：初始50ppm，持续上升+扩散）"""
        H, W = self.occ_grid.shape
        smoke = initial_smoke.copy() if initial_smoke is not None else np.zeros((H, W))

        # 1. 先衰减（极低衰减率，保证浓度上升）
        smoke = smoke * (1 - SMOKE_DECAY_RATE)

        # 2. 所有火源添加烟雾：首次添加50ppm，之后每次加生成率
        add_amount = SMOKE_INIT_CONCENTRATION if self.first_smoke_generation else SMOKE_GEN_RATE
        for (x0, y0) in FIRE_SOURCES:
            if 0 <= x0 < H and 0 <= y0 < W:
                smoke[x0, y0] += add_amount  # 火源处持续加烟雾

        # 首次生成后标记为False，后续按生成率添加
        if self.first_smoke_generation:
            self.first_smoke_generation = False

        # 3. 高斯扩散（模拟烟雾扩散）
        smoke = gaussian_filter(smoke, sigma=SMOKE_DIFFUSION_SIGMA)

        # 4. 限制最大值（避免溢出，同时保证浓度持续上升）
        smoke = np.clip(smoke, 0, 2000)  # 提高上限，允许浓度上升

        # 调试输出：打印第一个火源的烟雾值
        if self.current_time % 10 == 0 and FIRE_SOURCES:
            x, y = FIRE_SOURCES[0]
            print(f"时间步{self.current_time}：火源({x},{y})烟雾浓度={smoke[x, y]:.1f}ppm")

        return smoke

    def calculate_density(self, agents_positions, grid_size):
        """计算人员密度分布（精确版）"""
        H, W = grid_size
        density = np.zeros((H, W))

        # 统计每个网格的人数
        for (x, y) in agents_positions:
            if 0 <= x < H and 0 <= y < W:
                density[x, y] += 1

        # 转换为 人/m²（网格面积=RESOLUTION*RESOLUTION）
        density = density / (RESOLUTION * RESOLUTION)
        # 高斯平滑，模拟人员扩散的密度
        density = gaussian_filter(density, sigma=1.0)
        return density

    def calculate_capacity(self, density):
        """计算通行能力"""
        capacity = BASE_CAPACITY * (1 - DENSITY_CAPACITY_FACTOR * np.minimum(density, 1.0))
        capacity = np.maximum(capacity, 0.1)
        return capacity

    def is_in_fire_zone(self, pos):
        """判断位置是否在任意火源或缓冲带内（使用欧几里得距离）"""
        x, y = pos
        for (fx, fy) in FIRE_SOURCES:
            # 欧几里得距离判断是否在缓冲带内
            if ((x - fx) ** 2 + (y - fy) ** 2) ** 0.5 <= FIRE_BUFFER_ZONE:
                return True
        return False

    def a_star_search(self, start, exit_pos, smoke_map, capacity_map, grid_shape):
        """A*算法（强化规避逻辑：规避所有火源+高浓度烟雾）"""
        if start == exit_pos:
            return [start]

        open_set = []
        heapq.heappush(open_set, (self.heuristic(start, exit_pos), start))

        g_score = np.full(grid_shape, float('inf'))
        f_score = np.full(grid_shape, float('inf'))
        g_score[start] = 0
        f_score[start] = self.heuristic(start, exit_pos)
        came_from = {}

        while open_set:
            f, current = heapq.heappop(open_set)

            if current == exit_pos:
                break

            for neighbor in self.get_neighbors(current, grid_shape):
                # 核心规避规则（优先级从高到低）
                # 1. 跳过障碍物
                if self.occ_grid[neighbor] == 1:
                    continue
                # 2. 跳过所有火源/缓冲带（绝对禁止）
                if self.is_in_fire_zone(neighbor):
                    continue
                # 3. 跳过高浓度烟雾（超过危险阈值）
                if smoke_map[neighbor] > SMOKE_DANGER_THRESHOLD:
                    continue

                # 计算路径成本
                dx = abs(neighbor[0] - current[0])
                dy = abs(neighbor[1] - current[1])
                move_cost = 1.0 if dx == 0 or dy == 0 else 1.414  # 对角线成本
                tentative_g = g_score[current] + move_cost
                if tentative_g >= g_score[neighbor]:
                    continue

                # 更新路径
                came_from[neighbor] = current
                g_score[neighbor] = tentative_g

                # 烟雾成本（非线性放大，浓度越高成本越高）
                smoke_val = smoke_map[neighbor] / 2000  # 按新上限归一化
                smoke_cost = ALPHA * (smoke_val ** 3)  # 立方放大，强化高浓度规避
                # 拥堵成本（密度越高，成本越高）
                density_val = self.density_map[neighbor] if self.density_map[neighbor] > 0 else 0.01
                density_cost = 2.0 * density_val  # 拥堵成本权重
                # 综合成本
                capacity_val = capacity_map[neighbor]
                cost = smoke_cost + density_cost + BETA / capacity_val + GAMMA * self.heuristic(neighbor, exit_pos)
                f_score[neighbor] = g_score[neighbor] + cost

                heapq.heappush(open_set, (f_score[neighbor], neighbor))

        # 重建路径
        path = []
        current = exit_pos
        while current in came_from:
            path.append(current)
            current = came_from[current]
        path.append(start)
        path.reverse()

        return path if len(path) > 1 else [start]

    def get_neighbors(self, pos, grid_shape):
        """获取8-连通邻居（八方向移动）"""
        x, y = pos
        neighbors = []
        directions = [(-1, -1), (-1, 0), (-1, 1),
                      (0, -1), (0, 1),
                      (1, -1), (1, 0), (1, 1)]
        for dx, dy in directions:
            nx, ny = x + dx, y + dy
            if 0 <= nx < grid_shape[0] and 0 <= ny < grid_shape[1]:
                neighbors.append((nx, ny))
        return neighbors

    def heuristic(self, pos, exit_pos):
        """启发式函数"""
        return self.manhattan_distance(pos, exit_pos)

    def reset_simulation(self):
        """重置模拟状态（仅在主动点击“重置人员位置”时调用）"""
        self.initialize_agents()
        self.initialize_exit_assignments()
        self.smoke_map = np.zeros(self.occ_grid.shape)
        self.density_map = np.zeros(self.occ_grid.shape)
        self.capacity_map = np.zeros(self.occ_grid.shape)
        self.agent_paths = [[] for _ in range(NUM_AGENTS)]
        self.current_time = 0
        self.simulating = False
        self.first_smoke_generation = True  # 重置烟雾初始标记
        if self.simulation_timer:
            self.simulation_timer.stop()
        self.reset_results()

    def step_simulation(self):
        """执行一次模拟步骤（关键：动态计算最近出口）"""
        if not self.simulating or self.current_time >= SIMULATION_TIME:
            self.stop_simulation()
            return

        H, W = self.occ_grid.shape

        # 1. 更新烟雾
        self.smoke_map = self.generate_smoke_map(self.smoke_map)
        # 2. 更新密度
        self.density_map = self.calculate_density(self.agent_positions, (H, W))
        # 3. 更新通行能力
        self.capacity_map = self.calculate_capacity(self.density_map)

        # 4. 逐人规划路径并移动（八方向移动 + 伤亡处理）
        for i in range(NUM_AGENTS):
            # 跳过已疏散或已死亡人员
            if self.escaped_agents[i] or self.dead_agents[i]:
                continue

            x, y = self.agent_positions[i]

            # 检查是否已到达出口（疏散成功）
            if (x, y) in self.exit_positions:
                self.escaped_agents[i] = True
                continue

            # 检查当前位置是否烟雾超标（伤亡）
            if self.smoke_map[x, y] > SMOKE_DANGER_THRESHOLD:
                self.dead_agents[i] = True
                continue

            # 动态计算当前最近的可用出口
            min_dist = float('inf')
            closest_exit = None
            for exit_pos in self.exit_positions:
                if self.smoke_map[exit_pos[0], exit_pos[1]] <= SMOKE_DANGER_THRESHOLD:
                    dist = self.manhattan_distance((x, y), exit_pos)
                    if dist < min_dist:
                        min_dist = dist
                        closest_exit = exit_pos

            if closest_exit is None:
                continue

            # 重新规划路径（八方向移动）
            path = self.a_star_search(
                (x, y),
                closest_exit,
                self.smoke_map,
                self.capacity_map,
                (H, W)
            )

            # 移动到下一个点（八方向）
            if len(path) > 1:
                next_pos = path[1]
                # 二次校验：确保下一个点不是火源/高烟雾
                if not self.is_in_fire_zone(next_pos) and self.smoke_map[next_pos] <= SMOKE_DANGER_THRESHOLD:
                    self.agent_positions[i] = next_pos
                    self.agent_paths[i].append(self.agent_positions[i])

        # 5. 记录烟雾暴露（仅对未死亡人员）
        for i in range(NUM_AGENTS):
            if not self.dead_agents[i]:
                x, y = self.agent_positions[i]
                if 0 <= x < H and 0 <= y < W:
                    RESULTS['smoke_exposure'][i] += self.smoke_map[x, y] * TIME_STEP

        # 6. 检查是否全部撤离
        if all(self.escaped_agents[i] for i in range(NUM_AGENTS)):
            self.stop_simulation()

        self.current_time += TIME_STEP

    def start_simulation(self):
        """开始模拟"""
        if not self.simulating:
            self.simulating = True
            self.simulation_timer = QTimer()
            self.simulation_timer.timeout.connect(self.step_simulation)
            self.simulation_timer.start(int(TIME_STEP * 500))  # 加快模拟速度（500ms/步）



    # ----------------- 参数设置函数（核心修改：新增火源而非替换） -----------------
    def add_fire_source(self, position):
        """新增火源位置（不替换原有火源）"""
        global FIRE_SOURCES
        x, y = int(position[0]), int(position[1])
        H, W = self.occ_grid.shape

        # 检查坐标有效性
        if not (0 <= x < H and 0 <= y < W):
            print(f"火源坐标({x},{y})超出网格范围，添加失败")
            return

        # 检查是否已存在该火源（避免重复添加）
        fire_pos = (x, y)
        if fire_pos in FIRE_SOURCES:
            print(f"火源({x},{y})已存在，无需重复添加")
            return

        # 添加新火源
        FIRE_SOURCES.append(fire_pos)
        print(f"成功添加火源：{fire_pos}，当前所有火源：{FIRE_SOURCES}")

        # 刷新烟雾图（新火源立即生成初始50ppm烟雾）
        self.first_smoke_generation = True  # 新火源触发初始浓度
        self.smoke_map = self.generate_smoke_map(self.smoke_map)

        # 重新检查出口可用性（火源可能覆盖出口）
        self.initialize_exit_positions()

    def clear_all_fires(self):
        """清空所有火源（新增辅助函数）"""
        global FIRE_SOURCES
        FIRE_SOURCES = []
        self.first_smoke_generation = True
        self.smoke_map = np.zeros(self.occ_grid.shape)
        print("已清空所有火源，烟雾图重置")

    def set_smoke_decay_rate(self, value):
        """设置烟雾衰减率"""
        global SMOKE_DECAY_RATE
        SMOKE_DECAY_RATE = value / 1000.0  # 缩小缩放比例，避免衰减过快
        print(f"烟雾衰减率已设置为：{SMOKE_DECAY_RATE:.3f}")

    def set_smoke_gen_rate(self, value):
        """设置烟雾生成率"""
        global SMOKE_GEN_RATE
        SMOKE_GEN_RATE = float(value)
        print(f"烟雾生成率已设置为：{SMOKE_GEN_RATE}")

    def set_num_agents(self, value):
        """设置人员数量"""
        global NUM_AGENTS
        NUM_AGENTS = max(1, min(int(value), 200))  # 限制最大人数200
        self.reset_simulation()

    def set_simulation_time(self, value):
        """设置模拟时长"""
        global SIMULATION_TIME
        SIMULATION_TIME = max(1, int(value))

    def set_agent_positions(self, positions):
        """手动设置人员位置"""
        global NUM_AGENTS
        valid_pos = [(int(x), int(y)) for x, y in positions if
                     0 <= x < self.free_grid.shape[0] and 0 <= y < self.free_grid.shape[1]]
        # 过滤所有火源/缓冲带位置
        valid_pos = [pos for pos in valid_pos if not self.is_in_fire_zone(pos)]
        NUM_AGENTS = len(valid_pos)
        self.agent_positions = valid_pos
        self.reset_results()
        self.agent_paths = [[] for _ in range(NUM_AGENTS)]
        self.initialize_exit_assignments()

    def set_exit_positions(self, positions):
        """设置出口位置"""
        self.exit_positions = [(int(x), int(y)) for x, y in positions if
                               0 <= x < self.free_grid.shape[0] and 0 <= y < self.free_grid.shape[1]]
        self.initialize_exit_assignments()


    def get_visualization(self):
        """生成可视化图像（显示所有火源+烟雾+密度+网格线）"""
        H, W = self.occ_grid.shape
        visual_grid = np.zeros((H, W, 3), dtype=np.uint8)
        visual_grid[:, :, :] = 255  # 白色背景

        # 1. 绘制网格线（在底层，确保可见）
        grid_color = [180, 180, 180]  # 灰色，比之前更明显
        # 每5个网格绘制一条线，避免太密集
        for i in range(0, H, 2):
            cv2.line(visual_grid, (0, i), (W - 1, i), grid_color, 1)
            # 垂直网格线（每1格绘制一条，单像素宽）
        for j in range(0, W, 2):
            cv2.line(visual_grid, (j, 0), (j, H - 1), grid_color, 1)


        # 2. 绘制基础图层（覆盖网格线，但可通行区域仍可见网格线）
        # 障碍物（黑色）会覆盖网格线，所以障碍物区域看不到网格线
        visual_grid[self.occ_grid == 1] = [0, 0, 0]  # 障碍物（黑色）
        visual_grid[self.free_grid == 2] = [50, 205, 50]  # 出口（绿色）
        visual_grid[self.free_grid == 3] = [30, 144, 255]  # 楼梯（蓝色）

        # 3. 绘制拥堵密度图（叠加在网格线和基础图层上）
        density_colors = np.zeros((H, W, 3), dtype=np.uint8)
        # 低密度（<0.2）：浅青色
        mask_low = (self.density_map > 0) & (self.density_map <= DENSITY_LOW_THRESH)
        density_colors[mask_low] = [173, 216, 230]
        # 中密度（0.2-0.5）：橙色
        mask_mid = (self.density_map > DENSITY_LOW_THRESH) & (self.density_map <= DENSITY_MID_THRESH)
        density_colors[mask_mid] = [255, 165, 0]
        # 高密度/拥堵（>0.5）：红色
        mask_high = self.density_map > DENSITY_MID_THRESH
        density_colors[mask_high] = [255, 0, 0]
        # 叠加密度图（透明）
        visual_grid = cv2.addWeighted(visual_grid, 1 - DENSITY_ALPHA, density_colors, DENSITY_ALPHA, 0)

        # 4. 绘制烟雾图（叠加在网格线和基础图层上）
        smoke_concentration = np.clip(self.smoke_map, 0, 2000) / 2000
        smoke_colors = np.zeros((H, W, 3), dtype=np.uint8)
        smoke_colors[smoke_concentration <= 0.3] = [255, 255, 150]  # 低浓度
        smoke_colors[(smoke_concentration > 0.3) & (smoke_concentration <= 0.6)] = [255, 165, 0]  # 中浓度
        smoke_colors[smoke_concentration > 0.6] = [255, 0, 0]  # 高浓度
        visual_grid = cv2.addWeighted(visual_grid, 0.7, smoke_colors, 0.3, 0)

        # 5. 绘制人员位置（蓝色点，1像素大小）
        for i, (x, y) in enumerate(self.agent_positions):
            if 0 <= x < H and 0 <= y < W:
                # 疏散成功：绿色点
                if self.escaped_agents[i]:
                    cv2.circle(visual_grid, (y, x), 1, (0, 255, 0), -1)
                # 伤亡人员：红色X
                elif self.dead_agents[i]:
                    # 绘制红色十字
                    cv2.line(visual_grid, (y - 2, x - 2), (y + 2, x + 2), (255, 0, 0), 1)
                    cv2.line(visual_grid, (y - 2, x + 2), (y + 2, x - 2), (255, 0, 0), 1)
                # 正常人员：蓝色点
                else:
                    cv2.circle(visual_grid, (y, x), 1, (0, 0, 255), -1)

        # 6. 绘制路径（黄色线条）
        for path in self.agent_paths:
            if len(path) > 1:
                for j in range(len(path) - 1):
                    x1, y1 = path[j]
                    x2, y2 = path[j + 1]
                    if 0 <= x1 < H and 0 <= y1 < W and 0 <= x2 < H and 0 <= y2 < W:
                        cv2.line(visual_grid, (y1, x1), (y2, x2), (0, 255, 255), 1)

        # 7. 绘制所有火源（红色点）和缓冲区（粉红色，半径3）
        for (x, y) in FIRE_SOURCES:
            if 0 <= x < H and 0 <= y < W:
                # 火源核心（红色点，1像素大小）
                cv2.circle(visual_grid, (y, x), 1, (255, 0, 0), -1)
                # 缓冲区（粉红色，半径3）
                cv2.circle(visual_grid, (y, x), 3, (255, 182, 193), 1, cv2.LINE_AA)  # 粉红色

        return visual_grid


# ----------------- 交互式界面（修改：新增火源按钮+清空火源按钮） -----------------
class EvacuationSimulatorUI(QMainWindow):
    def __init__(self, simulator):
        super().__init__()
        self.simulator = simulator
        self.setWindowTitle("城市综合体疏散模拟系统（多火源+烟雾持续上升）")
        self.setGeometry(100, 100, 1400, 800)

        main_widget = QWidget()
        main_layout = QHBoxLayout()

        # 左侧：可视化区域
        self.canvas = EvacuationCanvas(self.simulator)
        self.canvas.setMinimumSize(900, 700)

        # 右侧：控制面板（新增清空火源按钮）
        control_panel = self.create_control_panel()

        main_layout.addWidget(self.canvas)
        main_layout.addWidget(control_panel)
        main_widget.setLayout(main_layout)
        self.setCentralWidget(main_widget)

        self.status_bar = self.statusBar()
        self.status_bar.showMessage("系统就绪 - 已加载默认网格（100x100）| 当前火源数量：0")

        # 界面更新定时器
        self.update_timer = QTimer()
        self.update_timer.timeout.connect(self.update_canvas)
        self.update_timer.start(50)

    def load_grid(self):
        """加载网格（仅初始化，不再重置人员）"""
        fire_count = len(FIRE_SOURCES)
        self.status_bar.showMessage(f"网格加载完成 - 当前火源数量：{fire_count} | 人员数量：{NUM_AGENTS}")
        self.canvas.update()

    def create_control_panel(self):
        """创建控制面板（修改：应用火源→新增火源，新增清空火源按钮）"""
        control_panel = QGroupBox("控制面板")
        control_layout = QVBoxLayout()

        # 1. 烟雾设置（修改：新增清空火源按钮）
        smoke_group = QGroupBox("🔥 火灾/烟雾设置")
        smoke_layout = QVBoxLayout()

        # 火源位置
        fire_layout = QHBoxLayout()
        fire_layout.addWidget(QLabel("火源坐标(X/Y):"))
        self.fire_x = QSpinBox()
        self.fire_x.setRange(0, self.simulator.occ_grid.shape[0] - 1)
        self.fire_x.setValue(15)  # 默认X坐标
        self.fire_y = QSpinBox()
        self.fire_y.setRange(0, self.simulator.occ_grid.shape[1] - 1)
        self.fire_y.setValue(20)  # 默认Y坐标

        # 修改：按钮文本改为“新增火源位置”
        fire_apply_btn = QPushButton("新增火源位置")
        fire_apply_btn.clicked.connect(
            lambda: self.add_fire_source_action()
        )
        fire_layout.addWidget(self.fire_x)
        fire_layout.addWidget(self.fire_y)
        fire_layout.addWidget(fire_apply_btn)

        # 新增：清空所有火源按钮
        clear_fire_btn = QPushButton("清空所有火源")
        clear_fire_btn.clicked.connect(self.clear_all_fires_action)
        fire_layout.addWidget(clear_fire_btn)

        smoke_layout.addLayout(fire_layout)

        # 烟雾生成率（调整滑块范围）
        gen_layout = QHBoxLayout()
        self.gen_label = QLabel(f"烟雾生成率：{SMOKE_GEN_RATE:.0f}")
        self.gen_slider = QSlider(Qt.Horizontal)
        self.gen_slider.setRange(5, 50)  # 5-50 ppm/步
        self.gen_slider.setValue(int(SMOKE_GEN_RATE))
        self.gen_slider.valueChanged.connect(self.update_smoke_gen)
        gen_layout.addWidget(self.gen_label)
        gen_layout.addWidget(self.gen_slider)
        smoke_layout.addLayout(gen_layout)

        # 烟雾衰减率（调整滑块范围，缩小缩放）
        decay_layout = QHBoxLayout()
        self.decay_label = QLabel(f"烟雾衰减率：{SMOKE_DECAY_RATE:.3f}")
        self.decay_slider = QSlider(Qt.Horizontal)
        self.decay_slider.setRange(0, 50)  # 0-0.05 衰减率
        self.decay_slider.setValue(int(SMOKE_DECAY_RATE * 1000))
        self.decay_slider.valueChanged.connect(self.update_smoke_decay)
        decay_layout.addWidget(self.decay_label)
        decay_layout.addWidget(self.decay_slider)
        smoke_layout.addLayout(decay_layout)

        # 烟雾图例（更新浓度范围）
        smoke_legend = QGroupBox("烟雾浓度图例")
        smoke_legend_layout = QHBoxLayout()
        smoke_legend_layout.addWidget(self._create_color_label("#FFFA96", "低浓度 (50-600ppm)"))
        smoke_legend_layout.addWidget(self._create_color_label("#FFA500", "中浓度 (600-1200ppm)"))
        smoke_legend_layout.addWidget(self._create_color_label("#FF0000", "高浓度 (>1200ppm)"))
        smoke_legend.setLayout(smoke_legend_layout)
        smoke_layout.addWidget(smoke_legend)

        smoke_group.setLayout(smoke_layout)

        # 2. 人员设置
        agent_group = QGroupBox("👥 人员设置")
        agent_layout = QVBoxLayout()

        num_agent_layout = QHBoxLayout()
        num_agent_layout.addWidget(QLabel("人员数量："))
        self.num_agent_spin = QSpinBox()
        self.num_agent_spin.setRange(1, 200)
        self.num_agent_spin.setValue(NUM_AGENTS)
        self.num_agent_spin.valueChanged.connect(self.update_num_agents)
        num_agent_layout.addWidget(self.num_agent_spin)
        agent_layout.addLayout(num_agent_layout)

        agent_btn_layout = QHBoxLayout()
        reset_agent_btn = QPushButton("重置人员位置")
        reset_agent_btn.clicked.connect(self.simulator.reset_simulation)
        set_agent_btn = QPushButton("手动设置人员位置")
        set_agent_btn.clicked.connect(self.toggle_agent_setting)
        agent_btn_layout.addWidget(reset_agent_btn)
        agent_btn_layout.addWidget(set_agent_btn)
        agent_layout.addLayout(agent_btn_layout)

        agent_group.setLayout(agent_layout)

        # 3. 模拟控制
        sim_group = QGroupBox("▶️ 模拟控制")
        sim_layout = QVBoxLayout()

        sim_time_layout = QHBoxLayout()
        sim_time_layout.addWidget(QLabel("模拟时长："))
        self.sim_time_spin = QSpinBox()
        self.sim_time_spin.setRange(10, 1000)
        self.sim_time_spin.setValue(SIMULATION_TIME)
        self.sim_time_spin.valueChanged.connect(self.update_sim_time)
        sim_time_layout.addWidget(self.sim_time_spin)
        sim_time_layout.addWidget(QLabel("秒"))
        sim_layout.addLayout(sim_time_layout)

        sim_btn_layout = QHBoxLayout()
        self.start_btn = QPushButton("开始模拟")
        self.start_btn.clicked.connect(self.start_simulation)
        self.stop_btn = QPushButton("停止模拟")
        self.stop_btn.setEnabled(False)
        self.stop_btn.clicked.connect(self.stop_simulation)
        sim_btn_layout.addWidget(self.start_btn)
        sim_btn_layout.addWidget(self.stop_btn)
        sim_layout.addLayout(sim_btn_layout)

        self.sim_status = QLabel("模拟状态：未开始")
        sim_layout.addWidget(self.sim_status)

        sim_group.setLayout(sim_layout)

        # 4. 拥堵密度
        density_group = QGroupBox("🚦 拥堵密度设置")
        density_layout = QVBoxLayout()

        # 拥堵密度图例
        density_legend = QGroupBox("人员密度图例（人/m²）")
        density_legend_layout = QHBoxLayout()
        density_legend_layout.addWidget(self._create_color_label("#ADD8E6", "低密度 (<0.2)"))
        density_legend_layout.addWidget(self._create_color_label("#FFA500", "中密度 (0.2-0.5)"))
        density_legend_layout.addWidget(self._create_color_label("#FF0000", "高密度/拥堵 (>0.5)"))
        density_legend.setLayout(density_legend_layout)
        density_layout.addWidget(density_legend)

        # 密度透明度调节
        density_alpha_layout = QHBoxLayout()
        self.density_alpha_label = QLabel(f"密度图透明度：{DENSITY_ALPHA:.1f}")
        self.density_alpha_slider = QSlider(Qt.Horizontal)
        self.density_alpha_slider.setRange(1, 10)
        self.density_alpha_slider.setValue(int(DENSITY_ALPHA * 10))
        self.density_alpha_slider.valueChanged.connect(self.update_density_alpha)
        density_alpha_layout.addWidget(self.density_alpha_label)
        density_alpha_layout.addWidget(self.density_alpha_slider)
        density_layout.addLayout(density_alpha_layout)

        density_group.setLayout(density_layout)

        # 5. 评价指标
        metrics_group = QGroupBox("📊 疏散指标")
        metrics_layout = QVBoxLayout()
        self.metrics_table = QTableWidget(4, 2)
        self.metrics_table.setHorizontalHeaderLabels(["指标", "数值"])
        self.metrics_table.setVerticalHeaderLabels(["平均疏散时间", "平均烟雾暴露", "平均安全评分", "平均密度"])
        self.metrics_table.setColumnWidth(0, 120)
        self.metrics_table.setColumnWidth(1, 100)
        metrics_layout.addWidget(self.metrics_table)
        metrics_group.setLayout(metrics_layout)

        # 组装控制面板
        control_layout.addWidget(smoke_group)
        control_layout.addWidget(agent_group)
        control_layout.addWidget(sim_group)
        control_layout.addWidget(density_group)
        control_layout.addWidget(metrics_group)
        control_layout.addStretch()

        control_panel.setLayout(control_layout)
        return control_panel

    # ----------------- 新增/修改的界面事件处理 -----------------
    def add_fire_source_action(self):
        """新增火源的界面动作（更新状态栏）"""
        x = self.fire_x.value()
        y = self.fire_y.value()
        self.simulator.add_fire_source((x, y))
        # 更新状态栏显示火源数量
        fire_count = len(FIRE_SOURCES)
        self.status_bar.showMessage(f"已新增火源({x},{y}) | 当前火源数量：{fire_count} | 人员数量：{NUM_AGENTS}")
        self.canvas.update()

    def clear_all_fires_action(self):
        """清空所有火源的界面动作"""
        self.simulator.clear_all_fires()
        self.status_bar.showMessage(f"已清空所有火源 | 当前火源数量：0 | 人员数量：{NUM_AGENTS}")
        self.canvas.update()

    # ----------------- 辅助函数 -----------------
    def _create_color_label(self, color, text):
        """创建颜色图例标签"""
        widget = QWidget()
        layout = QHBoxLayout(widget)
        layout.setContentsMargins(0, 0, 0, 0)

        color_label = QLabel()
        color_label.setStyleSheet(f"background-color: {color}; width: 15px; height: 15px;")
        color_label.setFixedSize(15, 15)

        text_label = QLabel(text)
        text_label.setFixedWidth(120)  # 加宽标签，显示完整浓度范围

        layout.addWidget(color_label)
        layout.addWidget(text_label)
        return widget

    # ----------------- 原有事件处理函数 -----------------
    def update_smoke_gen(self, value):
        """更新烟雾生成率"""
        self.simulator.set_smoke_gen_rate(value)
        self.gen_label.setText(f"烟雾生成率：{value:.0f}")

    def update_smoke_decay(self, value):
        """更新烟雾衰减率（缩小缩放）"""
        self.simulator.set_smoke_decay_rate(value)
        self.decay_label.setText(f"烟雾衰减率：{value / 1000:.3f}")

    def update_num_agents(self, value):
        """更新人员数量"""
        self.simulator.set_num_agents(value)
        self.status_bar.showMessage(f"人员数量已设置为：{value} | 当前火源数量：{len(FIRE_SOURCES)}")

    def update_sim_time(self, value):
        """更新模拟时长"""
        self.simulator.set_simulation_time(value)

    def update_density_alpha(self, value):
        """更新密度图透明度"""
        global DENSITY_ALPHA
        DENSITY_ALPHA = value / 10.0
        self.density_alpha_label.setText(f"密度图透明度：{DENSITY_ALPHA:.1f}")
        self.canvas.update()

    def toggle_agent_setting(self):
        """切换手动设置人员模式"""
        self.canvas.set_agent_setting_mode(not self.canvas.agent_setting_mode)
        self.status_bar.showMessage(
            "已进入手动设置人员模式 - 点击画布添加人员" if self.canvas.agent_setting_mode else
            f"已退出手动设置人员模式 | 当前火源数量：{len(FIRE_SOURCES)}"
        )

    def start_simulation(self):
        """开始模拟"""
        self.simulator.start_simulation()
        self.start_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self.sim_status.setText("模拟状态：运行中")

    def stop_simulation(self):
        """停止模拟（新增伤亡统计、路径轨迹和指标更新）"""
        try:
            # 确保在停止前检查 simulation_timer 是否存在
            if hasattr(self, 'simulation_timer') and self.simulation_timer:
                self.simulation_timer.stop()
                self.simulation_timer = None

            # 重置模拟状态
            self.simulating = False
            self.start_btn.setEnabled(True)
            self.stop_btn.setEnabled(False)
            self.sim_status.setText("模拟状态：已停止")

            # 计算疏散结果
            escaped_count = sum(self.simulator.escaped_agents)
            dead_count = sum(self.simulator.dead_agents)
            total_agents = len(self.simulator.agent_positions)

            # 保存结果
            RESULTS['time_to_exit'] = [len(path) * TIME_STEP for path in self.simulator.agent_paths]
            for i in range(NUM_AGENTS):
                RESULTS['safety_score'][i] = 1 / (1 + RESULTS['smoke_exposure'][i])
            RESULTS['agent_paths'] = self.simulator.agent_paths

            # 打印模拟报告
            print("\n" + "=" * 50)
            print("模拟完成报告")
            print("=" * 50)
            print(f"总人数: {total_agents} 人")
            print(f"成功疏散: {escaped_count} 人 ({escaped_count / total_agents:.1%})")
            print(f"人员伤亡: {dead_count} 人 ({dead_count / total_agents:.1%})")
            print(f"平均疏散时间: {np.mean(RESULTS['time_to_exit']):.1f} 秒")
            print(f"平均烟雾暴露: {np.mean(RESULTS['smoke_exposure']):.1f} ppm·s")
            print(f"平均安全评分: {np.mean(RESULTS['safety_score']):.3f}")
            print("=" * 50 + "\n")

            # ====== 优化疏散路径轨迹输出 ======
            print("\n=== 详细疏散路径轨迹 ===")
            for i in range(NUM_AGENTS):
                if self.simulator.escaped_agents[i]:
                    print(f"人员 {i + 1} (疏散成功) 路径: {len(RESULTS['agent_paths'][i])} 步")
                    print("   路径坐标序列:")
                    for step, (x, y) in enumerate(RESULTS['agent_paths'][i]):
                        print(f"     步骤 {step:2d}: ({x:3d}, {y:3d})")
                    print()
                elif self.simulator.dead_agents[i]:
                    x, y = self.simulator.agent_positions[i]
                    print(f"人员 {i + 1} (伤亡): 位置 ({x}, {y}) | 烟雾浓度={self.simulator.smoke_map[x, y]:.1f} ppm")
            # ===================================

            # ====== 更新评价指标表格 ======
            self.update_metrics()
            # ============================

            # 重置状态
            self.simulator.reset_results()
            self.simulator.reset_simulation()
            print("模拟已停止。")
            self.status_bar.showMessage(f"模拟完成 | 疏散成功: {escaped_count} | 伤亡: {dead_count}")
        except Exception as e:
            print(f"停止模拟时发生错误: {e}")
            self.status_bar.showMessage("模拟停止时发生错误，请检查日志")

    def update_metrics(self):
        """更新评价指标"""
        if len(RESULTS['time_to_exit']) == 0:
            return

        avg_time = np.mean(RESULTS['time_to_exit'])
        avg_smoke = np.mean(RESULTS['smoke_exposure'])
        avg_safety = np.mean(RESULTS['safety_score'])
        avg_density = np.mean(self.simulator.density_map)

        self.metrics_table.setItem(0, 1, QTableWidgetItem(f"{avg_time:.1f} 秒"))
        self.metrics_table.setItem(1, 1, QTableWidgetItem(f"{avg_smoke:.1f} ppm·s"))
        self.metrics_table.setItem(2, 1, QTableWidgetItem(f"{avg_safety:.3f}"))
        self.metrics_table.setItem(3, 1, QTableWidgetItem(f"{avg_density:.2f} 人/m²"))

    def update_canvas(self):
        """更新画布"""
        self.canvas.update()
        # 实时更新密度指标
        if self.simulator.simulating:
            avg_density = np.mean(self.simulator.density_map)
            self.metrics_table.setItem(3, 1, QTableWidgetItem(f"{avg_density:.2f} 人/m²"))


# ----------------- 可视化画布 -----------------
class EvacuationCanvas(QWidget):
    def __init__(self, simulator):
        super().__init__()
        self.simulator = simulator
        self.setMouseTracking(True)
        self.agent_setting_mode = False
        self.smoke_setting_mode = False
        self.scale = 5  # 放大网格（便于观察）  8.0
        self.min_scale = 1.0   #原先为2.0
        self.max_scale = 15.0
        self.grid_size = None
        self.temp_agent_pos = []

    def paintEvent(self, event):
        """绘制画布"""
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)

        # 获取可视化图像
        viz = self.simulator.get_visualization()
        H, W = viz.shape[:2]
        self.grid_size = (H, W)

        # 转换为QImage
        q_img = QImage(viz.data, W, H, W * 3, QImage.Format_RGB888)
        # 缩放
        scaled_img = q_img.scaled(int(W * self.scale), int(H * self.scale), Qt.KeepAspectRatio)
        painter.drawImage(0, 0, scaled_img)

        # 手动添加人员的临时标记
        if self.agent_setting_mode:
            painter.setPen(QPen(Qt.blue, 3))
            for (x, y) in self.temp_agent_pos:
                sx = int(x * self.scale)
                sy = int(y * self.scale)
                painter.drawEllipse(sy, sx, int(3 * self.scale), int(3 * self.scale))

    def wheelEvent(self, event):
        """滚轮缩放"""
        if event.angleDelta().y() > 0:
            self.scale = min(self.scale * 1.1, self.max_scale)
        else:
            self.scale = max(self.scale / 1.1, self.min_scale)
        self.update()

    def mousePressEvent(self, event):
        """鼠标点击事件"""
        if event.button() == Qt.LeftButton and self.grid_size is not None and self.agent_setting_mode:
            # 计算网格坐标
            x_win = event.x() / self.scale
            y_win = event.y() / self.scale
            H, W = self.grid_size
            grid_x = int(min(max(y_win, 0), H - 1))
            grid_y = int(min(max(x_win, 0), W - 1))

            # 检查是否在任意火源/缓冲带内
            if not self.simulator.is_in_fire_zone((grid_x, grid_y)) and self.simulator.occ_grid[grid_x, grid_y] == 0:
                self.temp_agent_pos.append((grid_x, grid_y))
                self.simulator.set_agent_positions(self.temp_agent_pos)
                self.update()

    def set_agent_setting_mode(self, enabled):
        """设置人员手动添加模式"""
        self.agent_setting_mode = enabled
        if enabled:
            self.setCursor(QCursor(Qt.CrossCursor))
            self.temp_agent_pos = self.simulator.agent_positions.copy()
        else:
            self.setCursor(QCursor(Qt.ArrowCursor))


# ----------------- 主程序 -----------------
def main():
    # 创建默认网格目录
    if not os.path.exists(GRID_DIR):
        os.makedirs(GRID_DIR)
        # 生成默认网格（100x100，无障碍物，右下角出口）
        default_grid = np.zeros((100, 100))
        default_exit = np.zeros((100, 100))
        default_exit[-5, -5] = 1  # 出口位置
        np.save(OCCUPANCY_GRID, default_grid)
        np.save(EXITS_MASK, default_exit)
        np.save(STAIRS_MASK, default_grid)
        print(f"已创建默认网格文件在 {GRID_DIR}")

    app = QApplication(sys.argv)
    simulator = EvacuationSimulator()
    window = EvacuationSimulatorUI(simulator)
    window.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()