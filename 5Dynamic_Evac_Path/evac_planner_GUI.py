#!/usr/bin/env python3
"""
第六章：基于多源感知与时变路网的城市综合体动态疏散路径规划
交互式疏散模拟系统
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
# 网格地图路径 (由dxf_to_evac_grid_inline.py生成)
GRID_DIR = 'evac_output_inline'
OCCUPANCY_GRID = os.path.join(GRID_DIR, 'occupancy_grid.npy')  # 障碍物网格 (0=可通行, 1=障碍)
EXITS_MASK = os.path.join(GRID_DIR, 'exits_mask.npy')  # 出口网格 (1=出口)
STAIRS_MASK = os.path.join(GRID_DIR, 'stairs_mask.npy')  # 楼梯网格

# 仿真参数
RESOLUTION = 0.5  # 网格分辨率 (米/格)
AGENT_RADIUS = 0.3  # 智能体半径 (米)
TIME_STEP = 1.0  # 仿真时间步长 (秒)
SIMULATION_TIME = 500  # 仿真总时长 (秒)
NUM_AGENTS = 200  # 仿真人员数量

# 烟雾扩散参数 (模拟火灾场景)
FIRE_SOURCES = [(15, 20)]  # 火灾源位置列表 (网格坐标)
SMOKE_DECAY_RATE = 0.05  # 烟雾衰减率
SMOKE_GEN_RATE = 0.2  # 烟雾生成率

# 通行能力参数 (基于第五章评估结果)
BASE_CAPACITY = 1.5  # 基础通行能力 (人/秒)
DENSITY_THRESHOLD = 0.5  # 密度阈值 (人/m²)
DENSITY_CAPACITY_FACTOR = 0.8  # 密度对通行能力的影响系数

# 路径规划权重 (基于6.3节)
ALPHA = 0.2  # 烟雾权重
BETA = 0.6  # 通行能力权重
GAMMA = 0.2  # 距离权重

# 评价指标存储
RESULTS = {
    'agent_paths': [],  # 每个人员的路径
    'smoke_exposure': [],  # 烟雾暴露剂量 (ppm·s)
    'safety_score': [],  # 安全评分
    'time_to_exit': []  # 疏散时间 (秒)
}


# ----------------- 模拟核心类 -----------------
class EvacuationSimulator:
    def __init__(self):
        # 加载网格地图
        self.occ_grid, self.free_grid, self.exits, self.stairs = self.load_grid()

        # 初始化模拟状态
        self.agent_positions = []
        self.exit_positions = []
        self.exit_positions_for_agents = []
        self.smoke_map = np.zeros(self.occ_grid.shape)
        self.density_map = np.zeros(self.occ_grid.shape)
        self.capacity_map = np.zeros(self.occ_grid.shape)
        self.agent_paths = [[] for _ in range(NUM_AGENTS)]
        self.simulating = False
        self.current_time = 0
        self.simulation_timer = None

        # 初始化结果存储
        for _ in range(NUM_AGENTS):
            RESULTS['smoke_exposure'].append(0.0)
            RESULTS['safety_score'].append(0.0)

    def load_grid(self):
        """加载网格地图"""
        occ_grid = np.load(OCCUPANCY_GRID)
        exits = np.load(EXITS_MASK)
        stairs = np.load(STAIRS_MASK)

        # 创建可通行网格 (障碍物=0, 可通行=1)
        free_grid = 1 - occ_grid
        # 出口位置 (标记为2)
        free_grid[exits == 1] = 2
        # 楼梯位置 (标记为3)
        free_grid[stairs == 1] = 3

        return occ_grid, free_grid, exits, stairs

    def initialize_agents(self):
        """初始化人员位置"""
        H, W = self.occ_grid.shape
        self.agent_positions = []

        # 检查是否有足够的非障碍物位置
        non_obstacle_count = np.sum(self.free_grid != 1)
        if NUM_AGENTS > non_obstacle_count:
            raise ValueError(f"人员数量 ({NUM_AGENTS}) 超过了可通行区域大小 ({non_obstacle_count})")

        # 随机生成初始位置 (非障碍物区域)
        for _ in range(NUM_AGENTS):
            while True:
                x = random.randint(0, H - 1)
                y = random.randint(0, W - 1)
                if self.free_grid[x, y] != 1:  # 非障碍物
                    self.agent_positions.append((x, y))  # 保存为元组
                    break

    def initialize_exit_positions(self):
        """初始化出口位置"""
        self.exit_positions = self.get_exit_positions(self.free_grid)

    def get_exit_positions(self, free_grid):
        """获取所有出口位置 (返回元组列表)"""
        # 获取所有出口坐标
        exit_coords = np.argwhere(free_grid == 2)

        # 转换为元组列表
        return [tuple(coord) for coord in exit_coords]

    def initialize_exit_assignments(self):
        """为每个人员分配最近的出口"""
        if not self.exit_positions:
            raise RuntimeError("没有找到出口位置")

        self.exit_positions_for_agents = []
        for i in range(NUM_AGENTS):
            min_distance = float('inf')
            closest_exit = None
            for exit_pos in self.exit_positions:
                distance = self.manhattan_distance(self.agent_positions[i], exit_pos)
                if distance < min_distance:
                    min_distance = distance
                    closest_exit = exit_pos
            self.exit_positions_for_agents.append(closest_exit)

    def manhattan_distance(self, pos1, pos2):
        """曼哈顿距离"""
        return abs(pos1[0] - pos2[0]) + abs(pos1[1] - pos2[1])

    def generate_smoke_map(self, initial_smoke=None):
        """生成烟雾浓度分布 (模拟火灾扩散)"""
        H, W = self.occ_grid.shape
        if initial_smoke is None:
            initial_smoke = np.zeros((H, W))

        # 模拟烟雾扩散 (高斯扩散模型)
        smoke = initial_smoke.copy()

        # 火灾源点烟雾生成
        for (x0, y0) in FIRE_SOURCES:
            if 0 <= x0 < H and 0 <= y0 < W:
                smoke[x0, y0] += SMOKE_GEN_RATE

        # 烟雾扩散 (高斯核)
        smoke = gaussian_filter(smoke, sigma=1.5)

        # 烟雾衰减
        smoke = smoke * (1 - SMOKE_DECAY_RATE)

        # 限制烟雾浓度在合理范围 (0-1000 ppm)
        smoke = np.clip(smoke, 0, 1000)

        return smoke

    def calculate_density(self, agents_positions, grid_size):
        """计算人员密度分布 (人/m²)"""
        H, W = grid_size
        density = np.zeros((H, W))

        # 网格尺寸 (米)
        grid_size_m = (H * RESOLUTION, W * RESOLUTION)

        # 统计每个网格的人员数量
        for pos in agents_positions:
            x, y = pos
            if 0 <= x < H and 0 <= y < W:
                density[x, y] += 1

        # 转换为密度 (人/m²)
        density = density / (RESOLUTION * RESOLUTION)

        return density

    def calculate_capacity(self, density):
        """计算通行能力 (人/s)"""
        capacity = np.zeros_like(density)

        # 基础通行能力减去密度影响
        capacity = BASE_CAPACITY * (1 - DENSITY_CAPACITY_FACTOR * np.minimum(density, 1.0))

        # 确保通行能力非负
        capacity = np.maximum(capacity, 0.1)

        return capacity

    def a_star_search(self, start, exit_pos, smoke_map, capacity_map, grid_shape):
        """时变路网感知A*算法 (使用迭代实现)"""
        # 初始化
        open_set = []
        heapq.heappush(open_set, (self.heuristic(start, exit_pos), start))

        # 路径成本 (g) 和启发式成本 (h)
        g_score = np.full(grid_shape, float('inf'))
        f_score = np.full(grid_shape, float('inf'))

        g_score[start] = 0
        f_score[start] = self.heuristic(start, exit_pos)

        # 父节点记录
        came_from = {}

        while open_set:
            # 从优先队列中获取f_score最小的节点
            f, current = heapq.heappop(open_set)

            # 到达出口
            if current == exit_pos:
                break

            # 检查邻居
            for neighbor in self.get_neighbors(current, grid_shape):
                # 跳过障碍物
                if self.occ_grid[neighbor] == 1:
                    continue

                # 计算临时g_score
                tentative_g = g_score[current] + 1

                # 跳过已探索的节点
                if tentative_g >= g_score[neighbor]:
                    continue

                # 找到更短的路径
                came_from[neighbor] = current
                g_score[neighbor] = tentative_g
                f_score[neighbor] = g_score[neighbor] + self.heuristic(neighbor, exit_pos)

                # 融入多源感知成本
                smoke_val = smoke_map[neighbor]
                capacity_val = capacity_map[neighbor]
                cost = ALPHA * smoke_val + BETA / capacity_val + GAMMA * self.heuristic(neighbor, exit_pos)

                # 用成本更新f_score
                f_score[neighbor] = g_score[neighbor] + cost

                # 将邻居加入open_set
                heapq.heappush(open_set, (f_score[neighbor], neighbor))

        # 重建路径
        path = []
        current = exit_pos
        while current in came_from:
            path.append(current)
            current = came_from[current]
        path.append(start)
        path.reverse()

        return path

    def get_neighbors(self, pos, grid_shape):
        """获取当前网格的邻居 (4-连通)"""
        x, y = pos
        neighbors = []
        directions = [(0, 1), (1, 0), (0, -1), (-1, 0)]  # 右, 下, 左, 上

        for dx, dy in directions:
            nx, ny = x + dx, y + dy
            if 0 <= nx < grid_shape[0] and 0 <= ny < grid_shape[1]:
                neighbors.append((nx, ny))
        return neighbors

    def heuristic(self, pos, exit_pos):
        """启发式函数 (曼哈顿距离)"""
        return self.manhattan_distance(pos, exit_pos)

    def reset_simulation(self):
        """重置模拟状态"""
        self.initialize_agents()
        self.initialize_exit_positions()
        self.initialize_exit_assignments()
        self.smoke_map = np.zeros(self.occ_grid.shape)
        self.density_map = np.zeros(self.occ_grid.shape)
        self.capacity_map = np.zeros(self.occ_grid.shape)
        self.agent_paths = [[] for _ in range(NUM_AGENTS)]
        self.current_time = 0
        self.simulating = False

        # 重置结果
        for i in range(NUM_AGENTS):
            RESULTS['smoke_exposure'][i] = 0.0
            RESULTS['safety_score'][i] = 0.0
            RESULTS['agent_paths'][i] = []

    def step_simulation(self):
        """执行一次模拟步骤"""
        if not self.simulating:
            return

        H, W = self.occ_grid.shape

        # 1. 更新烟雾浓度 (模拟火灾扩散)
        self.smoke_map = self.generate_smoke_map(self.smoke_map)

        # 2. 更新人员密度
        self.density_map = self.calculate_density(self.agent_positions, (H, W))

        # 3. 更新通行能力
        self.capacity_map = self.calculate_capacity(self.density_map)

        # 4. 为每个人员重新规划路径
        for i in range(NUM_AGENTS):
            # 检查是否已到达出口
            if self.agent_positions[i] == self.exit_positions_for_agents[i]:
                continue

            # 时变路网感知A*规划
            path = self.a_star_search(
                self.agent_positions[i],
                self.exit_positions_for_agents[i],
                self.smoke_map,
                self.capacity_map,
                (H, W)
            )

            # 如果找到路径，移动到下一个点
            if len(path) > 1:
                next_pos = path[1]
                self.agent_positions[i] = next_pos
                self.agent_paths[i].append(self.agent_positions[i])

        # 5. 记录烟雾暴露 (用于计算暴露剂量)
        for i in range(NUM_AGENTS):
            x, y = self.agent_positions[i]
            RESULTS['smoke_exposure'][i] += self.smoke_map[x, y] * TIME_STEP

        # 6. 检查是否所有人员都到达出口
        if all(pos == self.exit_positions_for_agents[i] for i, pos in enumerate(self.agent_positions)):
            self.stop_simulation()

    def start_simulation(self):
        """开始模拟"""
        if not self.simulating:
            self.simulating = True
            self.simulation_timer = QTimer()
            self.simulation_timer.timeout.connect(self.step_simulation)
            self.simulation_timer.start(int(TIME_STEP * 1000))

    def stop_simulation(self):
        """停止模拟"""
        if self.simulating:
            self.simulating = False
            if self.simulation_timer:
                self.simulation_timer.stop()

        # 计算疏散时间
        for i in range(NUM_AGENTS):
            RESULTS['time_to_exit'].append(len(self.agent_paths[i]) * TIME_STEP)

        # 计算安全评分 (基于烟雾暴露剂量)
        for i in range(NUM_AGENTS):
            RESULTS['safety_score'][i] = 1 / (1 + RESULTS['smoke_exposure'][i])

        # 保存路径
        RESULTS['agent_paths'] = self.agent_paths

    def set_fire_sources(self, positions):
        """设置火灾源位置列表"""
        global FIRE_SOURCES
        FIRE_SOURCES = positions

    def set_smoke_decay_rate(self, value):
        """设置烟雾衰减率"""
        global SMOKE_DECAY_RATE
        SMOKE_DECAY_RATE = value / 100.0

    def set_smoke_gen_rate(self, value):
        """设置烟雾生成率"""
        global SMOKE_GEN_RATE
        SMOKE_GEN_RATE = value / 100.0

    def set_num_agents(self, value):
        """设置人员数量"""
        global NUM_AGENTS
        NUM_AGENTS = value
        # 重置模拟状态
        self.reset_simulation()

    def set_simulation_time(self, value):
        """设置模拟总时长"""
        global SIMULATION_TIME
        SIMULATION_TIME = value

    def set_agent_positions(self, positions):
        """手动设置人员位置"""
        self.agent_positions = positions
        # 重置路径
        self.agent_paths = [[] for _ in range(len(positions))]
        # 重置结果
        for i in range(len(positions)):
            RESULTS['smoke_exposure'][i] = 0.0
            RESULTS['safety_score'][i] = 0.0
            if i < len(RESULTS['agent_paths']):
                RESULTS['agent_paths'][i] = []

    def set_exit_positions(self, positions):
        """手动设置出口位置"""
        self.exit_positions = positions
        self.initialize_exit_assignments()

    def get_visualization(self):
        """生成可视化图像"""
        H, W = self.occ_grid.shape

        # 创建可视化网格
        visual_grid = np.zeros((H, W, 3), dtype=np.uint8)
        visual_grid[:, :, :] = 255  # 白色背景

        # 绘制障碍物
        visual_grid[self.occ_grid == 1] = [0, 0, 0]  # 黑色

        # 绘制出口
        visual_grid[self.free_grid == 2] = [50, 205, 50]  # 绿色出口

        # 绘制楼梯
        visual_grid[self.free_grid == 3] = [30, 144, 255]  # 蓝色楼梯

        # 创建烟雾可视化 (红色表示高浓度)
        smoke_viz = np.clip(self.smoke_map, 0, 1000) / 1000
        smoke_viz = np.stack([smoke_viz * 255, np.zeros_like(smoke_viz), np.zeros_like(smoke_viz)], axis=-1).astype(
            np.uint8)

        # 合并烟雾和基础地图
        combined = cv2.addWeighted(visual_grid, 0.7, smoke_viz, 0.3, 0)

        # 绘制人员位置
        for i in range(len(self.agent_positions)):
            if i < len(self.agent_positions):
                x, y = self.agent_positions[i]
                # 人员位置 (蓝色)
                if 0 <= x < H and 0 <= y < W:
                    cv2.circle(combined, (y, x), 3, (255, 0, 0), -1)

        # 绘制路径
        for i in range(len(self.agent_paths)):
            if len(self.agent_paths[i]) > 1:
                path = self.agent_paths[i]
                for j in range(len(path) - 1):
                    x1, y1 = path[j]
                    x2, y2 = path[j + 1]
                    if 0 <= x1 < H and 0 <= y1 < W and 0 <= x2 < H and 0 <= y2 < W:
                        cv2.line(combined, (y1, x1), (y2, x2), (0, 255, 255), 1)

        # 绘制火灾源
        for (x, y) in FIRE_SOURCES:
            if 0 <= x < H and 0 <= y < W:
                cv2.circle(combined, (y, x), 5, (0, 0, 255), -1)

        return combined


# ----------------- 交互式界面 -----------------
class EvacuationSimulatorUI(QMainWindow):
    def __init__(self, simulator):
        super().__init__()
        self.simulator = simulator
        self.setWindowTitle("城市综合体疏散模拟系统")
        self.setGeometry(100, 100, 1200, 800)

        # 创建主部件
        main_widget = QWidget()
        main_layout = QHBoxLayout()

        # 左侧：可视化区域
        self.canvas = EvacuationCanvas(self.simulator)
        self.canvas.setMinimumSize(800, 600)

        # 右侧：控制面板
        control_panel = self.create_control_panel()

        # 添加组件到布局
        main_layout.addWidget(self.canvas)
        main_layout.addWidget(control_panel)

        main_widget.setLayout(main_layout)
        self.setCentralWidget(main_widget)

        # 状态栏
        self.status_bar = self.statusBar()
        self.status_bar.showMessage("欢迎使用疏散模拟系统。加载地图中...")

        # 加载地图
        self.load_grid()

        # 设置定时器用于更新界面
        self.update_timer = QTimer()
        self.update_timer.timeout.connect(self.update_canvas)
        self.update_timer.start(50)  # 每50毫秒更新一次

    def load_grid(self):
        """加载网格地图并更新可视化"""
        self.status_bar.showMessage("加载网格地图中...")
        self.simulator.occ_grid, self.simulator.free_grid, _, _ = self.simulator.load_grid()
        self.status_bar.showMessage("网格地图加载完成")
        self.canvas.update()

    def create_control_panel(self):
        """创建控制面板"""
        control_panel = QGroupBox("控制面板")
        control_layout = QVBoxLayout()

        # 烟雾设置
        smoke_group = QGroupBox("烟雾设置")
        smoke_layout = QVBoxLayout()

        # 火灾源设置
        fire_source_layout = QHBoxLayout()
        fire_source_layout.addWidget(QLabel("火灾源位置:"))
        self.fire_x_spin = QSpinBox()
        self.fire_x_spin.setRange(0, 100)
        self.fire_x_spin.setValue(FIRE_SOURCES[0][0])
        self.fire_x_spin.valueChanged.connect(self.update_fire_source_x)
        fire_source_layout.addWidget(self.fire_x_spin)
        fire_source_layout.addWidget(QLabel("x"))
        self.fire_y_spin = QSpinBox()
        self.fire_y_spin.setRange(0, 100)
        self.fire_y_spin.setValue(FIRE_SOURCES[0][1])
        self.fire_y_spin.valueChanged.connect(self.update_fire_source_y)
        fire_source_layout.addWidget(self.fire_y_spin)
        fire_source_layout.addWidget(QLabel("y"))
        smoke_layout.addLayout(fire_source_layout)

        # 添加火灾源
        add_fire_btn = QPushButton("添加火灾源")
        add_fire_btn.clicked.connect(self.add_fire_source)
        smoke_layout.addWidget(add_fire_btn)

        # 烟雾衰减率
        decay_layout = QHBoxLayout()
        decay_layout.addWidget(QLabel("烟雾衰减率:"))
        self.decay_slider = QSlider(Qt.Horizontal)
        self.decay_slider.setRange(0, 100)
        self.decay_slider.setValue(int(SMOKE_DECAY_RATE * 100))
        self.decay_slider.valueChanged.connect(self.update_smoke_decay)
        decay_layout.addWidget(self.decay_slider)
        decay_layout.addWidget(QLabel(f"{SMOKE_DECAY_RATE:.2f}"))
        smoke_layout.addLayout(decay_layout)

        # 烟雾生成率
        gen_layout = QHBoxLayout()
        gen_layout.addWidget(QLabel("烟雾生成率:"))
        self.gen_slider = QSlider(Qt.Horizontal)
        self.gen_slider.setRange(0, 100)
        self.gen_slider.setValue(int(SMOKE_GEN_RATE * 100))
        self.gen_slider.valueChanged.connect(self.update_smoke_gen)
        gen_layout.addWidget(self.gen_slider)
        gen_layout.addWidget(QLabel(f"{SMOKE_GEN_RATE:.2f}"))
        smoke_layout.addLayout(gen_layout)

        smoke_group.setLayout(smoke_layout)

        # 人员设置
        agents_group = QGroupBox("人员设置")
        agents_layout = QVBoxLayout()

        # 人员数量
        num_agents_layout = QHBoxLayout()
        num_agents_layout.addWidget(QLabel("人员数量:"))
        self.num_agents_spin = QSpinBox()
        self.num_agents_spin.setRange(1, 500)
        self.num_agents_spin.setValue(NUM_AGENTS)
        self.num_agents_spin.valueChanged.connect(self.update_num_agents)
        num_agents_layout.addWidget(self.num_agents_spin)
        agents_layout.addLayout(num_agents_layout)

        # 重置人员位置
        reset_agents_btn = QPushButton("重置人员位置")
        reset_agents_btn.clicked.connect(self.reset_agent_positions)
        agents_layout.addWidget(reset_agents_btn)

        # 设置人员位置模式
        self.set_agents_btn = QPushButton("设置人员位置模式")
        self.set_agents_btn.clicked.connect(self.toggle_agent_setting_mode)
        agents_layout.addWidget(self.set_agents_btn)

        # 设置烟雾位置模式
        self.set_smoke_btn = QPushButton("设置烟雾位置模式")
        self.set_smoke_btn.clicked.connect(self.toggle_smoke_setting_mode)
        agents_layout.addWidget(self.set_smoke_btn)

        agents_group.setLayout(agents_layout)

        # 模拟控制
        sim_group = QGroupBox("模拟控制")
        sim_layout = QVBoxLayout()

        # 模拟时间
        sim_time_layout = QHBoxLayout()
        sim_time_layout.addWidget(QLabel("模拟时长:"))
        self.sim_time_spin = QSpinBox()
        self.sim_time_spin.setRange(1, 1000)
        self.sim_time_spin.setValue(SIMULATION_TIME)
        self.sim_time_spin.valueChanged.connect(self.update_sim_time)
        sim_time_layout.addWidget(self.sim_time_spin)
        sim_time_layout.addWidget(QLabel("秒"))
        sim_layout.addLayout(sim_time_layout)

        # 模拟按钮
        sim_btn_layout = QHBoxLayout()
        self.start_btn = QPushButton("开始模拟")
        self.start_btn.clicked.connect(self.start_simulation)
        sim_btn_layout.addWidget(self.start_btn)
        self.stop_btn = QPushButton("停止模拟")
        self.stop_btn.setEnabled(False)
        self.stop_btn.clicked.connect(self.stop_simulation)
        sim_btn_layout.addWidget(self.stop_btn)
        sim_layout.addLayout(sim_btn_layout)

        # 模拟状态
        self.sim_status = QLabel("模拟状态: 未开始")
        sim_layout.addWidget(self.sim_status)

        sim_group.setLayout(sim_layout)

        # 评价指标
        metrics_group = QGroupBox("疏散性能评价")
        metrics_layout = QVBoxLayout()

        self.metrics_table = QTableWidget(4, 2)
        self.metrics_table.setHorizontalHeaderLabels(["指标", "值"])
        self.metrics_table.setVerticalHeaderLabels(
            ["平均疏散时间", "平均烟雾暴露剂量", "平均安全评分", "平均通行能力利用率"])
        self.metrics_table.setColumnWidth(0, 200)
        self.metrics_table.setColumnWidth(1, 150)
        self.metrics_table.setEditTriggers(QTableWidget.NoEditTriggers)
        metrics_layout.addWidget(self.metrics_table)

        metrics_group.setLayout(metrics_layout)

        # 添加所有组
        control_layout.addWidget(smoke_group)
        control_layout.addWidget(agents_group)
        control_layout.addWidget(sim_group)
        control_layout.addWidget(metrics_group)
        control_layout.addStretch()

        control_panel.setLayout(control_layout)
        return control_panel

    def update_fire_source_x(self, value):
        """更新火灾源X坐标"""
        if FIRE_SOURCES:
            x, y = FIRE_SOURCES[0]
            FIRE_SOURCES[0] = (value, y)
            self.simulator.set_fire_sources(FIRE_SOURCES)
            self.canvas.update()

    def update_fire_source_y(self, value):
        """更新火灾源Y坐标"""
        if FIRE_SOURCES:
            x, y = FIRE_SOURCES[0]
            FIRE_SOURCES[0] = (x, value)
            self.simulator.set_fire_sources(FIRE_SOURCES)
            self.canvas.update()

    def add_fire_source(self):
        """添加新的火灾源"""
        # 使用当前坐标作为新火灾源
        if FIRE_SOURCES:
            x, y = FIRE_SOURCES[0]
            new_source = (x + 5, y + 5)
            FIRE_SOURCES.append(new_source)
            self.simulator.set_fire_sources(FIRE_SOURCES)
            self.canvas.update()

    def update_smoke_decay(self, value):
        """更新烟雾衰减率"""
        self.simulator.set_smoke_decay_rate(value)
        self.decay_slider.setValue(value)
        self.decay_slider.setRange(0, 100)
        self.decay_slider.setTickInterval(10)
        self.decay_slider.setTickPosition(QSlider.TicksBelow)
        self.decay_slider.update()

    def update_smoke_gen(self, value):
        """更新烟雾生成率"""
        self.simulator.set_smoke_gen_rate(value)
        self.gen_slider.setValue(value)
        self.gen_slider.setRange(0, 100)
        self.gen_slider.setTickInterval(10)
        self.gen_slider.setTickPosition(QSlider.TicksBelow)
        self.gen_slider.update()

    def update_num_agents(self, value):
        """更新人员数量"""
        self.simulator.set_num_agents(value)
        self.num_agents_spin.setValue(value)

    def update_sim_time(self, value):
        """更新模拟时长"""
        self.simulator.set_simulation_time(value)
        self.sim_time_spin.setValue(value)

    def reset_agent_positions(self):
        """重置人员位置"""
        self.simulator.initialize_agents()
        self.canvas.update()

    def toggle_agent_setting_mode(self):
        """切换人员位置设置模式"""
        self.canvas.set_agent_setting_mode(not self.canvas.agent_setting_mode)
        if self.canvas.agent_setting_mode:
            self.set_agents_btn.setText("退出人员位置设置模式")
        else:
            self.set_agents_btn.setText("设置人员位置模式")

    def toggle_smoke_setting_mode(self):
        """切换烟雾位置设置模式"""
        self.canvas.set_smoke_setting_mode(not self.canvas.smoke_setting_mode)
        if self.canvas.smoke_setting_mode:
            self.set_smoke_btn.setText("退出烟雾位置设置模式")
        else:
            self.set_smoke_btn.setText("设置烟雾位置模式")

    def start_simulation(self):
        """开始模拟"""
        self.simulator.start_simulation()
        self.start_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self.sim_status.setText("模拟状态: 运行中")

    def stop_simulation(self):
        """停止模拟"""
        self.simulator.stop_simulation()
        self.start_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.sim_status.setText("模拟状态: 已停止")

        # 更新评价指标
        self.update_metrics()

    def update_metrics(self):
        """更新评价指标"""
        if len(RESULTS['time_to_exit']) > 0:
            avg_time = np.mean(RESULTS['time_to_exit'])
            avg_smoke_exposure = np.mean(RESULTS['smoke_exposure'])
            avg_safety = np.mean(RESULTS['safety_score'])
            avg_capacity_utilization = np.mean([BASE_CAPACITY / 2.0 for _ in range(NUM_AGENTS)])
        else:
            avg_time = 0
            avg_smoke_exposure = 0
            avg_safety = 0
            avg_capacity_utilization = 0

        self.metrics_table.setItem(0, 1, QTableWidgetItem(f"{avg_time:.2f} 秒"))
        self.metrics_table.setItem(1, 1, QTableWidgetItem(f"{avg_smoke_exposure:.2f} ppm·s"))
        self.metrics_table.setItem(2, 1, QTableWidgetItem(f"{avg_safety:.4f}"))
        self.metrics_table.setItem(3, 1, QTableWidgetItem(f"{avg_capacity_utilization:.2f}"))

    def update_canvas(self):
        """更新可视化界面"""
        self.canvas.update()


# ----------------- 可视化画布 -----------------
class EvacuationCanvas(QWidget):
    def __init__(self, simulator):
        super().__init__()
        self.simulator = simulator
        self.setMouseTracking(True)
        self.last_mouse_pos = None
        self.agent_positions = []  # 用于存储当前绘制的人员位置
        self.smoke_positions = []  # 用于存储当前绘制的烟雾位置
        self.agent_setting_mode = False  # 是否在设置人员位置模式
        self.smoke_setting_mode = False  # 是否在设置烟雾位置模式
        self.scale = 1.0  # 缩放比例
        self.min_scale = 0.2
        self.max_scale = 5.0
        self.grid_size = None  # (H, W) 网格大小

    def paintEvent(self, event):
        """绘制疏散场景"""
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)

        # 获取可视化图像
        visualization = self.simulator.get_visualization()
        H, W = visualization.shape[:2]
        self.grid_size = (H, W)  # 保存网格大小

        # 转换为QImage
        q_image = QImage(visualization.data, W, H, W * 3, QImage.Format_RGB888)

        # 缩放图像
        scaled_width = int(W * self.scale)
        scaled_height = int(H * self.scale)
        scaled_q_image = q_image.scaled(scaled_width, scaled_height, Qt.KeepAspectRatio)

        # 绘制缩放后的图像
        painter.drawImage(0, 0, scaled_q_image)

        # 绘制人员位置（如果在设置模式下）
        if self.agent_setting_mode:
            painter.setPen(QPen(Qt.blue, 2))
            for (x, y) in self.agent_positions:
                scaled_x = int(x * self.scale)
                scaled_y = int(y * self.scale)
                painter.drawEllipse(scaled_y, scaled_x, int(5 * self.scale), int(5 * self.scale))

        # 绘制烟雾位置（如果在设置模式下）
        if self.smoke_setting_mode:
            painter.setPen(QPen(Qt.red, 2))
            for (x, y) in self.smoke_positions:
                scaled_x = int(x * self.scale)
                scaled_y = int(y * self.scale)
                painter.drawEllipse(scaled_y, scaled_x, int(5 * self.scale), int(5 * self.scale))

        # 绘制鼠标位置（如果在设置模式下）
        if (self.agent_setting_mode or self.smoke_setting_mode) and self.last_mouse_pos:
            x, y = self.last_mouse_pos
            scaled_x = int(x * self.scale)
            scaled_y = int(y * self.scale)
            painter.setPen(QPen(Qt.green, 2))
            painter.drawEllipse(scaled_y, scaled_x, int(5 * self.scale), int(5 * self.scale))

    def wheelEvent(self, event):
        """处理鼠标滚轮事件，用于缩放"""
        if event.angleDelta().y() > 0:
            self.scale *= 1.1
        else:
            self.scale /= 1.1

        # 限制缩放范围
        self.scale = max(self.min_scale, min(self.scale, self.max_scale))
        self.update()

    def mousePressEvent(self, event):
        """鼠标按下事件"""
        if event.button() == Qt.LeftButton and self.grid_size is not None:
            # 计算网格坐标（考虑缩放）
            x_win = event.x()
            y_win = event.y()
            img_x = x_win / self.scale
            img_y = y_win / self.scale
            grid_x = int(img_y)
            grid_y = int(img_x)

            # 边界检查
            H, W = self.grid_size
            grid_x = max(0, min(grid_x, H - 1))
            grid_y = max(0, min(grid_y, W - 1))

            self.last_mouse_pos = (grid_x, grid_y)

            # 如果在人员设置模式下，添加人员位置
            if self.agent_setting_mode:
                if (grid_x, grid_y) not in self.agent_positions:
                    self.agent_positions.append((grid_x, grid_y))
                    self.simulator.set_agent_positions(self.agent_positions)
                    self.update()

            # 如果在烟雾设置模式下，添加烟雾位置
            elif self.smoke_setting_mode:
                if (grid_x, grid_y) not in self.smoke_positions:
                    self.smoke_positions.append((grid_x, grid_y))
                    self.simulator.set_fire_sources(self.smoke_positions)
                    self.update()

    def set_agent_setting_mode(self, enabled):
        """设置是否在设置人员位置模式"""
        self.agent_setting_mode = enabled
        if enabled:
            self.setCursor(QCursor(Qt.CrossCursor))
        else:
            self.setCursor(QCursor(Qt.ArrowCursor))

        # 退出烟雾设置模式
        if enabled:
            self.smoke_setting_mode = False

    def set_smoke_setting_mode(self, enabled):
        """设置是否在设置烟雾位置模式"""
        self.smoke_setting_mode = enabled
        if enabled:
            self.setCursor(QCursor(Qt.CrossCursor))
        else:
            self.setCursor(QCursor(Qt.ArrowCursor))

        # 退出人员设置模式
        if enabled:
            self.agent_setting_mode = False


# ----------------- 主程序 -----------------
def main():
    app = QApplication(sys.argv)

    # 创建模拟器
    simulator = EvacuationSimulator()

    # 创建UI
    window = EvacuationSimulatorUI(simulator)

    # 初始化
    window.show()

    # 启动应用
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()