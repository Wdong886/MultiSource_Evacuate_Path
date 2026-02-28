#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
城市综合体疏散模拟系统（出口优化版）
核心优化：人员无法找到其他出口问题
1. 多出口优先级排序与动态切换
2. 全局出口状态监控
3. 智能出口分配策略（距离+烟雾+密度）
4. 路径有效性实时校验
5. 拥堵检测与出口分流
"""

import os
import numpy as np
import cv2
from scipy.ndimage import gaussian_filter
import random
import time
import heapq
from copy import deepcopy
import sys

# ===================== 修正PyQt5导入 =====================
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QLabel, QSlider, QGroupBox, QSpinBox, QTextEdit
)
from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtGui import QPainter, QImage, QPen, QCursor, QPixmap  # 新增 QPixmap

# ===================== 全局配置（优化版） =====================
GRID_DIR = 'evac_output_inline2'
OCCUPANCY_GRID = os.path.join(GRID_DIR, 'occupancy_grid.npy')
EXITS_MASK = os.path.join(GRID_DIR, 'exits_mask.npy')
STAIRS_MASK = os.path.join(GRID_DIR, 'stairs_mask.npy')

# 基础仿真参数
RESOLUTION = 0.5
AGENT_RADIUS = 0.3
TIME_STEP = 1.0
SIMULATION_TIME = 500
NUM_AGENTS = 20

# 烟雾/火源参数
FIRE_SOURCES = []
SMOKE_DECAY_RATE = 0.005
SMOKE_GEN_RATE = 15.0
SMOKE_INIT_CONCENTRATION = 50.0
SMOKE_DIFFUSION_SIGMA = 1.0
SMOKE_DANGER_THRESHOLD = 1500
FIRE_BUFFER_ZONE = 2

# 密度/通行参数
DENSITY_LOW_THRESH = 0.2
DENSITY_MID_THRESH = 0.5
DENSITY_HIGH_THRESH = 1.0
DENSITY_ALPHA = 0.4
BASE_CAPACITY = 1.5
DENSITY_THRESHOLD = 0.5
DENSITY_CAPACITY_FACTOR = 0.8

# A*路径规划权重（优化：增加出口优先级权重）
ALPHA = 8.0  # 烟雾权重
BETA = 0.3  # 通行能力权重
GAMMA = 0.1  # 启发式权重
DELTA = 0.5  # 出口拥堵权重（新增）

# 出口优化参数（新增）
EXIT_CONGESTION_THRESH = 5  # 出口拥堵阈值（人数）
EXIT_RECHECK_INTERVAL = 1  # 出口状态重新检查间隔（步）
EXIT_SAFETY_FACTOR = 0.8  # 出口安全系数
MULTI_EXIT_CANDIDATES = 3  # 每个人员备选出口数量

# 全局结果存储
RESULTS = {
    'agent_paths': [],
    'smoke_exposure': [],
    'safety_score': [],
    'time_to_exit': []
}


# ===================== 日志系统 =====================
class LogSystem:
    def __init__(self, simulator):
        self.simulator = simulator
        self.log_file = None
        self.log_filename = None
        self.log_initialized = False

    def initialize_log(self):
        if self.log_initialized:
            return
        try:
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            self.log_filename = f"evac_sim_log_{timestamp}.csv"
            self.log_file = open(self.log_filename, 'w', newline='', encoding='utf-8')
            headers = [
                "time", "event_type", "event_detail", "agent_id", "x", "y",
                "smoke_concentration", "density", "exit_id", "status", "path_length",
                "exit_switch_count"  # 新增：出口切换次数
            ]
            self.log_file.write(",".join(headers) + "\n")
            self.log_initialized = True
            self.log_initial_state()
        except Exception as e:
            print(f"日志初始化失败: {e}")
            self.log_initialized = False

    def log_initial_state(self):
        if not self.log_initialized:
            return
        try:
            for i in range(min(NUM_AGENTS, len(self.simulator.agent_positions))):
                x, y = self.simulator.agent_positions[i]
                if 0 <= x < self.simulator.occ_grid.shape[0] and 0 <= y < self.simulator.occ_grid.shape[1]:
                    smoke_conc = self.simulator.smoke_map[x, y]
                    density_val = self.simulator.density_map[x, y]
                else:
                    smoke_conc = 0
                    density_val = 0
                self.log_file.write(
                    f"0,INITIAL,AGENT_POSITION,{i},{x},{y},{smoke_conc},{density_val},-1,ACTIVE,0,0\n"
                )
            self.log_file.flush()
        except Exception as e:
            print(f"初始状态日志记录失败: {e}")

    def log_event(self, event_type, event_detail, agent_id=-1, x=-1, y=-1,
                  smoke_concentration=0, density=0, exit_id=-1, status="ACTIVE",
                  path_length=0, exit_switch_count=0):
        if not self.log_initialized:
            return
        try:
            current_time = self.simulator.current_time
            self.log_file.write(
                f"{current_time},{event_type},{event_detail},{agent_id},{x},{y},"
                f"{smoke_concentration},{density},{exit_id},{status},{path_length},{exit_switch_count}\n"
            )
            self.log_file.flush()
        except Exception as e:
            print(f"日志事件记录失败: {e}")

    def log_simulation_end(self):
        if not self.log_initialized:
            return
        try:
            escaped_count = sum(self.simulator.escaped_agents)
            dead_count = sum(self.simulator.dead_agents)
            self.log_file.write(
                f"{self.simulator.current_time},SIMULATION_END,ENDED,-1,-1,-1,0,0,-1,ACTIVE,0,0\n"
            )
            self.log_file.write(
                f"{self.simulator.current_time},SIMULATION_END,ESCAPED_COUNT,{escaped_count},-1,-1,0,0,-1,ACTIVE,0,0\n"
            )
            self.log_file.write(
                f"{self.simulator.current_time},SIMULATION_END,DEAD_COUNT,{dead_count},-1,-1,0,0,-1,ACTIVE,0,0\n"
            )
            self.log_file.flush()
        except Exception as e:
            print(f"模拟结束日志记录失败: {e}")

    def close(self):
        if self.log_initialized and self.log_file:
            try:
                self.log_file.close()
                self.log_initialized = False
                print(f"日志已保存至: {self.log_filename}")
            except Exception as e:
                print(f"日志关闭失败: {e}")


# ===================== 模拟核心类（出口优化版） =====================
class EvacuationSimulator:
    def __init__(self):
        # 初始化网格
        try:
            self.occ_grid, self.free_grid, self.exits, self.stairs = self.load_grid()
        except Exception as e:
            print(f"网格加载失败，使用默认网格: {e}")
            self.occ_grid = np.zeros((100, 100))
            self.free_grid = np.ones((100, 100))
            self.exits = np.zeros((100, 100))
            self.exits[-5, -5] = 1
            self.stairs = np.zeros((100, 100))

        # 核心状态变量初始化
        self.agent_positions = []
        self.exit_positions = []
        self.exit_positions_for_agents = []
        self.smoke_map = np.zeros_like(self.occ_grid, dtype=np.float64)
        self.density_map = np.zeros_like(self.occ_grid, dtype=np.float64)
        self.capacity_map = np.zeros_like(self.occ_grid, dtype=np.float64)
        self.agent_paths = []
        self.simulating = False
        self.current_time = 0
        self.simulation_timer = None
        self.first_smoke_generation = True

        # 人员状态
        self.dead_agents = [False] * NUM_AGENTS
        self.escaped_agents = [False] * NUM_AGENTS

        # 出口优化：新增状态变量
        self.exit_congestion = {}  # 出口拥堵计数
        self.agent_exit_switch_count = [0] * NUM_AGENTS  # 每个人员的出口切换次数
        self.last_exit_recheck = 0  # 上次出口检查时间

        # 初始化日志系统
        self.log_system = LogSystem(self)

        # 重置模拟状态
        self.reset_simulation()

        # 初始化烟雾地图
        self.smoke_map = np.zeros_like(self.occ_grid, dtype=np.float64)
        if FIRE_SOURCES:
            for (x, y) in FIRE_SOURCES:
                if 0 <= x < self.smoke_map.shape[0] and 0 <= y < self.smoke_map.shape[1]:
                    self.smoke_map[x, y] = SMOKE_INIT_CONCENTRATION
            self.smoke_map = gaussian_filter(self.smoke_map, sigma=SMOKE_DIFFUSION_SIGMA)

    def load_grid(self):
        if not os.path.exists(GRID_DIR):
            os.makedirs(GRID_DIR)

        if os.path.exists(OCCUPANCY_GRID):
            occ_grid = np.load(OCCUPANCY_GRID)
        else:
            occ_grid = np.zeros((100, 100))
            np.save(OCCUPANCY_GRID, occ_grid)

        if os.path.exists(EXITS_MASK):
            exits = np.load(EXITS_MASK)
        else:
            exits = np.zeros_like(occ_grid)
            exits[-5, -5] = 1
            np.save(EXITS_MASK, exits)

        if os.path.exists(STAIRS_MASK):
            stairs = np.load(STAIRS_MASK)
        else:
            stairs = np.zeros_like(occ_grid)
            np.save(STAIRS_MASK, stairs)

        free_grid = 1 - occ_grid
        free_grid[exits == 1] = 2
        free_grid[stairs == 1] = 3

        return occ_grid, free_grid, exits, stairs

    def reset_simulation(self):
        if self.simulation_timer is not None:
            self.simulation_timer.stop()
            self.simulation_timer = None

        self.current_time = 0
        self.simulating = False
        self.first_smoke_generation = True
        self.smoke_map = np.zeros_like(self.occ_grid, dtype=np.float64)
        self.density_map = np.zeros_like(self.occ_grid, dtype=np.float64)
        self.capacity_map = np.zeros_like(self.occ_grid, dtype=np.float64)

        self.dead_agents = [False] * NUM_AGENTS
        self.escaped_agents = [False] * NUM_AGENTS

        # 重置出口优化相关状态
        self.exit_congestion = {}
        self.agent_exit_switch_count = [0] * NUM_AGENTS
        self.last_exit_recheck = 0

        self.initialize_agents()
        self.initialize_exit_positions()
        self.initialize_exit_assignments()  # 优化后的出口分配

        RESULTS['agent_paths'] = [[] for _ in range(NUM_AGENTS)]
        RESULTS['smoke_exposure'] = [0.0] * NUM_AGENTS
        RESULTS['safety_score'] = [0.0] * NUM_AGENTS
        RESULTS['time_to_exit'] = []

    def initialize_agents(self):
        global NUM_AGENTS
        H, W = self.occ_grid.shape

        forbidden_mask = np.zeros((H, W), dtype=bool)

        for (x, y) in FIRE_SOURCES:
            if 0 <= x < H and 0 <= y < W:
                for dx in range(-FIRE_BUFFER_ZONE, FIRE_BUFFER_ZONE + 1):
                    for dy in range(-FIRE_BUFFER_ZONE, FIRE_BUFFER_ZONE + 1):
                        nx, ny = x + dx, y + dy
                        if 0 <= nx < H and 0 <= ny < W:
                            forbidden_mask[nx, ny] = True

        forbidden_mask[self.free_grid == 2] = True
        forbidden_mask[self.occ_grid == 1] = True

        valid_positions = np.argwhere(~forbidden_mask)
        valid_count = len(valid_positions)

        NUM_AGENTS = max(1, min(NUM_AGENTS, valid_count))

        if valid_count > 0:
            selected_indices = random.sample(range(valid_count), NUM_AGENTS)
            self.agent_positions = [(int(valid_positions[i][0]), int(valid_positions[i][1])) for i in selected_indices]
        else:
            self.agent_positions = [(10, 10) for _ in range(NUM_AGENTS)]

        self.agent_paths = [[pos] for pos in self.agent_positions]

    def initialize_exit_positions(self):
        exit_coords = np.argwhere(self.free_grid == 2)
        self.exit_positions = [tuple(coord) for coord in exit_coords]

        # 优化：更严格的出口筛选逻辑
        safe_exits = []
        for pos in self.exit_positions:
            if 0 <= pos[0] < self.smoke_map.shape[0] and 0 <= pos[1] < self.smoke_map.shape[1]:
                # 出口安全条件：烟雾浓度低 + 不在火源区
                if (self.smoke_map[pos[0], pos[1]] <= SMOKE_DANGER_THRESHOLD * EXIT_SAFETY_FACTOR and
                        not self.is_in_fire_zone(pos)):
                    safe_exits.append(pos)

        if not safe_exits and self.exit_positions:
            # 如果没有完全安全的出口，选择相对最安全的
            min_smoke = float('inf')
            best_exit = None
            for pos in self.exit_positions:
                if 0 <= pos[0] < self.smoke_map.shape[0] and 0 <= pos[1] < self.smoke_map.shape[1]:
                    smoke_val = self.smoke_map[pos[0], pos[1]]
                    if smoke_val < min_smoke and not self.is_in_fire_zone(pos):
                        min_smoke = smoke_val
                        best_exit = pos
            if best_exit:
                safe_exits = [best_exit]
            else:
                safe_exits = [self.exit_positions[0]]
        elif not safe_exits:
            safe_exits = [(self.free_grid.shape[0] - 5, self.free_grid.shape[1] - 5)]

        self.exit_positions = safe_exits
        # 初始化出口拥堵计数
        for exit_pos in self.exit_positions:
            self.exit_congestion[exit_pos] = 0

    def calculate_exit_priority(self, agent_pos, exit_pos):
        """
        优化：计算出口优先级（综合距离、烟雾、密度）
        返回值越小，优先级越高
        """
        # 1. 基础距离成本（曼哈顿距离）
        distance = abs(agent_pos[0] - exit_pos[0]) + abs(agent_pos[1] - exit_pos[1])

        # 2. 烟雾成本（出口位置的烟雾浓度）
        smoke_val = self.smoke_map[exit_pos[0], exit_pos[1]] if (0 <= exit_pos[0] < self.smoke_map.shape[0] and
                                                                 0 <= exit_pos[1] < self.smoke_map.shape[1]) else 0
        smoke_cost = smoke_val / 1000

        # 3. 密度/拥堵成本
        congestion_cost = self.exit_congestion.get(exit_pos, 0) * 0.5

        # 4. 火源距离成本
        fire_dist = float('inf')
        for (fx, fy) in FIRE_SOURCES:
            dist = abs(exit_pos[0] - fx) + abs(exit_pos[1] - fy)
            if dist < fire_dist:
                fire_dist = dist
        fire_cost = 10 / (fire_dist + 1)  # 离火源越近，成本越高

        # 综合优先级得分
        total_score = distance + smoke_cost + congestion_cost + fire_cost
        return total_score

    def initialize_exit_assignments(self):
        """
        优化：智能出口分配
        - 为每个人员选择多个备选出口
        - 考虑距离、烟雾、拥堵等因素
        """
        self.exit_positions_for_agents = []

        for i in range(NUM_AGENTS):
            if not self.exit_positions:
                self.exit_positions_for_agents.append((self.free_grid.shape[0] - 5, self.free_grid.shape[1] - 5))
                continue

            agent_pos = self.agent_positions[i] if i < len(self.agent_positions) else (0, 0)

            # 为每个出口计算优先级得分
            exit_scores = []
            for exit_pos in self.exit_positions:
                score = self.calculate_exit_priority(agent_pos, exit_pos)
                exit_scores.append((score, exit_pos))

            # 按优先级排序，选择最优出口
            exit_scores.sort()
            if exit_scores:
                best_exit = exit_scores[0][1]
                self.exit_positions_for_agents.append(best_exit)
                # 更新出口拥堵计数
                self.exit_congestion[best_exit] += 1
            else:
                self.exit_positions_for_agents.append(self.exit_positions[0] if self.exit_positions else
                                                      (self.free_grid.shape[0] - 5, self.free_grid.shape[1] - 5))

    def generate_smoke_map(self, initial_smoke=None):
        H, W = self.occ_grid.shape
        smoke = initial_smoke.copy() if initial_smoke is not None else np.zeros((H, W), dtype=np.float64)

        smoke = np.maximum(smoke * (1 - SMOKE_DECAY_RATE), 0.0)

        add_amount = SMOKE_INIT_CONCENTRATION if self.first_smoke_generation else SMOKE_GEN_RATE
        for (x0, y0) in FIRE_SOURCES:
            if 0 <= x0 < H and 0 <= y0 < W:
                smoke[x0, y0] += add_amount

        if self.first_smoke_generation:
            self.first_smoke_generation = False

        smoke = gaussian_filter(smoke, sigma=SMOKE_DIFFUSION_SIGMA)
        smoke = np.clip(smoke, 0.0, 2000.0)

        return smoke

    def calculate_density(self):
        H, W = self.occ_grid.shape
        density = np.zeros((H, W), dtype=np.float64)

        for (x, y) in self.agent_positions:
            if 0 <= x < H and 0 <= y < W:
                density[x, y] += 1

        grid_area = RESOLUTION * RESOLUTION
        if grid_area > 0:
            density = density / grid_area
        else:
            density = density / 0.25

        density = gaussian_filter(density, sigma=0.5)

        # 优化：更新出口拥堵计数
        for exit_pos in self.exit_positions:
            if 0 <= exit_pos[0] < H and 0 <= exit_pos[1] < W:
                # 统计出口周围3x3网格内的人员数量
                count = 0
                for dx in range(-1, 2):
                    for dy in range(-1, 2):
                        nx, ny = exit_pos[0] + dx, exit_pos[1] + dy
                        if 0 <= nx < H and 0 <= ny < W:
                            # 找到在该网格内的人员
                            for (x, y) in self.agent_positions:
                                if x == nx and y == ny:
                                    count += 1
                self.exit_congestion[exit_pos] = count

        return density

    def calculate_capacity(self, density):
        capacity = BASE_CAPACITY * (1 - DENSITY_CAPACITY_FACTOR * np.minimum(density, 1.0))
        capacity = np.maximum(capacity, 0.01)
        return capacity

    def is_in_fire_zone(self, pos):
        x, y = pos
        H, W = self.occ_grid.shape
        if not (0 <= x < H and 0 <= y < W):
            return False

        for (fx, fy) in FIRE_SOURCES:
            if ((x - fx) ** 2 + (y - fy) ** 2) ** 0.5 <= FIRE_BUFFER_ZONE:
                return True
        return False

    def get_neighbors(self, pos):
        x, y = pos
        H, W = self.occ_grid.shape
        neighbors = []
        directions = [(-1, -1), (-1, 0), (-1, 1),
                      (0, -1), (0, 1),
                      (1, -1), (1, 0), (1, 1)]

        for dx, dy in directions:
            nx, ny = x + dx, y + dy
            if 0 <= nx < H and 0 <= ny < W:
                neighbors.append((nx, ny))

        return neighbors

    def get_all_safe_exits(self, agent_pos):
        """
        优化：获取所有安全出口列表
        按优先级排序（距离+烟雾+拥堵）
        """
        safe_exits = []

        for exit_pos in self.exit_positions:
            # 出口安全条件
            if (0 <= exit_pos[0] < self.smoke_map.shape[0] and
                    0 <= exit_pos[1] < self.smoke_map.shape[1] and
                    not self.is_in_fire_zone(exit_pos) and
                    self.smoke_map[exit_pos[0], exit_pos[1]] <= SMOKE_DANGER_THRESHOLD * EXIT_SAFETY_FACTOR and
                    self.exit_congestion.get(exit_pos, 0) < EXIT_CONGESTION_THRESH):
                # 计算优先级得分
                score = self.calculate_exit_priority(agent_pos, exit_pos)
                safe_exits.append((score, exit_pos))

        # 按优先级排序
        safe_exits.sort()
        # 返回仅出口位置的列表
        return [exit_pos for (score, exit_pos) in safe_exits]

    # 在 a_star_search 方法中，替换以下部分：
    def a_star_search(self, start, goal_list):
        """
        优化：多目标A*路径规划
        goal_list: 目标出口列表（按优先级排序）
        """
        H, W = self.occ_grid.shape

        # 边界检查
        if not (0 <= start[0] < H and 0 <= start[1] < W):
            return [start]

        # 如果起点就是出口，直接返回
        for goal in goal_list:
            if start == goal:
                return [start]

        # 修改：只尝试前3个备选出口，避免过度计算
        candidates_to_try = min(MULTI_EXIT_CANDIDATES, len(goal_list))
        best_path = None
        min_cost = float('inf')

        for i in range(candidates_to_try):
            goal = goal_list[i]
            if not (0 <= goal[0] < H and 0 <= goal[1] < W):
                continue

            # 使用改进的A*算法
            path = self.a_star_search_single(start, goal)

            if len(path) > 1:
                # 计算路径成本
                path_cost = len(path)
                for pos in path:
                    if 0 <= pos[0] < H and 0 <= pos[1] < W:
                        path_cost += self.smoke_map[pos[0], pos[1]] / 500.0

                if path_cost < min_cost:
                    min_cost = path_cost
                    best_path = path

        if best_path is not None and len(best_path) > 1:
            return best_path

        # 如果没有找到路径，尝试简单的移动方向
        return self.fallback_path(start, goal_list)

    def a_star_search_single(self, start, goal):
        """单目标A*搜索"""
        H, W = self.occ_grid.shape

        open_set = []
        heapq.heappush(open_set, (0, start))
        came_from = {}
        g_score = {start: 0}
        f_score = {start: self.heuristic(start, goal)}

        while open_set:
            current_f, current = heapq.heappop(open_set)

            if current == goal:
                # 重建路径
                path = []
                while current in came_from:
                    path.append(current)
                    current = came_from[current]
                path.append(start)
                path.reverse()
                return path

            # 修改邻居获取逻辑，确保是可行的移动方向
            neighbors = self.get_safe_neighbors(current)

            for neighbor in neighbors:
                # 计算移动成本
                move_cost = 1.0 if abs(neighbor[0] - current[0]) + abs(neighbor[1] - current[1]) == 1 else 1.414

                # 烟雾成本（使用更稳定的计算方式）
                smoke_val = 0
                if 0 <= neighbor[0] < H and 0 <= neighbor[1] < W:
                    smoke_val = self.smoke_map[neighbor[0], neighbor[1]]
                smoke_cost = ALPHA * max(0.01, smoke_val / 1000.0)  # 避免下溢

                # 总成本
                tentative_g = g_score[current] + move_cost + smoke_cost

                if neighbor not in g_score or tentative_g < g_score[neighbor]:
                    came_from[neighbor] = current
                    g_score[neighbor] = tentative_g
                    f_score[neighbor] = tentative_g + self.heuristic(neighbor, goal)
                    heapq.heappush(open_set, (f_score[neighbor], neighbor))

        return [start]  # 没有找到路径

    def heuristic(self, a, b):
        """启发式函数（曼哈顿距离）"""
        return abs(a[0] - b[0]) + abs(a[1] - b[1])

    def get_safe_neighbors(self, pos):
        """获取安全的邻居格子"""
        x, y = pos
        H, W = self.occ_grid.shape
        neighbors = []

        # 8个方向
        directions = [(-1, -1), (-1, 0), (-1, 1),
                      (0, -1), (0, 1),
                      (1, -1), (1, 0), (1, 1)]

        for dx, dy in directions:
            nx, ny = x + dx, y + dy
            if 0 <= nx < H and 0 <= ny < W:
                # 检查是否为可行走格子
                if self.occ_grid[nx, ny] == 0:  # 不是障碍物
                    # 检查烟雾浓度
                    if self.smoke_map[nx, ny] <= SMOKE_DANGER_THRESHOLD:
                        # 检查火源区
                        if not self.is_in_fire_zone((nx, ny)):
                            neighbors.append((nx, ny))

        return neighbors

    def fallback_path(self, start, goal_list):
        """备用路径：向最近出口方向移动"""
        if not goal_list:
            return [start]

        # 选择最近的出口
        nearest_goal = min(goal_list,
                           key=lambda g: abs(g[0] - start[0]) + abs(g[1] - start[1]))

        # 简单的方向选择
        H, W = self.occ_grid.shape
        best_neighbor = None
        min_dist = float('inf')

        for neighbor in self.get_safe_neighbors(start):
            dist = abs(neighbor[0] - nearest_goal[0]) + abs(neighbor[1] - nearest_goal[1])
            if dist < min_dist:
                min_dist = dist
                best_neighbor = neighbor

        if best_neighbor:
            return [start, best_neighbor]
        else:
            return [start]

    def step_simulation(self):
        try:
            if not self.simulating or self.current_time >= SIMULATION_TIME:
                self.stop_simulation()
                return

            H, W = self.occ_grid.shape

            # 1. 更新环境数据
            self.smoke_map = self.generate_smoke_map(self.smoke_map)
            self.density_map = self.calculate_density()
            self.capacity_map = self.calculate_capacity(self.density_map)

            # 2. 定期重新检查所有出口状态（每隔N步）
            if self.current_time - self.last_exit_recheck >= EXIT_RECHECK_INTERVAL:
                self.initialize_exit_positions()  # 重新筛选安全出口

                # 强制所有未完成的人员重新检查出口
                for i in range(NUM_AGENTS):
                    if not self.escaped_agents[i] and not self.dead_agents[i]:
                        # 重新评估当前出口
                        agent_pos = self.agent_positions[i]
                        all_safe_exits = self.get_all_safe_exits(agent_pos)

                        if all_safe_exits:
                            current_exit = self.exit_positions_for_agents[i]
                            # 如果当前出口不在安全列表中，切换
                            if current_exit not in all_safe_exits:
                                new_exit = all_safe_exits[0]
                                if new_exit != current_exit:
                                    self.exit_positions_for_agents[i] = new_exit
                                    self.agent_exit_switch_count[i] += 1
                                    # 记录日志
                                    self.log_system.log_event(
                                        "AGENT_EVENT", "EXIT_REASSIGNED", i,
                                        agent_pos[0], agent_pos[1],
                                        self.smoke_map[agent_pos[0], agent_pos[1]],
                                        self.density_map[agent_pos[0], agent_pos[1]],
                                        -1, "ACTIVE",
                                        len(self.agent_paths[i]),
                                        self.agent_exit_switch_count[i]
                                    )

                self.last_exit_recheck = self.current_time

            # 3. 处理每个人员
            for i in range(min(NUM_AGENTS, len(self.agent_positions))):
                # 跳过已疏散/死亡人员
                if self.escaped_agents[i] or self.dead_agents[i]:
                    continue

                x, y = self.agent_positions[i]

                # 边界检查
                if not (0 <= x < H and 0 <= y < W):
                    self.dead_agents[i] = True
                    self.log_system.log_event("AGENT_EVENT", "OUT_OF_BOUNDS", i, x, y, 0, 0, -1, "DEAD",
                                              len(self.agent_paths[i]), self.agent_exit_switch_count[i])
                    continue

                # 检查是否到达出口
                if (x, y) in self.exit_positions:
                    self.escaped_agents[i] = True
                    exit_id = self.exit_positions.index((x, y)) if (x, y) in self.exit_positions else -1
                    # 更新出口拥堵计数
                    if (x, y) in self.exit_congestion:
                        self.exit_congestion[(x, y)] = max(0, self.exit_congestion[(x, y)] - 1)
                    self.log_system.log_event("AGENT_EVENT", "ESCAPED", i, x, y, self.smoke_map[x, y],
                                              self.density_map[x, y], exit_id, "ESCAPED", len(self.agent_paths[i]),
                                              self.agent_exit_switch_count[i])
                    continue

                # 检查火源区
                if self.is_in_fire_zone((x, y)):
                    self.dead_agents[i] = True
                    self.log_system.log_event("AGENT_EVENT", "DEAD_IN_FIRE", i, x, y, self.smoke_map[x, y],
                                              self.density_map[x, y], -1, "DEAD", len(self.agent_paths[i]),
                                              self.agent_exit_switch_count[i])
                    continue

                # 检查烟雾超标
                if self.smoke_map[x, y] > SMOKE_DANGER_THRESHOLD:
                    self.dead_agents[i] = True
                    self.log_system.log_event("AGENT_EVENT", "DEAD_IN_SMOKE", i, x, y, self.smoke_map[x, y],
                                              self.density_map[x, y], -1, "DEAD", len(self.agent_paths[i]),
                                              self.agent_exit_switch_count[i])
                    continue

                # ========== 核心优化：多出口智能切换逻辑 ==========
                current_agent_pos = (x, y)

                # 获取所有安全出口（按优先级排序）
                all_safe_exits = self.get_all_safe_exits(current_agent_pos)

                if not all_safe_exits:
                    # 没有任何安全出口，尝试所有可用出口
                    all_safe_exits = self.exit_positions.copy()

                if not all_safe_exits:
                    # 完全没有出口，标记为被困
                    self.dead_agents[i] = True
                    self.log_system.log_event("AGENT_EVENT", "NO_EXIT_AVAILABLE", i, x, y, self.smoke_map[x, y],
                                              self.density_map[x, y], -1, "DEAD", len(self.agent_paths[i]),
                                              self.agent_exit_switch_count[i])
                    continue

                # 检查当前目标出口是否仍有效
                current_target_exit = self.exit_positions_for_agents[i]
                exit_still_valid = False

                if current_target_exit in all_safe_exits:
                    # 检查出口是否拥堵
                    congestion = self.exit_congestion.get(current_target_exit, 0)
                    if congestion < EXIT_CONGESTION_THRESH:
                        exit_still_valid = True

                # 如果当前出口无效，切换到最优备选出口
                if not exit_still_valid and all_safe_exits:
                    # 选择最优出口
                    best_exit = all_safe_exits[0]
                    if best_exit != current_target_exit:
                        self.exit_positions_for_agents[i] = best_exit
                        self.agent_exit_switch_count[i] += 1
                        # 更新拥堵计数
                        if current_target_exit in self.exit_congestion:
                            self.exit_congestion[current_target_exit] = max(0, self.exit_congestion[
                                current_target_exit] - 1)
                        if best_exit in self.exit_congestion:
                            self.exit_congestion[best_exit] += 1

                        exit_id = self.exit_positions.index(best_exit) if best_exit in self.exit_positions else -1
                        self.log_system.log_event("AGENT_EVENT", "SWITCH_EXIT_OPTIMIZED", i, x, y, self.smoke_map[x, y],
                                                  self.density_map[x, y], exit_id, "ACTIVE", len(self.agent_paths[i]),
                                                  self.agent_exit_switch_count[i])

                # ========== 路径规划（优化：多目标） ==========
                # 使用所有安全出口作为备选目标
                goal_exits = [self.exit_positions_for_agents[i]] + all_safe_exits
                # 去重
                goal_exits = list(dict.fromkeys(goal_exits))

                # 规划路径
                path = self.a_star_search(current_agent_pos, goal_exits)

                # ========== 移动逻辑（优化） ==========
                moved = False
                if len(path) > 1:
                    next_pos = path[1]
                    if (0 <= next_pos[0] < H and 0 <= next_pos[1] < W and
                            not self.is_in_fire_zone(next_pos) and
                            self.occ_grid[next_pos] == 0 and
                            self.smoke_map[next_pos] <= SMOKE_DANGER_THRESHOLD):
                        self.agent_positions[i] = next_pos
                        self.agent_paths[i].append(next_pos)
                        exit_id = self.exit_positions.index(self.exit_positions_for_agents[i]) if \
                        self.exit_positions_for_agents[i] in self.exit_positions else -1
                        self.log_system.log_event("AGENT_EVENT", "MOVED_OPTIMIZED", i, x, y, self.smoke_map[x, y],
                                                  self.density_map[x, y], exit_id, "ACTIVE", len(self.agent_paths[i]),
                                                  self.agent_exit_switch_count[i])
                        moved = True

                # 如果无法沿规划路径移动，尝试随机移动到安全邻居
                if not moved:
                    neighbors = self.get_neighbors(current_agent_pos)
                    valid_neighbors = [n for n in neighbors if
                                       0 <= n[0] < H and 0 <= n[1] < W and
                                       not self.is_in_fire_zone(n) and
                                       self.occ_grid[n] == 0 and
                                       self.smoke_map[n] <= SMOKE_DANGER_THRESHOLD]

                    if valid_neighbors:
                        # 优化：优先选择朝向最近出口的邻居
                        best_neighbor = None
                        min_dist = float('inf')
                        target_exit = self.exit_positions_for_agents[i]

                        for neighbor in valid_neighbors:
                            dist = abs(neighbor[0] - target_exit[0]) + abs(neighbor[1] - target_exit[1])
                            if dist < min_dist:
                                min_dist = dist
                                best_neighbor = neighbor

                        if best_neighbor:
                            next_pos = best_neighbor
                            self.agent_positions[i] = next_pos
                            self.agent_paths[i].append(next_pos)
                            self.log_system.log_event("AGENT_EVENT", "RANDOM_MOVE_OPTIMIZED", i, x, y,
                                                      self.smoke_map[x, y],
                                                      self.density_map[x, y], -1, "ACTIVE", len(self.agent_paths[i]),
                                                      self.agent_exit_switch_count[i])
                            moved = True

                # 仍然无法移动，才标记为被困
                if not moved:
                    # 最后尝试：检查是否真的没有任何可行的移动方向
                    all_possible_neighbors = self.get_neighbors(current_agent_pos)
                    any_safe = any([(0 <= n[0] < H and 0 <= n[1] < W and
                                     not self.is_in_fire_zone(n) and
                                     self.occ_grid[n] == 0 and
                                     self.smoke_map[n] <= SMOKE_DANGER_THRESHOLD)
                                    for n in all_possible_neighbors])

                    if not any_safe:
                        self.dead_agents[i] = True
                        self.log_system.log_event("AGENT_EVENT", "TRAPPED_FINAL", i, x, y, self.smoke_map[x, y],
                                                  self.density_map[x, y], -1, "DEAD", len(self.agent_paths[i]),
                                                  self.agent_exit_switch_count[i])

            # 4. 记录烟雾暴露
            for i in range(NUM_AGENTS):
                if not self.dead_agents[i] and i < len(self.agent_positions):
                    x, y = self.agent_positions[i]
                    if 0 <= x < H and 0 <= y < W:
                        RESULTS['smoke_exposure'][i] += self.smoke_map[x, y] * TIME_STEP

            # 5. 检查模拟结束条件
            if all(self.escaped_agents[i] or self.dead_agents[i] for i in range(NUM_AGENTS)):
                self.stop_simulation()

            self.current_time += TIME_STEP

        except Exception as e:
            print(f"单步模拟错误: {e}")
            self.stop_simulation()

    def start_simulation(self):
        try:
            if self.simulation_timer is not None:
                self.simulation_timer.stop()

            self.log_system.initialize_log()

            self.simulating = True
            self.current_time = 0

            self.simulation_timer = QTimer()
            self.simulation_timer.timeout.connect(self.step_simulation)
            self.simulation_timer.start(int(TIME_STEP * 200))

        except Exception as e:
            print(f"启动模拟失败: {e}")

    def print_simulation_results(self):
        print("\n" + "=" * 80)
        print("📊 模拟完成 - 详细数据输出（出口优化版）")
        print("=" * 80)

        # 1. 打印初始出口位置
        print("\n1. 🚪 初始出口位置:")
        if self.exit_positions:
            for idx, pos in enumerate(self.exit_positions):
                congestion = self.exit_congestion.get(pos, 0)
                smoke = self.smoke_map[pos[0], pos[1]] if (0 <= pos[0] < self.smoke_map.shape[0] and
                                                           0 <= pos[1] < self.smoke_map.shape[1]) else 0
                print(
                    f"   出口{idx + 1}: 网格坐标 ({pos[0]}, {pos[1]}) | 拥堵人数: {congestion} | 烟雾浓度: {smoke:.1f}")
        else:
            print("   无出口（使用默认出口位置）")

        # 2. 打印所有火源网格坐标
        print("\n2. 🔥 火源网格坐标:")
        if FIRE_SOURCES:
            for idx, pos in enumerate(FIRE_SOURCES):
                print(f"   火源{idx + 1}: 网格坐标 ({pos[0]}, {pos[1]})")
        else:
            print("   无火源")

        # 3. 打印含有烟雾的网格坐标及浓度
        print("\n3. 💨 含烟雾的网格坐标及浓度（浓度>0）:")
        smoke_coords = np.argwhere(self.smoke_map > 0)
        if len(smoke_coords) > 0:
            max_print = 50
            for idx, (x, y) in enumerate(smoke_coords[:max_print]):
                concentration = round(self.smoke_map[x, y], 2)
                print(f"   网格({x}, {y}): 烟雾浓度 {concentration}")
            if len(smoke_coords) > max_print:
                print(f"   ... 共{len(smoke_coords)}个网格有烟雾，仅显示前{max_print}个")
        else:
            print("   无烟雾")

        # 4. 打印每个人员的疏散路径轨迹坐标
        print("\n4. 👥 人员疏散路径轨迹坐标:")
        for i in range(min(NUM_AGENTS, len(self.agent_paths))):
            status = "疏散成功" if self.escaped_agents[i] else ("死亡" if self.dead_agents[i] else "未完成")
            switch_count = self.agent_exit_switch_count[i]
            print(f"\n   人员{i + 1} ({status}) | 出口切换次数: {switch_count}:")
            if self.agent_paths[i]:
                path_str = []
                for pos in self.agent_paths[i]:
                    path_str.append(f"({pos[0]}, {pos[1]})")

                chunk_size = 5
                for j in range(0, len(path_str), chunk_size):
                    chunk = path_str[j:j + chunk_size]
                    print(f"      {j // chunk_size + 1}: {' → '.join(chunk)}")

                print(f"      路径总长度: {len(self.agent_paths[i])} 步")
            else:
                print("      无路径数据")

        print("\n" + "=" * 80 + "\n")

    def stop_simulation(self):
        try:
            self.simulating = False
            if self.simulation_timer is not None:
                self.simulation_timer.stop()
                self.simulation_timer = None

            self.log_system.log_simulation_end()
            self.log_system.close()

            RESULTS['time_to_exit'] = [len(path) * TIME_STEP for path in self.agent_paths]
            for i in range(NUM_AGENTS):
                RESULTS['safety_score'][i] = 1.0 / (1.0 + RESULTS['smoke_exposure'][i])
            RESULTS['agent_paths'] = self.agent_paths

            escaped_count = sum(self.escaped_agents)
            dead_count = sum(self.dead_agents)
            total = min(NUM_AGENTS, len(self.agent_positions))
            print(f"\n=== 模拟报告（出口优化版） ===")
            print(f"总人数: {total} | 疏散成功: {escaped_count} | 伤亡: {dead_count}")
            print(f"平均出口切换次数: {np.mean(self.agent_exit_switch_count):.1f}")
            print(f"模拟时长: {self.current_time}s")

            self.print_simulation_results()

        except Exception as e:
            print(f"停止模拟失败: {e}")

    def add_fire_source(self, position):
        x, y = int(position[0]), int(position[1])
        H, W = self.occ_grid.shape
        if not (0 <= x < H and 0 <= y < W):
            print(f"火源坐标({x},{y})超出网格范围")
            return
        fire_pos = (x, y)
        if fire_pos in FIRE_SOURCES:
            print(f"火源({x},{y})已存在")
            return
        FIRE_SOURCES.append(fire_pos)
        self.smoke_map[x, y] += SMOKE_INIT_CONCENTRATION
        self.smoke_map = gaussian_filter(self.smoke_map, sigma=SMOKE_DIFFUSION_SIGMA)
        self.smoke_map = np.clip(self.smoke_map, 0.0, 2000.0)

        # 修复点：使用 initialize_exit_assignments 代替手动更新出口分配
        # 1. 重新筛选安全出口
        self.initialize_exit_positions()
        # 2. 重新为每个人员分配最优出口
        self.initialize_exit_assignments()

        # 确保火源附近人员被正确标记
        for i in range(NUM_AGENTS):
            if self.escaped_agents[i] or self.dead_agents[i]:
                continue
            x_agent, y_agent = self.agent_positions[i]
            if ((x_agent - x) ** 2 + (y_agent - y) ** 2) ** 0.5 <= 1:
                self.dead_agents[i] = True
                self.log_system.log_event(
                    "AGENT_EVENT", "DEAD_IN_FIRE", i, x_agent, y_agent, self.smoke_map[x_agent, y_agent],
                    self.density_map[x_agent, y_agent], -1, "DEAD", len(self.agent_paths[i]),
                    self.agent_exit_switch_count[i]
                )

        print(f"添加火源: {fire_pos}，当前火源数量: {len(FIRE_SOURCES)}")

    def clear_all_fires(self):
        global FIRE_SOURCES
        FIRE_SOURCES = []
        self.first_smoke_generation = True
        self.smoke_map = np.zeros_like(self.occ_grid, dtype=np.float64)
        self.initialize_exit_positions()
        self.initialize_exit_assignments()
        self.agent_exit_switch_count = [0] * NUM_AGENTS
        print("已清空所有火源，重新分配出口完成")

    def set_num_agents(self, value):
        global NUM_AGENTS
        NUM_AGENTS = max(1, min(int(value), 100))
        self.reset_simulation()

    def set_smoke_gen_rate(self, value):
        global SMOKE_GEN_RATE
        SMOKE_GEN_RATE = float(value)

    def set_simulation_time(self, value):
        global SIMULATION_TIME
        SIMULATION_TIME = max(10, int(value))

    def set_agent_positions(self, positions):
        global NUM_AGENTS
        valid_pos = []
        H, W = self.occ_grid.shape
        for (x, y) in positions:
            if 0 <= x < H and 0 <= y < W and not self.is_in_fire_zone((x, y)) and self.occ_grid[x, y] == 0:
                valid_pos.append((int(x), int(y)))

        NUM_AGENTS = len(valid_pos)
        self.agent_positions = valid_pos
        self.agent_paths = [[pos] for pos in valid_pos]
        self.agent_exit_switch_count = [0] * NUM_AGENTS
        self.initialize_exit_assignments()

    def get_visualization(self):
        H, W = self.occ_grid.shape
        visual = np.zeros((H, W, 3), dtype=np.uint8)
        visual[:, :, :] = 255

        grid_color = (180, 180, 180)
        for i in range(0, H, 2):
            cv2.line(visual, (0, i), (W - 1, i), grid_color, 1)
        for j in range(0, W, 2):
            cv2.line(visual, (j, 0), (j, H - 1), grid_color, 1)

        visual[self.occ_grid == 1] = (0, 0, 0)
        visual[self.free_grid == 2] = (50, 205, 50)
        visual[self.free_grid == 3] = (30, 144, 255)

        density_colors = np.zeros((H, W, 3), dtype=np.uint8)
        mask_low = (self.density_map > 0) & (self.density_map <= DENSITY_LOW_THRESH)
        density_colors[mask_low] = (173, 216, 230)
        mask_mid = (self.density_map > DENSITY_LOW_THRESH) & (self.density_map <= DENSITY_MID_THRESH)
        density_colors[mask_mid] = (255, 165, 0)
        mask_high = self.density_map > DENSITY_MID_THRESH
        density_colors[mask_high] = (255, 0, 0)
        visual = cv2.addWeighted(visual, 1 - DENSITY_ALPHA, density_colors, DENSITY_ALPHA, 0)

        smoke_norm = np.clip(self.smoke_map, 0, 2000) / 2000
        smoke_colors = np.zeros((H, W, 3), dtype=np.uint8)
        smoke_colors[smoke_norm <= 0.3] = (255, 255, 150)
        smoke_colors[(smoke_norm > 0.3) & (smoke_norm <= 0.6)] = (255, 165, 0)
        smoke_colors[smoke_norm > 0.6] = (255, 0, 0)
        visual = cv2.addWeighted(visual, 0.7, smoke_colors, 0.3, 0)

        for i in range(min(NUM_AGENTS, len(self.agent_positions))):
            x, y = self.agent_positions[i]
            if 0 <= x < H and 0 <= y < W:
                if self.escaped_agents[i]:
                    cv2.circle(visual, (y, x), 1, (0, 255, 0), -1)
                elif self.dead_agents[i]:
                    cv2.circle(visual, (y, x), 1, (0, 0, 0), -1)
                else:
                    cv2.circle(visual, (y, x), 1, (0, 0, 255), -1)

        for path in self.agent_paths:
            if len(path) > 1:
                for j in range(len(path) - 1):
                    x1, y1 = path[j]
                    x2, y2 = path[j + 1]
                    if 0 <= x1 < H and 0 <= y1 < W and 0 <= x2 < H and 0 <= y2 < W:
                        cv2.line(visual, (y1, x1), (y2, x2), (0, 255, 255), 1)

        for (x, y) in FIRE_SOURCES:
            if 0 <= x < H and 0 <= y < W:
                cv2.circle(visual, (y, x), 1, (255, 0, 0), -1)
                cv2.circle(visual, (y, x), FIRE_BUFFER_ZONE, (255, 182, 193), 1)

        # 优化：可视化出口拥堵情况
        for exit_pos in self.exit_positions:
            if 0 <= exit_pos[0] < H and 0 <= exit_pos[1] < W:
                congestion = self.exit_congestion.get(exit_pos, 0)
                # 根据拥堵程度绘制出口圆圈
                if congestion < 2:
                    cv2.circle(visual, (exit_pos[1], exit_pos[0]), 3, (0, 255, 0), 1)
                elif congestion < EXIT_CONGESTION_THRESH:
                    cv2.circle(visual, (exit_pos[1], exit_pos[0]), 3, (255, 165, 0), 1)
                else:
                    cv2.circle(visual, (exit_pos[1], exit_pos[0]), 3, (255, 0, 0), 1)

        return visual

    def get_smoke_visualization(self):
        """获取烟雾浓度热力图的QPixmap"""
        H, W = self.smoke_map.shape

        # 确保有烟雾数据
        if np.max(self.smoke_map) <= 0:
            # 创建默认的烟雾图
            smoke_norm = np.zeros((H, W))
        else:
            # 归一化烟雾浓度（0-1）
            smoke_norm = np.clip(self.smoke_map, 0, 2000) / 2000.0

        # 创建彩色图像
        smoke_colors = np.zeros((H, W, 3), dtype=np.uint8)

        # 使用颜色映射
        for i in range(H):
            for j in range(W):
                val = smoke_norm[i, j]
                if val <= 0.3:
                    # 浅黄到橙色
                    r = 255
                    g = 255
                    b = int(150 + 105 * (val / 0.3))
                elif val <= 0.6:
                    # 橙色到红色
                    ratio = (val - 0.3) / 0.3
                    r = 255
                    g = int(255 - 90 * ratio)
                    b = int(255 - 255 * ratio)
                else:
                    # 红色到深红
                    ratio = (val - 0.6) / 0.4
                    r = 255
                    g = int(165 - 165 * ratio)
                    b = 0

        # 转换为QImage
        q_img = QImage(smoke_colors.data, W, H, W * 3, QImage.Format_RGB888)
        return QPixmap.fromImage(q_img)


# ===================== 画布类 =====================
class EvacuationCanvas(QWidget):
    def __init__(self, simulator):
        super().__init__()
        self.simulator = simulator
        self.agent_setting_mode = False
        self.scale = 5.0
        self.min_scale = 1.0
        self.max_scale = 10.0
        self.temp_agent_pos = []

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)

        viz = self.simulator.get_visualization()
        H, W = viz.shape[:2]

        q_img = QImage(viz.data, W, H, W * 3, QImage.Format_RGB888)
        scaled_img = q_img.scaled(int(W * self.scale), int(H * self.scale), Qt.KeepAspectRatio)
        painter.drawImage(0, 0, scaled_img)

        if self.agent_setting_mode:
            painter.setPen(QPen(Qt.blue, 3))
            for (x, y) in self.temp_agent_pos:
                sx = int(x * self.scale)
                sy = int(y * self.scale)
                painter.drawEllipse(sy, sx, int(3 * self.scale), int(3 * self.scale))

    def wheelEvent(self, event):
        if event.angleDelta().y() > 0:
            self.scale = min(self.scale * 1.1, self.max_scale)
        else:
            self.scale = max(self.scale / 1.1, self.min_scale)
        self.update()

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton and self.agent_setting_mode:
            x_win = event.x() / self.scale
            y_win = event.y() / self.scale
            H, W = self.simulator.occ_grid.shape
            grid_x = int(min(max(y_win, 0), H - 1))
            grid_y = int(min(max(x_win, 0), W - 1))

            if not self.simulator.is_in_fire_zone((grid_x, grid_y)) and self.simulator.occ_grid[grid_x, grid_y] == 0:
                self.temp_agent_pos.append((grid_x, grid_y))
                self.simulator.set_agent_positions(self.temp_agent_pos)
                self.update()

    def set_agent_setting_mode(self, enabled):
        self.agent_setting_mode = enabled
        if enabled:
            self.setCursor(QCursor(Qt.CrossCursor))
            self.temp_agent_pos = self.simulator.agent_positions.copy()
        else:
            self.setCursor(QCursor(Qt.ArrowCursor))


# ===================== UI类 =====================
class EvacuationSimulatorUI(QMainWindow):
    def __init__(self, simulator):
        super().__init__()
        self.simulator = simulator
        self.setWindowTitle("城市综合体疏散模拟系统（出口优化版）")
        self.setGeometry(100, 100, 1200, 700)

        main_widget = QWidget()
        main_layout = QHBoxLayout()

        self.canvas = EvacuationCanvas(simulator)
        self.canvas.setMinimumSize(800, 600)

        control_panel = self.create_control_panel()

        # 添加烟雾可视化窗口
        smoke_panel = self.create_smoke_view()
        main_layout.addWidget(smoke_panel)

        main_layout.addWidget(self.canvas)
        main_layout.addWidget(control_panel)
        main_widget.setLayout(main_layout)
        self.setCentralWidget(main_widget)

        self.status_bar = self.statusBar()
        self.status_bar.showMessage("系统就绪 | 火源数量：0 | 人员数量：20 | 出口优化模式")

        self.update_timer = QTimer()
        self.update_timer.timeout.connect(self.update_canvas)
        self.update_timer.start(100)

    def create_control_panel(self):
        panel = QGroupBox("控制面板（出口优化版）")
        layout = QVBoxLayout()

        # 1. 火源设置
        fire_group = QGroupBox("🔥 火源设置")
        fire_layout = QVBoxLayout()

        fire_pos_layout = QHBoxLayout()
        fire_pos_layout.addWidget(QLabel("火源坐标："))
        self.fire_x = QSpinBox()
        self.fire_x.setRange(0, self.simulator.occ_grid.shape[0] - 1)
        self.fire_x.setValue(20)
        self.fire_y = QSpinBox()
        self.fire_y.setRange(0, self.simulator.occ_grid.shape[1] - 1)
        self.fire_y.setValue(20)
        fire_add_btn = QPushButton("添加火源")
        fire_add_btn.clicked.connect(self.add_fire)
        fire_clear_btn = QPushButton("清空火源")
        fire_clear_btn.clicked.connect(self.clear_fire)
        fire_pos_layout.addWidget(self.fire_x)
        fire_pos_layout.addWidget(self.fire_y)
        fire_pos_layout.addWidget(fire_add_btn)
        fire_pos_layout.addWidget(fire_clear_btn)
        fire_layout.addLayout(fire_pos_layout)

        smoke_layout = QHBoxLayout()
        smoke_layout.addWidget(QLabel("烟雾生成率："))
        self.smoke_gen_slider = QSlider(Qt.Horizontal)
        self.smoke_gen_slider.setRange(10, 100)
        self.smoke_gen_slider.setValue(int(SMOKE_GEN_RATE))
        self.smoke_gen_slider.valueChanged.connect(self.update_smoke_gen)
        self.smoke_gen_label = QLabel(f"{SMOKE_GEN_RATE:.0f}")
        smoke_layout.addWidget(self.smoke_gen_slider)
        smoke_layout.addWidget(self.smoke_gen_label)
        fire_layout.addLayout(smoke_layout)
        fire_group.setLayout(fire_layout)
        layout.addWidget(fire_group)

        # 2. 人员设置
        agent_group = QGroupBox("👥 人员设置")
        agent_layout = QVBoxLayout()

        agent_num_layout = QHBoxLayout()
        agent_num_layout.addWidget(QLabel("人员数量："))
        self.agent_num_spin = QSpinBox()
        self.agent_num_spin.setRange(1, 100)
        self.agent_num_spin.setValue(NUM_AGENTS)
        self.agent_num_spin.valueChanged.connect(self.update_agent_num)
        agent_num_layout.addWidget(self.agent_num_spin)

        agent_btn_layout = QHBoxLayout()
        reset_agent_btn = QPushButton("重置人员")
        reset_agent_btn.clicked.connect(self.simulator.reset_simulation)
        set_agent_btn = QPushButton("手动添加人员")
        set_agent_btn.clicked.connect(self.toggle_agent_setting)
        agent_btn_layout.addWidget(reset_agent_btn)
        agent_btn_layout.addWidget(set_agent_btn)

        agent_layout.addLayout(agent_num_layout)
        agent_layout.addLayout(agent_btn_layout)
        agent_group.setLayout(agent_layout)
        layout.addWidget(agent_group)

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

        sim_btn_layout = QHBoxLayout()
        self.start_btn = QPushButton("开始模拟")
        self.start_btn.clicked.connect(self.start_simulation)
        self.stop_btn = QPushButton("停止模拟")
        self.stop_btn.setEnabled(False)
        self.stop_btn.clicked.connect(self.stop_simulation)
        sim_btn_layout.addWidget(self.start_btn)
        sim_btn_layout.addWidget(self.stop_btn)

        self.sim_status = QLabel("状态：未开始")

        sim_layout.addLayout(sim_time_layout)
        sim_layout.addLayout(sim_btn_layout)
        sim_layout.addWidget(self.sim_status)
        sim_group.setLayout(sim_layout)
        layout.addWidget(sim_group)

        # 4. 出口优化设置（新增）
        exit_opt_group = QGroupBox("🚪 出口优化设置")
        exit_opt_layout = QVBoxLayout()

        congestion_layout = QHBoxLayout()
        congestion_layout.addWidget(QLabel("出口拥堵阈值："))
        self.congestion_spin = QSpinBox()
        self.congestion_spin.setRange(2, 10)
        self.congestion_spin.setValue(EXIT_CONGESTION_THRESH)
        self.congestion_spin.valueChanged.connect(self.update_congestion_thresh)
        congestion_layout.addWidget(self.congestion_spin)
        congestion_layout.addWidget(QLabel("人"))

        recheck_layout = QHBoxLayout()
        recheck_layout.addWidget(QLabel("出口重检间隔："))
        self.recheck_spin = QSpinBox()
        self.recheck_spin.setRange(1, 5)
        self.recheck_spin.setValue(EXIT_RECHECK_INTERVAL)
        self.recheck_spin.valueChanged.connect(self.update_recheck_interval)
        recheck_layout.addWidget(self.recheck_spin)
        recheck_layout.addWidget(QLabel("步"))

        exit_opt_layout.addLayout(congestion_layout)
        exit_opt_layout.addLayout(recheck_layout)
        exit_opt_group.setLayout(exit_opt_layout)
        layout.addWidget(exit_opt_group)

        # 5. 日志显示
        log_group = QGroupBox("📝 日志")
        log_layout = QVBoxLayout()
        self.log_text = QTextEdit()
        self.log_text.setReadOnly(True)
        self.log_text.setMaximumHeight(150)
        log_refresh_btn = QPushButton("刷新日志")
        log_refresh_btn.clicked.connect(self.refresh_log)
        log_layout.addWidget(self.log_text)
        log_layout.addWidget(log_refresh_btn)
        log_group.setLayout(log_layout)
        layout.addWidget(log_group)

        layout.addStretch()
        panel.setLayout(layout)
        return panel

    def create_smoke_view(self):
        """创建烟雾浓度可视化窗口"""
        smoke_view = QGroupBox("烟雾浓度可视化")
        smoke_layout = QVBoxLayout()

        self.smoke_view = QLabel()
        self.smoke_view.setPixmap(QPixmap())
        self.smoke_view.setAlignment(Qt.AlignCenter)
        self.smoke_view.setMinimumSize(300, 200)

        # 添加标题
        title = QLabel("烟雾浓度热力图")
        title.setStyleSheet("font-weight: bold; font-size: 12px;")
        title.setAlignment(Qt.AlignCenter)

        smoke_layout.addWidget(title)
        smoke_layout.addWidget(self.smoke_view)
        smoke_view.setLayout(smoke_layout)

        return smoke_view


    # ----------------- UI事件处理 -----------------
    def add_fire(self):
        x = self.fire_x.value()
        y = self.fire_y.value()
        self.simulator.add_fire_source((x, y))
        self.status_bar.showMessage(
            f"添加火源({x},{y}) | 火源数量：{len(FIRE_SOURCES)} | 人员数量：{NUM_AGENTS} | 出口优化模式")
        self.canvas.update()

    def clear_fire(self):
        self.simulator.clear_all_fires()
        self.status_bar.showMessage(f"清空火源 | 火源数量：0 | 人员数量：{NUM_AGENTS} | 出口优化模式")
        self.canvas.update()

    def update_smoke_gen(self, value):
        self.simulator.set_smoke_gen_rate(value)
        self.smoke_gen_label.setText(f"{value:.0f}")

    def update_agent_num(self, value):
        self.simulator.set_num_agents(value)
        self.status_bar.showMessage(f"人员数量：{value} | 火源数量：{len(FIRE_SOURCES)} | 出口优化模式")

    def update_sim_time(self, value):
        self.simulator.set_simulation_time(value)

    def update_congestion_thresh(self, value):
        global EXIT_CONGESTION_THRESH
        EXIT_CONGESTION_THRESH = value
        self.status_bar.showMessage(f"出口拥堵阈值更新为：{value}人 | 出口优化模式")

    def update_recheck_interval(self, value):
        global EXIT_RECHECK_INTERVAL
        EXIT_RECHECK_INTERVAL = value
        self.status_bar.showMessage(f"出口重检间隔更新为：{value}步 | 出口优化模式")

    def toggle_agent_setting(self):
        self.canvas.set_agent_setting_mode(not self.canvas.agent_setting_mode)
        if self.canvas.agent_setting_mode:
            self.status_bar.showMessage(f"手动添加人员模式：点击画布添加 | 火源数量：{len(FIRE_SOURCES)} | 出口优化模式")
        else:
            self.status_bar.showMessage(f"退出手动添加模式 | 火源数量：{len(FIRE_SOURCES)} | 出口优化模式")

    def start_simulation(self):
        self.simulator.start_simulation()
        self.start_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self.sim_status.setText("状态：运行中（出口优化）")

    def stop_simulation(self):
        self.simulator.stop_simulation()
        self.start_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.sim_status.setText("状态：已停止")
        self.refresh_log()

    def refresh_log(self):
        try:
            if self.simulator.log_system.log_filename and os.path.exists(self.simulator.log_system.log_filename):
                with open(self.simulator.log_system.log_filename, 'r', encoding='utf-8') as f:
                    lines = f.readlines()[-100:]
                    self.log_text.setText(''.join(lines))
            else:
                self.log_text.setText("暂无日志数据")
        except Exception as e:
            self.log_text.setText(f"日志加载失败：{str(e)}")

    def update_canvas(self):
        try:
            self.canvas.update()

            # 更新烟雾浓度可视化 - 确保正确获取并显示
            if hasattr(self, 'simulator') and hasattr(self.simulator, 'smoke_map'):
                smoke_pixmap = self.simulator.get_smoke_visualization()
                if not smoke_pixmap.isNull():
                    # 缩放以适应显示区域
                    scaled_pixmap = smoke_pixmap.scaled(
                        self.smoke_view.size(),
                        Qt.KeepAspectRatio,
                        Qt.SmoothTransformation
                    )
                    self.smoke_view.setPixmap(scaled_pixmap)
                else:
                    # 创建默认的烟雾视图
                    self.create_default_smoke_view()
        except Exception as e:
            print(f"画布更新失败：{e}")

    def create_default_smoke_view(self):
        """创建默认烟雾视图"""
        H, W = 200, 300
        default_smoke = np.zeros((H, W, 3), dtype=np.uint8)
        default_smoke[:, :] = [200, 200, 200]  # 灰色背景

        # 添加标题
        q_img = QImage(default_smoke.data, W, H, W * 3, QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(q_img)
        self.smoke_view.setPixmap(pixmap)


# ===================== 主程序 =====================
def main():
    np.seterr(all='warn')

    if not os.path.exists(GRID_DIR):
        os.makedirs(GRID_DIR)
        default_grid = np.zeros((100, 100))
        default_exit = np.zeros((100, 100))
        default_exit[-5, -5] = 1
        np.save(OCCUPANCY_GRID, default_grid)
        np.save(EXITS_MASK, default_exit)
        np.save(STAIRS_MASK, default_grid)

    try:
        app = QApplication(sys.argv)
        simulator = EvacuationSimulator()
        window = EvacuationSimulatorUI(simulator)
        window.show()

        def handle_exception(exc_type, exc_value, exc_traceback):
            print(f"全局异常捕获: {exc_type} - {exc_value}")

        sys.excepthook = handle_exception

        sys.exit(app.exec_())
    except Exception as e:
        print(f"程序启动失败: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()