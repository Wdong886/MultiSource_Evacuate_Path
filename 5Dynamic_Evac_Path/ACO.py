#蚁群算法

import sys
import os
import numpy as np
import pandas as pd
from PyQt5.QtWidgets import *
from PyQt5.QtCore import *
from PyQt5.QtGui import *
import matplotlib.pyplot as plt
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from matplotlib.colors import LinearSegmentedColormap
import json
from datetime import datetime
import traceback
import random
import heapq
from collections import deque

print("开始导入模块...")

# 检查必要的模块
try:
    from PyQt5.QtWidgets import QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QGroupBox, QLabel, \
        QPushButton, QSpinBox, QSlider, QFileDialog, QMessageBox, QListWidget, QListWidgetItem, QComboBox, \
        QCheckBox, QRadioButton, QButtonGroup, QTextEdit, QTableWidget, QTableWidgetItem, QLineEdit, QScrollArea
    from PyQt5.QtCore import Qt, QTimer
    from PyQt5.QtGui import QFont, QColor, QPainter
    import matplotlib

    matplotlib.use('Qt5Agg')  # 设置Matplotlib使用Qt5后端
    print("模块导入成功")
except Exception as e:
    print(f"模块导入失败: {e}")
    print("请确保已安装以下模块: PyQt5, numpy, pandas, matplotlib")
    print("安装命令: pip install PyQt5 numpy pandas matplotlib")


class Agent:
    """人员类，表示单个疏散人员"""

    def __init__(self, id, start_pos, color=None):
        self.id = id
        self.current_pos = start_pos  # (y, x) 格式
        self.start_pos = start_pos
        self.target_exit = None  # 目标出口
        self.path = []  # 规划路径
        self.path_index = 0  # 当前路径索引
        self.escaped = False
        self.dead = False
        self.smoke_exposure = 0.0
        self.moving = False
        self.base_speed = 1.0  # 基础移动速度（网格/步）
        self.current_speed = 1.0  # 当前移动速度
        self.color = color or self.generate_color()
        self.escape_time = None  # 逃生时间
        self.path_cost = 0  # 路径总成本
        self.stuck_time = 0  # 被困时间
        self.last_plan_time = 0  # 上次规划路径的时间
        self.plan_interval = 2  # 路径重规划间隔（时间步）
        self.trajectory = [start_pos]  # 轨迹记录，包含所有经过的位置
        self.escape_trajectory = []  # 逃生后的完整路径轨迹

    def update_speed_based_on_smoke(self, smoke_concentration):
        """根据烟雾浓度调整移动速度"""
        # 获取安全阈值（这里假设可以从外部传入或使用默认值）
        safety_threshold = 300  # 默认值，实际应从系统获取

        if smoke_concentration > safety_threshold * 0.7:  # 高烟雾
            speed_factor = 0.3  # 严重减速
            self.current_speed = max(0.1, self.base_speed * speed_factor)  # 最小速度0.1
        elif smoke_concentration > safety_threshold * 0.4:  # 中烟雾
            speed_factor = 0.6  # 中等减速
            self.current_speed = self.base_speed * speed_factor
        elif smoke_concentration > safety_threshold * 0.1:  # 低烟雾
            speed_factor = 0.8  # 轻微减速
            self.current_speed = self.base_speed * speed_factor
        else:
            # 无烟雾，速度由通行能力决定
            pass  # 不修改速度，保持通行能力调整后的速度

    def update_speed_based_on_traffic(self, traffic_level):
        """根据通行能力调整移动速度"""
        # 通行能力等级: 0-不拥堵, 1-轻度拥堵, 2-较为拥挤, 3-重度拥堵
        speed_factors = {
            0: 1.0,  # 正常速度
            1: 0.7,  # 轻度减速
            2: 0.4,  # 中度减速
            3: 0.2,  # 重度减速
            -1: 1.0  # 无数据，轻微减速
        }
        self.current_speed = self.base_speed * speed_factors.get(traffic_level, 0.8)

    def generate_color(self):
        """生成随机颜色"""
        colors = [
            (1, 0, 0),  # 红色
            (0, 0, 1),  # 蓝色
            (0, 1, 0),  # 绿色
            (1, 1, 0),  # 黄色
            (1, 0, 1),  # 紫色
            (0, 1, 1),  # 青色
            (1, 0.5, 0),  # 橙色
            (0.5, 0, 0.5),  # 深紫
            (0, 0.5, 0),  # 深绿
            (0.5, 0.5, 0),  # 橄榄
        ]
        return colors[self.id % len(colors)]

    def get_color_rgb(self):
        """获取RGB颜色值"""
        return (int(self.color[0] * 255),
                int(self.color[1] * 255),
                int(self.color[2] * 255))

    def update_position(self, new_pos):
        """更新人员位置"""
        self.current_pos = new_pos
        self.trajectory.append(new_pos)  # 记录轨迹
        self.path_index += 1

    def calculate_path_cost(self, smoke_grid, traffic_grid, occupancy_grid):
        """计算当前路径的总成本（考虑烟雾和通行能力）"""
        if not self.path:
            return 0

        total_cost = 0
        for pos in self.path:
            y, x = pos
            if 0 <= y < smoke_grid.shape[0] and 0 <= x < smoke_grid.shape[1]:
                # 烟雾成本
                smoke_cost = smoke_grid[y, x] / 100.0
                # 通行能力成本（通行能力越低，成本越高）
                if traffic_grid[y, x] >= 0:
                    traffic_cost = 1.0 / (traffic_grid[y, x] + 1)  # 0-3级，值越小通行能力越差
                else:
                    traffic_cost = 1.0  # 无数据，设为最大成本

                # 障碍物检查
                if occupancy_grid[y, x] == 1:
                    obstacle_cost = 1000  # 障碍物成本极高
                else:
                    obstacle_cost = 0

                total_cost += smoke_cost + traffic_cost + obstacle_cost

        return total_cost

    def get_trajectory_coordinates(self):
        """获取轨迹坐标（格式：[(y1,x1), (y2,x2), ...]）"""
        return self.trajectory

    def get_escape_trajectory(self):
        """获取逃生完整路径轨迹"""
        if not self.escape_trajectory and self.trajectory:
            # 如果没有设置逃生轨迹，使用实际轨迹
            return self.trajectory
        return self.escape_trajectory


class SmokeSource:
    """烟雾源类，封装单个烟雾源的信息"""

    def __init__(self, id, center_y, center_x, smoke_data=None, csv_path=None, color=None):
        self.id = id
        self.center = (center_y, center_x)
        self.smoke_data = smoke_data
        self.csv_path = csv_path
        self.color = color or self.generate_color()
        self.current_time_step = 0
        self.smoke_grid = None
        self.smoke_front = None
        self.enabled = True
        self.name = f"烟雾源-{id}"
        self.user_csv_file = None  # 用户上传的CSV文件路径

    def generate_color(self):
        """生成随机但可区分的颜色"""
        colors = [
            (1, 0, 0),  # 红色
            (0, 1, 0),  # 绿色
            (0, 0, 1),  # 蓝色
            (1, 1, 0),  # 黄色
            (1, 0, 1),  # 紫色
            (0, 1, 1),  # 青色
            (1, 0.5, 0),  # 橙色
            (0.5, 0, 0.5),  # 深紫色
            (0, 0.5, 0),  # 深绿色
            (0.5, 0.5, 0),  # 橄榄色
        ]
        return colors[self.id % len(colors)]

    def get_color_rgb(self):
        """获取RGB颜色值"""
        return (int(self.color[0] * 255),
                int(self.color[1] * 255),
                int(self.color[2] * 255))

    def get_color_normalized(self):
        """获取归一化的颜色值"""
        return self.color


class TrafficArea:
    """通行能力区域类，封装单个通行能力区域的信息"""

    def __init__(self, id, name="", mask=None, traffic_data=None, csv_path=None, color=None):
        self.id = id
        self.name = name or f"通行区域-{id}"
        self.mask = mask  # 二维布尔数组，True表示属于该区域
        self.traffic_data = traffic_data  # DataFrame，包含时间序列的通行能力
        self.csv_path = csv_path
        self.color = color or self.generate_color()
        self.current_time_step = 0
        self.enabled = True
        self.traffic_grid = None  # 当前通行能力网格

    def generate_color(self):
        """生成随机但可区分的颜色"""
        colors = [
            (0.5, 0, 0),  # 暗红色
            (0, 0.5, 0),  # 暗绿色
            (0, 0, 0.5),  # 暗蓝色
            (0.5, 0.5, 0),  # 橄榄绿
            (0.5, 0, 0.5),  # 紫色
            (0, 0.5, 0.5),  # 青色
            (0.3, 0.2, 0.1),  # 棕色
            (0.2, 0.2, 0.5),  # 蓝灰色
            (0.5, 0.3, 0),  # 橙棕色
            (0.2, 0.5, 0.2),  # 草绿色
        ]
        return colors[self.id % len(colors)]

    def get_color_rgb(self):
        """获取RGB颜色值"""
        return (int(self.color[0] * 255),
                int(self.color[1] * 255),
                int(self.color[2] * 255))

    def get_color_normalized(self):
        """获取归一化的颜色值"""
        return self.color

    def get_traffic_level_name(self, level):
        """根据通行能力等级返回名称"""
        if level == 0:
            return "不拥堵"
        elif level == 1:
            return "轻度拥堵"
        elif level == 2:
            return "较为拥挤"
        elif level == 3:
            return "重度拥堵"
        else:
            return f"未知({level})"

    def update_traffic(self, time_step):
        """更新当前时间步的通行能力"""
        if self.traffic_data is None or self.mask is None:
            return None

        if time_step < len(self.traffic_data):
            traffic_level = self.traffic_data.iloc[time_step]['PersonnelDensity']
            return traffic_level
        elif len(self.traffic_data) > 0:
            # 如果超过时间范围，使用最后一个值
            traffic_level = self.traffic_data.iloc[-1]['PersonnelDensity']
            return traffic_level
        else:
            return None


class PathPlanner:
    """路径规划器，实现蚁群算法（Ant Colony Optimization）"""

    def __init__(self, occupancy_grid, exits_mask=None, stairs_mask=None):
        self.occupancy_grid = occupancy_grid
        self.exits_mask = exits_mask if exits_mask is not None else np.zeros_like(occupancy_grid)
        self.stairs_mask = stairs_mask if stairs_mask is not None else np.zeros_like(occupancy_grid)
        self.height, self.width = occupancy_grid.shape

        # 8个方向对应的坐标变化
        self.directions = [(-1, 0), (1, 0), (0, -1), (0, 1),
                           (-1, -1), (-1, 1), (1, -1), (1, 1)]
        self.dir_count = 8

        # 蚁群算法参数
        self.ant_count = 30          # 蚂蚁数量
        self.iterations = 50          # 最大迭代次数
        self.alpha = 1.0              # 信息素重要性因子
        self.beta = 2.0               # 启发信息重要性因子
        self.rho = 0.5                # 信息素蒸发率
        self.Q = 100                  # 信息素释放总量
        self.init_pheromone = 1.0     # 初始信息素值

    def heuristic(self, a, b):
        """启发式函数：曼哈顿距离（用于计算启发信息）"""
        return abs(a[0] - b[0]) + abs(a[1] - b[1])

    def get_neighbors(self, pos):
        """获取8个方向的邻居"""
        y, x = pos
        neighbors = []

        for dy, dx in self.directions:
            ny, nx = y + dy, x + dx
            if 0 <= ny < self.height and 0 <= nx < self.width:
                neighbors.append((ny, nx))

        return neighbors

    def calculate_move_cost(self, current, neighbor, smoke_grid, traffic_grid,
                            smoke_weight=0.7, traffic_weight=0.2, distance_weight=0.1,
                            safety_threshold=300):
        """
        计算移动成本（增强版）- 提高对烟雾的敏感性
        当烟雾权重高时，即使低浓度烟雾也会产生显著成本
        """
        y, x = neighbor

        # 基础移动成本（距离）
        if abs(neighbor[0] - current[0]) + abs(neighbor[1] - current[1]) == 2:
            base_cost = 1.414  # 对角线
        else:
            base_cost = 1.0  # 水平/垂直

        # 烟雾成本（增强敏感度）
        smoke_val = smoke_grid[y, x] if smoke_grid is not None else 0

        # 多层次烟雾惩罚机制
        smoke_multiplier = 1.0

        # 情况1：危险区域（超过安全阈值）- 极高成本
        if smoke_val > safety_threshold:
            smoke_multiplier = 150.0  # 大幅增加（从50增加到150）

        # 情况2：接近危险区域（阈值70-100%）- 高成本
        elif smoke_val > safety_threshold * 0.7:
            smoke_multiplier = 25.0  # 中等增加（从5增加到25）

        # 情况3：中等烟雾浓度（阈值40-70%）- 中等成本
        elif smoke_val > safety_threshold * 0.4:
            smoke_multiplier = 8.0  # 新增中等惩罚

        # 情况4：低烟雾浓度（阈值10-40%）- 低成本但显著
        elif smoke_val > safety_threshold * 0.1:
            smoke_multiplier = 2.0  # 新增低浓度惩罚

        # 情况5：极低烟雾浓度（阈值1-10%）- 轻微成本
        elif smoke_val > safety_threshold * 0.01:
            smoke_multiplier = 1.2  # 新增极低浓度轻微惩罚

        # 使用非线性函数增强烟雾成本
        # 当烟雾权重高时（>0.7），使用更强的非线性函数
        if smoke_weight > 0.7:
            # 对于高烟雾权重，使用更陡峭的非线性函数
            smoke_normalized = (smoke_val / 1000.0) ** 2.0  # 平方函数，使低浓度也产生显著成本
        else:
            smoke_normalized = smoke_val / 1000.0  # 线性归一化

        smoke_cost = smoke_weight * smoke_normalized * smoke_multiplier

        # 通行能力成本（通行能力越低，成本越高）
        traffic_val = traffic_grid[y, x] if traffic_grid is not None else -1

        if traffic_val >= 0:
            # traffic_val: 0-3, 值越小通行能力越好（0=不拥堵，3=重度拥堵）
            # 使用更陡峭的非线性函数
            if smoke_weight > 0.7:
                # 当烟雾权重高时，降低通行能力的影响（因为用户主要关注烟雾）
                traffic_cost = traffic_weight * (1.0 - traffic_val / 3.0) ** 1.5
            else:
                traffic_cost = traffic_weight * (1.0 - traffic_val / 3.0) ** 3.0
        else:
            # 无数据区域，设为中等成本
            traffic_cost = traffic_weight * 0.5

        # 障碍物成本（极高）
        obstacle_cost = 0
        if self.occupancy_grid[y, x] == 1:
            obstacle_cost = 100000  # 障碍物成本极高（从10000增加到100000）

        # 当前位置危险程度对移动成本的影响
        current_y, current_x = current
        current_smoke = smoke_grid[current_y, current_x] if smoke_grid is not None else 0

        # 逃离危险区域的奖励（负成本）
        escape_bonus = 0

        # 情况1：当前位置危险，强烈鼓励离开
        if current_smoke > safety_threshold * 0.7:
            escape_bonus = -3.0  # 大幅增加逃离奖励（从-0.5增加到-3.0）

        # 情况2：当前位置接近危险，适度鼓励离开
        elif current_smoke > safety_threshold * 0.4:
            escape_bonus = -1.5  # 新增中等逃离奖励

        # 情况3：当前位置有轻微烟雾，轻微鼓励离开
        elif current_smoke > safety_threshold * 0.1:
            escape_bonus = -0.5  # 新增轻微逃离奖励

        # 计算总成本
        # 根据烟雾权重调整各成本项的贡献
        if smoke_weight > 0.7:
            # 高烟雾权重模式：烟雾成本占主导
            total_cost = (
                    base_cost * distance_weight * 0.5 +  # 降低距离权重影响
                    smoke_cost * 2.0 +  # 放大烟雾成本
                    traffic_cost * 0.5 +  # 降低通行成本影响
                    obstacle_cost +
                    escape_bonus
            )
        else:
            # 正常模式：各成本项平衡
            total_cost = (
                    base_cost * distance_weight +
                    smoke_cost +
                    traffic_cost +
                    obstacle_cost +
                    escape_bonus
            )

        # 特别处理：如果目标位置烟雾浓度极高，大幅增加成本
        if smoke_val > safety_threshold * 1.5:  # 超过阈值150%
            total_cost *= 5.0  # 成本增加5倍

        return max(total_cost, 0.01)  # 确保成本不为负，最小值为0.01

    def ant_colony_search(self, start, goal, smoke_grid=None, traffic_grid=None,
                          smoke_weight=0.7, traffic_weight=0.2, distance_weight=0.1):
        """
        蚁群算法路径搜索，考虑烟雾和通行能力
        返回从start到goal的路径，如果找不到则返回空列表
        """
        if smoke_grid is None:
            smoke_grid = np.zeros_like(self.occupancy_grid)
        if traffic_grid is None:
            traffic_grid = np.full_like(self.occupancy_grid, -1)

        # 检查起点和终点是否有效
        if (self.occupancy_grid[start] == 1 or self.occupancy_grid[goal] == 1):
            return []

        # 初始化信息素矩阵：pheromone[y][x][d] 表示从节点(y,x)沿方向d移动到邻居的信息素浓度
        # 方向索引与self.directions对应
        pheromone = np.full((self.height, self.width, self.dir_count), self.init_pheromone, dtype=float)

        # 存储每次迭代的最佳路径及其成本
        best_path = None
        best_cost = float('inf')

        for iteration in range(self.iterations):
            # 每只蚂蚁构建路径
            ant_paths = []
            ant_costs = []

            for ant in range(self.ant_count):
                path = [start]
                current = start
                visited = set([start])
                max_steps = self.height * self.width  # 防止无限循环
                steps = 0

                while current != goal and steps < max_steps:
                    steps += 1
                    # 获取可行邻居（非障碍物且未访问过，但允许回溯？蚁群算法通常允许重复访问，但为避免循环，可禁止重复访问）
                    neighbors = self.get_neighbors(current)
                    valid_neighbors = []
                    probs = []

                    for n in neighbors:
                        if self.occupancy_grid[n] == 1:
                            continue  # 障碍物
                        # 计算移动成本
                        cost = self.calculate_move_cost(current, n, smoke_grid, traffic_grid,
                                                         smoke_weight, traffic_weight, distance_weight)
                        # 计算启发信息 eta = 1 / cost（成本越小，启发值越大）
                        eta = 1.0 / (cost + 1e-10)

                        # 确定方向索引
                        dy = n[0] - current[0]
                        dx = n[1] - current[1]
                        dir_idx = self.directions.index((dy, dx))

                        # 信息素值
                        tau = pheromone[current[0], current[1], dir_idx]

                        # 计算概率分子
                        prob = (tau ** self.alpha) * (eta ** self.beta)
                        valid_neighbors.append((n, dir_idx, cost))
                        probs.append(prob)

                    if not valid_neighbors:
                        break  # 无路可走

                    # 归一化概率
                    probs = np.array(probs)
                    probs /= probs.sum()

                    # 轮盘赌选择下一个节点
                    selected_idx = np.random.choice(len(valid_neighbors), p=probs)
                    next_node, dir_idx, move_cost = valid_neighbors[selected_idx]
                    path.append(next_node)
                    visited.add(next_node)
                    current = next_node

                # 如果到达终点，记录路径
                if current == goal:
                    # 计算路径总成本
                    total_cost = 0
                    for i in range(len(path) - 1):
                        total_cost += self.calculate_move_cost(path[i], path[i+1], smoke_grid, traffic_grid,
                                                               smoke_weight, traffic_weight, distance_weight)
                    ant_paths.append(path)
                    ant_costs.append(total_cost)

                    # 更新全局最优
                    if total_cost < best_cost:
                        best_cost = total_cost
                        best_path = path.copy()

            # 信息素蒸发（所有边）
            pheromone *= (1.0 - self.rho)

            # 信息素沉积（基于本次迭代找到的路径）
            for path, cost in zip(ant_paths, ant_costs):
                # 每只蚂蚁释放的信息素量 = Q / cost
                deposit = self.Q / cost
                for i in range(len(path) - 1):
                    current = path[i]
                    next_node = path[i+1]
                    dy = next_node[0] - current[0]
                    dx = next_node[1] - current[1]
                    dir_idx = self.directions.index((dy, dx))
                    pheromone[current[0], current[1], dir_idx] += deposit

            # 可选：早期停止（如果找到的路径足够好）
            if best_cost < 1e-5:
                break

        if best_path is None:
            return []  # 未找到路径

        return best_path

    def find_nearest_exit(self, start_pos, smoke_grid=None, traffic_grid=None):
        """寻找最近的出口（基于蚁群算法的路径成本）"""
        # 找到所有出口位置
        exit_positions = np.argwhere(self.exits_mask == 1)

        if len(exit_positions) == 0:
            # 如果没有出口，使用边界作为目标
            return (0, 0)

        best_exit = None
        min_cost = float('inf')

        for exit_pos in exit_positions:
            exit_pos = tuple(exit_pos)
            # 计算路径
            path = self.ant_colony_search(start_pos, exit_pos, smoke_grid, traffic_grid)
            if path:
                # 计算路径总成本
                path_cost = 0
                for i in range(len(path) - 1):
                    current = path[i]
                    next_pos = path[i + 1]
                    path_cost += self.calculate_move_cost(
                        current, next_pos, smoke_grid, traffic_grid
                    )

                if path_cost < min_cost:
                    min_cost = path_cost
                    best_exit = exit_pos

        return best_exit if best_exit is not None else tuple(exit_positions[0])

    def plan_path_for_agent(self, agent_pos, smoke_grid, traffic_grid,
                            smoke_weight=0.7, traffic_weight=0.2, distance_weight=0.1):
        """为单个人员规划路径"""
        # 寻找最近的出口
        target_exit = self.find_nearest_exit(agent_pos, smoke_grid, traffic_grid)

        # 使用蚁群算法规划路径
        path = self.ant_colony_search(agent_pos, target_exit, smoke_grid, traffic_grid,
                                      smoke_weight, traffic_weight, distance_weight)

        return path, target_exit


class EvacuationSimulationSystem(QMainWindow):
    """综合疏散模拟系统"""

    def __init__(self):
        super().__init__()
        print("正在初始化综合疏散模拟系统...")

        # 固定文件路径
        self.GRID_DATA_DIR = 'evac_output_inline2'
        self.SMOKE_CSV_PATH = 'smoke_temp_humidity.csv'

        # 检查文件是否存在
        print(f"检查网格数据目录: {self.GRID_DATA_DIR}")
        print(f"检查烟雾CSV文件: {self.SMOKE_CSV_PATH}")

        if not os.path.exists(self.GRID_DATA_DIR):
            print(f"警告: 网格数据目录 '{self.GRID_DATA_DIR}' 不存在!")
            try:
                os.makedirs(self.GRID_DATA_DIR, exist_ok=True)
                print(f"已创建目录: {self.GRID_DATA_DIR}")
            except:
                print(f"无法创建目录: {self.GRID_DATA_DIR}")

        # 初始化数据
        self.occupancy_grid = None
        self.exits_mask = None
        self.stairs_mask = None
        self.transform = None
        self.default_smoke_data = None
        self.smoke_grid = None
        self.traffic_grid = None
        self.current_time_step = 0
        self.is_playing = False
        self.simulation_timer = QTimer()
        self.simulation_speed = 200  # ms per time step

        # 烟雾源管理
        self.smoke_sources = []
        self.next_source_id = 0
        self.selected_source_id = None

        # 通行能力区域管理
        self.traffic_areas = []
        self.next_traffic_area_id = 0
        self.selected_traffic_area_id = None

        # 人员管理
        self.agents = []
        self.next_agent_id = 0
        self.selected_agent_id = None
        self.num_agents = 20  # 默认人员数量
        self.agent_spawn_mode = False

        # 路径规划器
        self.path_planner = None

        # 添加新的参数
        self.safety_threshold = 300  # 烟雾安全阈值（ppm）
        self.replan_interval = 5  # 默认重规划间隔
        self.dynamic_planning = True  # 动态规划开关

        # 模拟结果统计
        self.simulation_results = {
            'total_agents': 0,
            'escaped_agents': 0,
            'dead_agents': 0,
            'average_escape_time': 0,
            'average_smoke_exposure': 0,
            'average_path_cost': 0
        }

        # 区域选择相关
        self.area_selection_mode = False
        self.area_selection_points = []
        self.area_selection_type = "smoke"

        # 中心点选择模式
        self.center_selection_mode = False

        # 用于同心圆扩散的数据结构
        self.concentration_history = {}

        # CSV文件缓存
        self.csv_files_cache = {}

        # 轨迹显示控制
        self.show_trajectories = False
        self.show_final_paths = False

        # 初始化UI
        try:
            self.initUI()
            print("UI初始化成功")
        except Exception as e:
            print(f"UI初始化失败: {e}")
            traceback.print_exc()
            raise

        self.setup_colormap()
        self.setup_chinese_font()
        print("颜色映射和字体设置完成")

        # 自动加载数据
        try:
            self.load_data()
            print("数据加载完成")
        except Exception as e:
            print(f"数据加载失败: {e}")
            traceback.print_exc()

    def initUI(self):
        """初始化用户界面"""
        print("正在设置UI...")
        self.setWindowTitle('火灾烟雾扩散与人员疏散路径规划系统')
        self.setGeometry(100, 100, 1800, 1000)

        # 创建中心部件
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QHBoxLayout(central_widget)

        # 左侧控制面板
        control_panel = self.create_control_panel()
        main_layout.addWidget(control_panel)

        # 中间可视化区域
        viz_panel = self.create_visualization_panel()
        main_layout.addWidget(viz_panel, 2)

        # 右侧信息面板
        info_panel = self.create_info_panel()
        main_layout.addWidget(info_panel)

        # 状态栏
        self.statusBar().showMessage('系统初始化完成')
        print("UI设置完成")

    def create_control_panel(self):
        """创建左侧控制面板"""
        print("创建控制面板...")
        panel = QGroupBox("控制面板")
        panel.setMaximumWidth(500)

        # 创建滚动区域
        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)
        scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll_area.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)

        # 创建内容widget
        content_widget = QWidget()
        layout = QVBoxLayout(content_widget)

        # 系统信息
        info_group = QGroupBox("系统信息")
        info_layout = QVBoxLayout()

        self.grid_info_label = QLabel("网格信息: 等待加载...")
        info_layout.addWidget(self.grid_info_label)

        self.csv_info_label = QLabel("烟雾数据: 等待加载...")
        info_layout.addWidget(self.csv_info_label)

        self.sources_info_label = QLabel("烟雾源数量: 0")
        info_layout.addWidget(self.sources_info_label)

        self.traffic_info_label = QLabel("通行区域数量: 0")
        info_layout.addWidget(self.traffic_info_label)

        self.agents_info_label = QLabel("人员数量: 0")
        info_layout.addWidget(self.agents_info_label)

        info_group.setLayout(info_layout)
        layout.addWidget(info_group)

        # 烟雾源管理
        sources_group = QGroupBox("烟雾源管理")
        sources_layout = QVBoxLayout()

        # 烟雾源列表
        self.sources_list = QListWidget()
        self.sources_list.setMaximumHeight(120)
        self.sources_list.itemClicked.connect(self.select_smoke_source)
        sources_layout.addWidget(QLabel("烟雾源列表:"))
        sources_layout.addWidget(self.sources_list)

        # 烟雾源控制按钮
        source_btn_layout = QHBoxLayout()

        self.add_source_btn = QPushButton("➕ 添加")
        self.add_source_btn.clicked.connect(self.add_smoke_source)
        source_btn_layout.addWidget(self.add_source_btn)

        self.remove_source_btn = QPushButton("➖ 删除")
        self.remove_source_btn.clicked.connect(self.remove_smoke_source)
        self.remove_source_btn.setEnabled(False)
        source_btn_layout.addWidget(self.remove_source_btn)

        self.enable_source_btn = QPushButton("✅ 启用/禁用")
        self.enable_source_btn.clicked.connect(self.toggle_source_enabled)
        self.enable_source_btn.setEnabled(False)
        source_btn_layout.addWidget(self.enable_source_btn)

        sources_layout.addLayout(source_btn_layout)

        # 烟雾源设置
        source_setup_group = QGroupBox("当前烟雾源设置")
        source_setup_layout = QVBoxLayout()

        # 坐标输入
        grid_layout = QGridLayout()
        grid_layout.addWidget(QLabel("X坐标 (列):"), 0, 0)
        self.x_spin = QSpinBox()
        self.x_spin.setRange(0, 1000)
        self.x_spin.valueChanged.connect(self.update_selected_source_center)
        grid_layout.addWidget(self.x_spin, 0, 1)

        grid_layout.addWidget(QLabel("Y坐标 (行):"), 1, 0)
        self.y_spin = QSpinBox()
        self.y_spin.setRange(0, 1000)
        self.y_spin.valueChanged.connect(self.update_selected_source_center)
        grid_layout.addWidget(self.y_spin, 1, 1)

        source_setup_layout.addLayout(grid_layout)

        # 随机中心按钮
        self.random_center_btn = QPushButton("随机设置中心点")
        self.random_center_btn.clicked.connect(self.set_random_center)
        self.random_center_btn.setEnabled(False)
        source_setup_layout.addWidget(self.random_center_btn)

        # 在地图上选择中心
        self.select_center_btn = QPushButton("在地图上选择中心")
        self.select_center_btn.clicked.connect(self.enable_center_selection)
        self.select_center_btn.setEnabled(False)
        source_setup_layout.addWidget(self.select_center_btn)

        # CSV文件选择
        csv_layout = QHBoxLayout()
        csv_layout.addWidget(QLabel("烟雾CSV文件:"))
        self.csv_combo = QComboBox()
        self.csv_combo.addItem("使用默认烟雾数据")
        self.csv_combo.currentIndexChanged.connect(self.update_selected_source_csv)
        csv_layout.addWidget(self.csv_combo)
        source_setup_layout.addLayout(csv_layout)

        # 添加CSV文件按钮
        self.add_csv_btn = QPushButton("添加新的CSV文件")
        self.add_csv_btn.clicked.connect(self.add_smoke_csv_file)
        source_setup_layout.addWidget(self.add_csv_btn)

        source_setup_group.setLayout(source_setup_layout)
        sources_layout.addWidget(source_setup_group)

        sources_group.setLayout(sources_layout)
        layout.addWidget(sources_group)

        # 通行能力区域管理
        traffic_group = QGroupBox("通行能力区域管理")
        traffic_layout = QVBoxLayout()

        # 通行区域列表
        self.traffic_list = QListWidget()
        self.traffic_list.setMaximumHeight(120)
        self.traffic_list.itemClicked.connect(self.select_traffic_area)
        traffic_layout.addWidget(QLabel("通行区域列表:"))
        traffic_layout.addWidget(self.traffic_list)

        # 通行区域控制按钮
        traffic_btn_layout = QHBoxLayout()

        self.add_traffic_btn = QPushButton("➕ 添加")
        self.add_traffic_btn.clicked.connect(self.start_area_selection)
        traffic_btn_layout.addWidget(self.add_traffic_btn)

        self.remove_traffic_btn = QPushButton("➖ 删除")
        self.remove_traffic_btn.clicked.connect(self.remove_traffic_area)
        self.remove_traffic_btn.setEnabled(False)
        traffic_btn_layout.addWidget(self.remove_traffic_btn)

        self.enable_traffic_btn = QPushButton("✅ 启用/禁用")
        self.enable_traffic_btn.clicked.connect(self.toggle_traffic_enabled)
        self.enable_traffic_btn.setEnabled(False)
        traffic_btn_layout.addWidget(self.enable_traffic_btn)

        traffic_layout.addLayout(traffic_btn_layout)

        # 通行区域设置
        traffic_setup_group = QGroupBox("当前通行区域设置")
        traffic_setup_layout = QVBoxLayout()

        # 区域名称
        name_layout = QHBoxLayout()
        name_layout.addWidget(QLabel("区域名称:"))
        self.traffic_name_edit = QLineEdit()
        self.traffic_name_edit.textChanged.connect(self.update_traffic_area_name)
        name_layout.addWidget(self.traffic_name_edit)
        traffic_setup_layout.addLayout(name_layout)

        # 通行CSV文件选择
        traffic_csv_layout = QHBoxLayout()
        traffic_csv_layout.addWidget(QLabel("通行CSV文件:"))
        self.traffic_csv_combo = QComboBox()
        self.traffic_csv_combo.addItem("未选择")
        self.traffic_csv_combo.currentIndexChanged.connect(self.update_selected_traffic_csv)
        traffic_csv_layout.addWidget(self.traffic_csv_combo)
        traffic_setup_layout.addLayout(traffic_csv_layout)

        # 添加通行CSV文件按钮
        self.add_traffic_csv_btn = QPushButton("添加通行CSV文件")
        self.add_traffic_csv_btn.clicked.connect(self.add_traffic_csv_file)
        traffic_setup_layout.addWidget(self.add_traffic_csv_btn)

        # 区域信息
        self.traffic_info_text = QLabel("区域信息: 未选择区域")
        self.traffic_info_text.setWordWrap(True)
        traffic_setup_layout.addWidget(self.traffic_info_text)

        # 矩形选择按钮
        self.rect_selection_btn = QPushButton("矩形选择模式")
        self.rect_selection_btn.clicked.connect(self.enable_rect_selection)
        traffic_setup_layout.addWidget(self.rect_selection_btn)

        traffic_setup_group.setLayout(traffic_setup_layout)
        traffic_layout.addWidget(traffic_setup_group)

        traffic_group.setLayout(traffic_layout)
        layout.addWidget(traffic_group)

        # 人员管理
        agents_group = QGroupBox("人员管理")
        agents_layout = QVBoxLayout()

        # 人员数量设置
        num_layout = QHBoxLayout()
        num_layout.addWidget(QLabel("人员数量:"))
        self.agent_num_spin = QSpinBox()
        self.agent_num_spin.setRange(1, 100)
        self.agent_num_spin.setValue(20)
        self.agent_num_spin.valueChanged.connect(self.update_agent_number)
        num_layout.addWidget(self.agent_num_spin)
        agents_layout.addLayout(num_layout)

        # 人员控制按钮
        agent_btn_layout = QHBoxLayout()

        self.add_agents_btn = QPushButton("➕ 生成人员")
        self.add_agents_btn.clicked.connect(self.generate_agents)
        agent_btn_layout.addWidget(self.add_agents_btn)

        self.clear_agents_btn = QPushButton("🗑️ 清空人员")
        self.clear_agents_btn.clicked.connect(self.clear_agents)
        agent_btn_layout.addWidget(self.clear_agents_btn)

        self.manual_placement_btn = QPushButton("📍 手动放置")
        self.manual_placement_btn.clicked.connect(self.toggle_manual_placement)
        agent_btn_layout.addWidget(self.manual_placement_btn)

        agents_layout.addLayout(agent_btn_layout)

        # 人员列表
        self.agents_list = QListWidget()
        self.agents_list.setMaximumHeight(120)
        self.agents_list.itemClicked.connect(self.select_agent)
        agents_layout.addWidget(QLabel("人员列表:"))
        agents_layout.addWidget(self.agents_list)

        agents_group.setLayout(agents_layout)
        layout.addWidget(agents_group)

        # 路径规划设置
        path_group = QGroupBox("路径规划设置")
        path_layout = QVBoxLayout()

        # 权重设置
        weight_layout = QGridLayout()

        weight_layout.addWidget(QLabel("烟雾权重:"), 0, 0)
        self.smoke_weight_slider = QSlider(Qt.Horizontal)
        self.smoke_weight_slider.setRange(0, 100)
        self.smoke_weight_slider.setValue(40)
        self.smoke_weight_slider.valueChanged.connect(self.update_path_weights)
        weight_layout.addWidget(self.smoke_weight_slider, 0, 1)
        self.smoke_weight_label = QLabel("0.70")
        weight_layout.addWidget(self.smoke_weight_label, 0, 2)

        weight_layout.addWidget(QLabel("通行权重:"), 1, 0)
        self.traffic_weight_slider = QSlider(Qt.Horizontal)
        self.traffic_weight_slider.setRange(0, 100)
        self.traffic_weight_slider.setValue(40)
        self.traffic_weight_slider.valueChanged.connect(self.update_path_weights)
        weight_layout.addWidget(self.traffic_weight_slider, 1, 1)
        self.traffic_weight_label = QLabel("0.20")
        weight_layout.addWidget(self.traffic_weight_label, 1, 2)

        weight_layout.addWidget(QLabel("距离权重:"), 2, 0)
        self.distance_weight_slider = QSlider(Qt.Horizontal)
        self.distance_weight_slider.setRange(0, 100)
        self.distance_weight_slider.setValue(20)
        self.distance_weight_slider.valueChanged.connect(self.update_path_weights)
        weight_layout.addWidget(self.distance_weight_slider, 2, 1)
        self.distance_weight_label = QLabel("0.10")
        weight_layout.addWidget(self.distance_weight_label, 2, 2)

        path_layout.addLayout(weight_layout)

        # 安全阈值设置
        threshold_layout = QHBoxLayout()
        threshold_layout.addWidget(QLabel("安全阈值:"))
        self.safety_threshold_slider = QSlider(Qt.Horizontal)
        self.safety_threshold_slider.setRange(100, 1000)
        self.safety_threshold_slider.setValue(300)
        self.safety_threshold_slider.valueChanged.connect(self.update_safety_threshold)
        threshold_layout.addWidget(self.safety_threshold_slider)
        self.safety_threshold_label = QLabel("300 ppm")
        threshold_layout.addWidget(self.safety_threshold_label)
        path_layout.addLayout(threshold_layout)

        # 重规划间隔设置
        replan_layout = QHBoxLayout()
        replan_layout.addWidget(QLabel("重规划间隔:"))
        self.replan_interval_slider = QSlider(Qt.Horizontal)
        self.replan_interval_slider.setRange(1, 20)
        self.replan_interval_slider.setValue(5)
        self.replan_interval_slider.valueChanged.connect(self.update_replan_interval)
        replan_layout.addWidget(self.replan_interval_slider)
        self.replan_interval_label = QLabel("5步")
        replan_layout.addWidget(self.replan_interval_label)
        path_layout.addLayout(replan_layout)

        # 路径规划按钮
        path_btn_layout = QHBoxLayout()

        self.plan_paths_btn = QPushButton("🗺️ 规划路径")
        self.plan_paths_btn.clicked.connect(self.plan_all_paths)
        path_btn_layout.addWidget(self.plan_paths_btn)

        self.clear_paths_btn = QPushButton("🧹 清除路径")
        self.clear_paths_btn.clicked.connect(self.clear_all_paths)
        path_btn_layout.addWidget(self.clear_paths_btn)

        path_layout.addLayout(path_btn_layout)

        # 动态规划选项
        self.replan_checkbox = QCheckBox("启用动态重规划")
        self.replan_checkbox.setChecked(True)
        self.replan_checkbox.stateChanged.connect(self.toggle_dynamic_planning)
        path_layout.addWidget(self.replan_checkbox)

        # 轨迹显示选项
        self.show_trajectory_checkbox = QCheckBox("显示人员轨迹")
        self.show_trajectory_checkbox.setChecked(False)
        self.show_trajectory_checkbox.stateChanged.connect(self.toggle_trajectory_display)
        path_layout.addWidget(self.show_trajectory_checkbox)

        # 最终路径显示选项
        self.show_final_paths_checkbox = QCheckBox("显示最终疏散路径")
        self.show_final_paths_checkbox.setChecked(False)
        self.show_final_paths_checkbox.stateChanged.connect(self.toggle_final_paths_display)
        path_layout.addWidget(self.show_final_paths_checkbox)

        path_group.setLayout(path_layout)
        layout.addWidget(path_group)

        # 模拟控制
        sim_group = QGroupBox("模拟控制")
        sim_layout = QVBoxLayout()

        # 控制按钮
        btn_layout = QHBoxLayout()
        self.play_btn = QPushButton("▶ 开始模拟")
        self.play_btn.clicked.connect(self.toggle_simulation)
        self.play_btn.setEnabled(False)
        btn_layout.addWidget(self.play_btn)

        self.pause_btn = QPushButton("⏸ 暂停")
        self.pause_btn.clicked.connect(self.pause_simulation)
        self.pause_btn.setEnabled(False)
        btn_layout.addWidget(self.pause_btn)

        self.reset_btn = QPushButton("↺ 重置")
        self.reset_btn.clicked.connect(self.reset_simulation)
        self.reset_btn.setEnabled(False)
        btn_layout.addWidget(self.reset_btn)

        sim_layout.addLayout(btn_layout)

        # 速度控制
        speed_layout = QHBoxLayout()
        speed_layout.addWidget(QLabel("速度:"))
        self.speed_slider = QSlider(Qt.Horizontal)
        self.speed_slider.setRange(10, 1000)
        self.speed_slider.setValue(200)
        self.speed_slider.valueChanged.connect(self.update_simulation_speed)
        speed_layout.addWidget(self.speed_slider)
        sim_layout.addLayout(speed_layout)

        # 时间步控制
        time_layout = QHBoxLayout()
        time_layout.addWidget(QLabel("时间步:"))
        self.time_slider = QSlider(Qt.Horizontal)
        self.time_slider.setRange(0, 100)
        self.time_slider.valueChanged.connect(self.go_to_timestep)
        time_layout.addWidget(self.time_slider)
        sim_layout.addLayout(time_layout)

        # 时间信息
        self.time_label = QLabel("时间步: 0/0")
        sim_layout.addWidget(self.time_label)

        self.timestamp_label = QLabel("时间: N/A")
        sim_layout.addWidget(self.timestamp_label)

        sim_group.setLayout(sim_layout)
        layout.addWidget(sim_group)

        # 烟雾参数
        smoke_group = QGroupBox("烟雾参数")
        smoke_layout = QVBoxLayout()

        self.max_concentration_label = QLabel("最大浓度: N/A")
        smoke_layout.addWidget(self.max_concentration_label)

        self.current_concentration_label = QLabel("当前浓度: N/A")
        smoke_layout.addWidget(self.current_concentration_label)

        smoke_group.setLayout(smoke_layout)
        layout.addWidget(smoke_group)

        # 扩散控制参数
        diffusion_group = QGroupBox("扩散参数")
        diffusion_layout = QVBoxLayout()

        # 扩散速度
        speed_layout = QHBoxLayout()
        speed_layout.addWidget(QLabel("扩散速度:"))
        self.diffusion_speed_slider = QSlider(Qt.Horizontal)
        self.diffusion_speed_slider.setRange(1, 10)
        self.diffusion_speed_slider.setValue(1)
        self.diffusion_speed_slider.valueChanged.connect(self.update_diffusion_speed)
        speed_layout.addWidget(self.diffusion_speed_slider)
        self.diffusion_speed_label = QLabel("1层/步")
        speed_layout.addWidget(self.diffusion_speed_label)
        diffusion_layout.addLayout(speed_layout)

        # 扩散间隔
        interval_layout = QHBoxLayout()
        interval_layout.addWidget(QLabel("扩散间隔:"))
        self.diffusion_interval_slider = QSlider(Qt.Horizontal)
        self.diffusion_interval_slider.setRange(1, 50)
        self.diffusion_interval_slider.setValue(1)
        self.diffusion_interval_slider.valueChanged.connect(self.update_diffusion_interval)
        interval_layout.addWidget(self.diffusion_interval_slider)
        self.diffusion_interval_label = QLabel("1步/次")
        interval_layout.addWidget(self.diffusion_interval_label)
        diffusion_layout.addLayout(interval_layout)

        diffusion_group.setLayout(diffusion_layout)
        layout.addWidget(diffusion_group)

        layout.addStretch()

        # 设置内容widget到滚动区域
        scroll_area.setWidget(content_widget)

        # 设置面板布局（只包含滚动区域）
        panel_layout = QVBoxLayout(panel)
        panel_layout.addWidget(scroll_area)

        print("控制面板创建完成")
        return panel

    def create_visualization_panel(self):
        """创建中间可视化面板"""
        print("创建可视化面板...")
        panel = QWidget()
        layout = QVBoxLayout(panel)

        # Matplotlib图表
        self.figure = Figure(figsize=(14, 10), dpi=100)
        self.canvas = FigureCanvas(self.figure)
        self.ax = self.figure.add_subplot(111)

        # 连接matplotlib事件
        self.canvas.mpl_connect('button_press_event', self.on_canvas_click)
        self.canvas.mpl_connect('motion_notify_event', self.on_canvas_motion)
        self.canvas.mpl_connect('button_release_event', self.on_canvas_release)

        layout.addWidget(self.canvas)

        # 图例面板
        legend_panel = self.create_legend_panel()
        layout.addWidget(legend_panel)

        print("可视化面板创建完成")
        return panel

    def create_info_panel(self):
        """创建右侧信息面板"""
        print("创建信息面板...")
        panel = QGroupBox("模拟信息与结果")
        panel.setMaximumWidth(400)
        layout = QVBoxLayout()

        # 实时统计
        stats_group = QGroupBox("实时统计")
        stats_layout = QVBoxLayout()

        self.total_agents_label = QLabel("总人数: 0")
        stats_layout.addWidget(self.total_agents_label)

        self.escaped_agents_label = QLabel("已逃生: 0")
        stats_layout.addWidget(self.escaped_agents_label)

        self.dead_agents_label = QLabel("伤亡人数: 0")
        stats_layout.addWidget(self.dead_agents_label)

        self.avg_escape_time_label = QLabel("平均逃生时间: N/A")
        stats_layout.addWidget(self.avg_escape_time_label)

        self.avg_smoke_exposure_label = QLabel("平均烟雾暴露: N/A")
        stats_layout.addWidget(self.avg_smoke_exposure_label)

        self.avg_path_cost_label = QLabel("平均路径成本: N/A")
        stats_layout.addWidget(self.avg_path_cost_label)

        stats_group.setLayout(stats_layout)
        layout.addWidget(stats_group)

        # 人员详细信息
        agent_group = QGroupBox("人员详细信息")
        agent_layout = QVBoxLayout()

        self.agent_detail_table = QTableWidget()
        self.agent_detail_table.setColumnCount(6)
        self.agent_detail_table.setHorizontalHeaderLabels(["ID", "状态", "位置", "烟雾暴露", "路径成本", "逃生时间"])
        self.agent_detail_table.horizontalHeader().setStretchLastSection(True)
        agent_layout.addWidget(self.agent_detail_table)

        agent_group.setLayout(agent_layout)
        layout.addWidget(agent_group)

        # 路径规划信息
        path_group = QGroupBox("路径规划信息")
        path_layout = QVBoxLayout()

        self.path_info_text = QTextEdit()
        self.path_info_text.setReadOnly(True)
        self.path_info_text.setMaximumHeight(150)
        path_layout.addWidget(self.path_info_text)

        path_group.setLayout(path_layout)
        layout.addWidget(path_group)

        # 模拟日志
        log_group = QGroupBox("模拟日志")
        log_layout = QVBoxLayout()

        self.log_text = QTextEdit()
        self.log_text.setReadOnly(True)
        self.log_text.setMaximumHeight(200)
        log_layout.addWidget(self.log_text)

        log_group.setLayout(log_layout)
        layout.addWidget(log_group)

        # 导出按钮
        export_layout = QHBoxLayout()
        self.export_results_btn = QPushButton("📊 导出结果")
        self.export_results_btn.clicked.connect(self.export_simulation_results)
        export_layout.addWidget(self.export_results_btn)

        self.export_paths_btn = QPushButton("🗺️ 导出路径")
        self.export_paths_btn.clicked.connect(self.export_paths_data)
        export_layout.addWidget(self.export_paths_btn)

        # 新增轨迹导出按钮
        self.export_trajectories_btn = QPushButton("📍 导出轨迹")
        self.export_trajectories_btn.clicked.connect(self.export_trajectories_data)
        export_layout.addWidget(self.export_trajectories_btn)

        layout.addLayout(export_layout)

        layout.addStretch()
        panel.setLayout(layout)

        print("信息面板创建完成")
        return panel

    def create_legend_panel(self):
        """创建图例面板"""
        panel = QGroupBox("图例")
        layout = QVBoxLayout()

        # 网格类型图例
        grid_legend = QWidget()
        grid_layout = QHBoxLayout(grid_legend)

        # 障碍物（黑色）
        obstacle_label = QLabel("■ 障碍物")
        obstacle_label.setStyleSheet("color: rgb(165, 42, 42); font-weight: bold;")
        grid_layout.addWidget(obstacle_label)

        # 出口（绿色）
        exit_label = QLabel("■ 出口")
        exit_label.setStyleSheet("color: rgb(0, 255, 255); font-weight: bold;")
        grid_layout.addWidget(exit_label)

        # 楼梯（蓝色）
        stair_label = QLabel("■ 楼梯")
        stair_label.setStyleSheet("color: blue; font-weight: bold;")
        grid_layout.addWidget(stair_label)

        grid_layout.addStretch()
        layout.addWidget(grid_legend)

        # 人员状态图例
        agent_legend = QWidget()
        agent_layout = QHBoxLayout(agent_legend)

        # 未逃生（红色）
        active_label = QLabel("● 未逃生")
        active_label.setStyleSheet("color: red; font-weight: bold;")
        agent_layout.addWidget(active_label)

        # 已逃生（绿色）
        escaped_label = QLabel("● 已逃生")
        escaped_label.setStyleSheet("color: green; font-weight: bold;")
        agent_layout.addWidget(escaped_label)

        # 伤亡（黑色）
        dead_label = QLabel("● 伤亡")
        dead_label.setStyleSheet("color: black; font-weight: bold;")
        agent_layout.addWidget(dead_label)

        agent_layout.addStretch()
        layout.addWidget(agent_legend)

        # 烟雾浓度图例
        smoke_legend = QWidget()
        smoke_layout = QVBoxLayout(smoke_legend)

        # 创建渐变色条
        color_bar_widget = QWidget()
        color_bar_widget.setFixedHeight(20)

        # 重写paintEvent来绘制渐变色条
        def paint_color_bar(event):
            painter = QPainter(color_bar_widget)
            width = color_bar_widget.width()
            height = color_bar_widget.height()

            for i in range(width):
                t = i / width
                # 使用烟雾颜色映射
                color = self.smoke_cmap(t)
                r, g, b = int(color[0] * 255), int(color[1] * 255), int(color[2] * 255)
                painter.setPen(QColor(r, g, b))
                painter.setBrush(QColor(r, g, b))
                painter.drawRect(i, 0, 1, height)

            painter.setPen(Qt.black)
            painter.setFont(QFont("Arial", 8))
            painter.drawText(5, 15, "低浓度")
            painter.drawText(width - 50, 15, "高浓度")

        color_bar_widget.paintEvent = paint_color_bar
        smoke_layout.addWidget(color_bar_widget)

        # 浓度数值
        value_layout = QHBoxLayout()
        value_layout.addWidget(QLabel("0 ppm"))
        value_layout.addStretch()
        self.max_smoke_label = QLabel("0 ppm")
        value_layout.addWidget(self.max_smoke_label)
        smoke_layout.addLayout(value_layout)

        layout.addWidget(smoke_legend)

        # 通行能力图例
        traffic_legend = QWidget()
        traffic_layout = QVBoxLayout(traffic_legend)
        traffic_layout.addWidget(QLabel("通行能力等级:"))

        # 创建通行能力颜色图例
        traffic_color_widget = QWidget()
        traffic_color_layout = QHBoxLayout(traffic_color_widget)

        # 0: 不拥堵 - 绿色
        traffic_color_0 = QLabel("■")
        traffic_color_0.setStyleSheet("color: rgb(0, 255, 0); font-weight: bold;")
        traffic_color_layout.addWidget(traffic_color_0)
        traffic_color_layout.addWidget(QLabel("不拥堵"))

        # 1: 轻度拥堵 - 黄色
        traffic_color_1 = QLabel("■")
        traffic_color_1.setStyleSheet("color: rgb(255, 255, 0); font-weight: bold;")
        traffic_color_layout.addWidget(traffic_color_1)
        traffic_color_layout.addWidget(QLabel("轻度拥堵"))

        # 2: 较为拥挤 - 橙色
        traffic_color_2 = QLabel("■")
        traffic_color_2.setStyleSheet("color: rgb(255, 165, 0); font-weight: bold;")
        traffic_color_layout.addWidget(traffic_color_2)
        traffic_color_layout.addWidget(QLabel("较为拥挤"))

        # 3: 重度拥堵 - 红色
        traffic_color_3 = QLabel("■")
        traffic_color_3.setStyleSheet("color: rgb(255, 0, 0); font-weight: bold;")
        traffic_color_layout.addWidget(traffic_color_3)
        traffic_color_layout.addWidget(QLabel("重度拥堵"))

        traffic_color_layout.addStretch()
        traffic_layout.addWidget(traffic_color_widget)
        layout.addWidget(traffic_legend)

        panel.setLayout(layout)
        return panel

    def setup_colormap(self):
        """设置颜色映射"""
        # 烟雾颜色映射
        colors = [
            (0.9, 0.9, 0.9),  # 浅灰色（低浓度）
            (0.8, 0.8, 0.8),  # 灰色
            (0.7, 0.7, 0.7),  # 中灰色
            (0.6, 0.6, 0.6),  # 灰色
            (0.5, 0.5, 0.5),  # 深灰色
            (0.4, 0.4, 0.4),  # 深灰色
            (0.3, 0.3, 0.3),  # 深灰色
            (0.2, 0.2, 0.2),  # 接近黑色
            (0.1, 0.1, 0.1),  # 接近黑色
            (0.0, 0.0, 0.0),  # 纯黑色（高浓度）
        ]
        self.smoke_cmap = LinearSegmentedColormap.from_list('smoke_red', colors, N=256)

        # 通行能力颜色映射
        self.traffic_cmap = LinearSegmentedColormap.from_list(
            'traffic_levels',
            [(0, 1, 0),  # 绿色 - 不拥堵
             (1, 1, 0),  # 黄色 - 轻度拥堵
             (1, 0.65, 0),  # 橙色 - 较为拥挤
             (1, 0, 0)],  # 红色 - 重度拥堵
            N=4
        )

        # 人员颜色映射
        self.agent_cmap = LinearSegmentedColormap.from_list(
            'agent_status',
            [(1, 0, 0),  # 红色 - 未逃生
             (0, 1, 0),  # 绿色 - 已逃生
             (0, 0, 0)],  # 黑色 - 伤亡
            N=3
        )

    def setup_chinese_font(self):
        """设置中文字体"""
        try:
            import platform
            system = platform.system()

            if system == 'Windows':
                font_name = 'Microsoft YaHei'
            elif system == 'Darwin':
                font_name = 'Arial Unicode MS'
            elif system == 'Linux':
                font_name = 'DejaVu Sans'
            else:
                font_name = 'SimHei'

            plt.rcParams['font.sans-serif'] = [font_name]
            plt.rcParams['axes.unicode_minus'] = False
            plt.rcParams['font.size'] = 10
            print(f"已设置中文字体: {font_name} (系统: {system})")

        except Exception as e:
            print(f"字体设置失败: {e}")
            plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
            plt.rcParams['axes.unicode_minus'] = False

    def load_data(self):
        """加载所有必要的数据"""
        print("开始加载数据...")
        try:
            # 加载网格数据
            self.load_grid_data()

            # 加载烟雾数据
            self.default_smoke_data = self.load_smoke_csv()

            if self.default_smoke_data is not None:
                # 更新UI信息
                max_concentration = self.default_smoke_data['Smoke(ppm)'].max()
                self.max_concentration_label.setText(f"最大浓度: {max_concentration:.1f} ppm")
                self.max_smoke_label.setText(f"{max_concentration:.0f} ppm")

                # 设置时间滑块范围
                self.time_slider.setRange(0, len(self.default_smoke_data) - 1)

                self.csv_info_label.setText(f"烟雾数据: {len(self.default_smoke_data)} 个时间步")
                print(f"烟雾数据加载成功: {len(self.default_smoke_data)} 个时间步")
            else:
                print("警告：烟雾数据加载失败")

            # 初始化路径规划器
            self.path_planner = PathPlanner(self.occupancy_grid, self.exits_mask, self.stairs_mask)

            # 初始化烟雾网格和通行能力网格
            self.smoke_grid = np.zeros_like(self.occupancy_grid, dtype=float)
            self.traffic_grid = np.full_like(self.occupancy_grid, -1, dtype=int)
            self.concentration_history = {}

            # 添加一个默认烟雾源
            self.add_default_source()

            # 生成默认人员
            self.generate_agents()

            # 更新UI状态
            self.play_btn.setEnabled(True)
            self.pause_btn.setEnabled(True)
            self.reset_btn.setEnabled(True)

            # 可视化初始网格
            self.visualize_grid()

            # 更新路径规划信息
            self.update_path_info()

            self.statusBar().showMessage('数据加载完成')
            print("数据加载成功")

        except Exception as e:
            error_msg = f"数据加载失败: {str(e)}"
            print(error_msg)
            traceback.print_exc()
            self.statusBar().showMessage(error_msg)
            QMessageBox.critical(self, "加载错误", error_msg)

    def load_grid_data(self):
        """加载网格数据"""
        print("加载网格数据...")

        # 检查文件是否存在
        occ_file = os.path.join(self.GRID_DATA_DIR, 'occupancy_grid.npy')
        if not os.path.exists(occ_file):
            raise FileNotFoundError(f"未找到文件: {occ_file}")

        print(f"加载占用网格: {occ_file}")
        self.occupancy_grid = np.load(occ_file)
        print(f"占用网格形状: {self.occupancy_grid.shape}")

        # 尝试加载出口掩码
        exits_file = os.path.join(self.GRID_DATA_DIR, 'exits_mask.npy')
        if os.path.exists(exits_file):
            print(f"加载出口掩码: {exits_file}")
            self.exits_mask = np.load(exits_file)
        else:
            print("未找到出口掩码文件，使用空掩码")
            self.exits_mask = np.zeros_like(self.occupancy_grid)

        # 尝试加载楼梯掩码
        stairs_file = os.path.join(self.GRID_DATA_DIR, 'stairs_mask.npy')
        if os.path.exists(stairs_file):
            print(f"加载楼梯掩码: {stairs_file}")
            self.stairs_mask = np.load(stairs_file)
        else:
            print("未找到楼梯掩码文件，使用空掩码")
            self.stairs_mask = np.zeros_like(self.occupancy_grid)

        # 尝试加载变换信息
        transform_file = os.path.join(self.GRID_DATA_DIR, 'transform.json')
        if os.path.exists(transform_file):
            print(f"加载变换信息: {transform_file}")
            with open(transform_file, 'r') as f:
                self.transform = json.load(f)
        else:
            print("未找到变换信息文件")
            self.transform = None

        # 更新UI信息
        height, width = self.occupancy_grid.shape
        self.grid_info_label.setText(f"网格尺寸: {width}×{height}")

    def load_smoke_csv(self, csv_path=None):
        """加载烟雾浓度CSV数据"""
        print("加载烟雾CSV数据...")

        if csv_path is None:
            csv_path = self.SMOKE_CSV_PATH

        if not os.path.exists(csv_path):
            # 如果没有CSV文件，创建示例数据
            print("未找到烟雾CSV文件，创建示例数据...")
            smoke_data = self.create_sample_smoke_data(csv_path)
            return smoke_data

        print(f"加载烟雾CSV文件: {csv_path}")
        smoke_data = pd.read_csv(csv_path)

        # 确保有Smoke(ppm)列
        if 'Smoke(ppm)' not in smoke_data.columns:
            raise ValueError(f"CSV文件必须包含'Smoke(ppm)'列: {csv_path}")

        # 添加时间步列
        smoke_data['Timestep'] = range(len(smoke_data))

        # 缓存CSV数据
        self.csv_files_cache[csv_path] = smoke_data

        return smoke_data

    def create_sample_smoke_data(self, csv_path):
        """创建示例烟雾数据"""
        print(f"创建示例烟雾数据: {csv_path}...")

        # 创建递增的烟雾浓度数据
        timesteps = 100
        base_concentration = 0
        concentrations = []

        for i in range(timesteps):
            if i < 20:
                concentration = base_concentration + i * 5  # 快速上升
            elif i < 50:
                concentration = 100 + (i - 20) * 3  # 缓慢上升
            elif i < 80:
                concentration = 190 + (i - 50) * 2  # 更缓慢上升
            else:
                concentration = 250 - (i - 80) * 2  # 缓慢下降

            concentrations.append(concentration)

        smoke_data = pd.DataFrame({
            'Timestamp': [f'0:{i // 60:02d}:{i % 60:02d}' for i in range(timesteps)],
            'Smoke(ppm)': concentrations,
            'Timestep': range(timesteps)
        })

        # 保存示例数据
        smoke_data.to_csv(csv_path, index=False)

        max_concentration = max(concentrations)
        print(f"示例数据创建完成: {csv_path}, 最大浓度: {max_concentration}")

        return smoke_data

    def add_default_source(self):
        """添加默认烟雾源"""
        if self.occupancy_grid is None:
            return

        height, width = self.occupancy_grid.shape

        # 寻找可用的中心点（不在障碍物上）
        center_x = width // 2
        center_y = height // 2

        # 如果中心点是障碍物，寻找最近的可用点
        if self.occupancy_grid[center_y, center_x] == 1:
            # 在周围寻找可用点
            for radius in range(1, min(center_x, center_y)):
                for dy in range(-radius, radius + 1):
                    for dx in range(-radius, radius + 1):
                        ny, nx = center_y + dy, center_x + dx
                        if (0 <= ny < height and 0 <= nx < width and
                                self.occupancy_grid[ny, nx] == 0):
                            center_y, center_x = ny, nx
                            break
                    else:
                        continue
                    break
                else:
                    continue
                break

        # 创建烟雾源
        smoke_source = SmokeSource(
            id=self.next_source_id,
            center_y=center_y,
            center_x=center_x,
            smoke_data=self.default_smoke_data,
            csv_path=self.SMOKE_CSV_PATH
        )

        # 初始化烟雾源的网格
        smoke_source.smoke_grid = np.zeros_like(self.occupancy_grid, dtype=float)
        smoke_source.smoke_front = np.full_like(self.occupancy_grid, -1, dtype=int)

        # 添加到列表
        self.smoke_sources.append(smoke_source)
        self.next_source_id += 1

        # 更新UI
        self.update_sources_list()

        # 选择这个烟雾源
        self.select_smoke_source_by_id(smoke_source.id)

        print(f"添加默认烟雾源: ({center_x}, {center_y})")

    def add_smoke_source(self):
        """添加新的烟雾源"""
        if self.occupancy_grid is None:
            QMessageBox.warning(self, "警告", "请先加载网格数据")
            return

        height, width = self.occupancy_grid.shape

        # 找到所有非障碍物位置
        free_cells = np.argwhere(self.occupancy_grid == 0)

        if len(free_cells) == 0:
            QMessageBox.warning(self, "警告", "没有可用的非障碍物网格")
            return

        # 随机选择一个
        center_y, center_x = free_cells[np.random.choice(len(free_cells))]

        # 创建烟雾源
        smoke_source = SmokeSource(
            id=self.next_source_id,
            center_y=center_y,
            center_x=center_x,
            smoke_data=self.default_smoke_data,
            csv_path=self.SMOKE_CSV_PATH
        )

        # 初始化烟雾源的网格
        smoke_source.smoke_grid = np.zeros_like(self.occupancy_grid, dtype=float)
        smoke_source.smoke_front = np.full_like(self.occupancy_grid, -1, dtype=int)

        # 添加到列表
        self.smoke_sources.append(smoke_source)
        self.next_source_id += 1

        # 更新UI
        self.update_sources_list()

        # 选择这个烟雾源
        self.select_smoke_source_by_id(smoke_source.id)

        # 可视化更新
        self.visualize_grid()

        self.statusBar().showMessage(f'添加烟雾源 {smoke_source.id} 在 ({center_x}, {center_y})')

    def recalculate_total_smoke_grid(self):
        """重新计算总烟雾网格"""
        if self.occupancy_grid is None:
            return

        # 重置总烟雾网格
        self.smoke_grid = np.zeros_like(self.occupancy_grid, dtype=float)

        # 叠加所有启用状态的烟雾源，使用最大值
        for source in self.smoke_sources:
            if source.enabled and source.smoke_grid is not None:
                self.smoke_grid = np.maximum(self.smoke_grid, source.smoke_grid)

    def remove_smoke_source(self):
        """删除选中的烟雾源"""
        if self.selected_source_id is None:
            return

        # 找到选中的烟雾源
        source_index = -1
        removed_source = None
        for i, source in enumerate(self.smoke_sources):
            if source.id == self.selected_source_id:
                source_index = i
                removed_source = source
                break

        if source_index == -1:
            return

        # 删除烟雾源
        self.smoke_sources.pop(source_index)

        # 重新计算总烟雾网格
        self.recalculate_total_smoke_grid()

        # 如果这是最后一个烟雾源，重置选中状态
        if not self.smoke_sources:
            self.selected_source_id = None
            self.remove_source_btn.setEnabled(False)
        else:
            # 选择另一个烟雾源
            self.select_smoke_source_by_id(self.smoke_sources[0].id)

        # 更新UI
        self.update_sources_list()

        # 更新可视化
        self.visualize_grid()

        self.statusBar().showMessage(f'删除烟雾源 {removed_source.id}')

    def update_sources_list(self):
        """更新烟雾源列表显示"""
        self.sources_list.clear()

        for source in self.smoke_sources:
            status = "✅" if source.enabled else "❌"
            csv_name = os.path.basename(source.csv_path) if source.csv_path else "默认数据"
            item_text = f"{status} {source.name} ({source.center[1]}, {source.center[0]}) - {csv_name}"
            item = QListWidgetItem(item_text)

            # 设置颜色
            r, g, b = source.get_color_rgb()
            item.setForeground(QColor(r, g, b))

            # 如果是选中的烟雾源，加粗显示
            if source.id == self.selected_source_id:
                font = item.font()
                font.setBold(True)
                item.setFont(font)

            self.sources_list.addItem(item)

        # 更新烟雾源数量显示
        self.sources_info_label.setText(f"烟雾源数量: {len(self.smoke_sources)}")

    def select_smoke_source(self, item):
        """选择烟雾源"""
        index = self.sources_list.row(item)

        if 0 <= index < len(self.smoke_sources):
            source = self.smoke_sources[index]
            self.select_smoke_source_by_id(source.id)

    def select_smoke_source_by_id(self, source_id):
        """通过ID选择烟雾源"""
        self.selected_source_id = source_id

        # 找到选中的烟雾源
        selected_source = None
        for source in self.smoke_sources:
            if source.id == source_id:
                selected_source = source
                break

        if selected_source is None:
            return

        # 更新UI控件
        self.x_spin.setValue(selected_source.center[1])
        self.y_spin.setValue(selected_source.center[0])

        # 更新CSV文件选择
        self.csv_combo.clear()
        self.csv_combo.addItem("使用默认烟雾数据")

        # 添加所有可用的CSV文件
        csv_files = []
        for source in self.smoke_sources:
            if source.csv_path and source.csv_path not in csv_files:
                csv_files.append(source.csv_path)

        for csv_file in csv_files:
            csv_name = os.path.basename(csv_file)
            self.csv_combo.addItem(csv_name)

            # 如果这是当前选中的烟雾源的CSV文件，选中它
            if selected_source.csv_path == csv_file:
                self.csv_combo.setCurrentText(csv_name)

        # 启用相关控件
        self.remove_source_btn.setEnabled(True)
        self.random_center_btn.setEnabled(True)
        self.x_spin.setEnabled(True)
        self.y_spin.setEnabled(True)
        self.csv_combo.setEnabled(True)
        self.add_csv_btn.setEnabled(True)

        # 更新列表显示（重新加载以更新选中状态）
        self.update_sources_list()

    def toggle_source_enabled(self):
        """切换选中烟雾源的启用状态"""
        if self.selected_source_id is None:
            return

        for source in self.smoke_sources:
            if source.id == self.selected_source_id:
                source.enabled = not source.enabled
                break

        # 更新UI
        self.update_sources_list()

        # 重新计算总烟雾网格
        self.recalculate_total_smoke_grid()

        # 更新可视化
        self.visualize_grid()

        self.statusBar().showMessage(f"烟雾源 {self.selected_source_id} {'已启用' if source.enabled else '已禁用'}")

    def toggle_traffic_enabled(self):
        """切换选中通行区域的启用状态"""
        if self.selected_traffic_area_id is None:
            return

        for area in self.traffic_areas:
            if area.id == self.selected_traffic_area_id:
                area.enabled = not area.enabled
                break

        # 更新UI
        self.update_traffic_list()

        # 重新计算总通行能力网格
        self.recalculate_total_traffic_grid()

        # 更新可视化
        self.visualize_grid()

        self.statusBar().showMessage(
            f"通行区域 {self.selected_traffic_area_id} {'已启用' if area.enabled else '已禁用'}")

    def update_selected_source_center(self):
        """更新选中烟雾源的中心坐标"""
        if self.selected_source_id is None:
            return

        new_x = self.x_spin.value()
        new_y = self.y_spin.value()

        # 检查坐标是否有效
        if (0 <= new_y < self.occupancy_grid.shape[0] and
                0 <= new_x < self.occupancy_grid.shape[1] and
                self.occupancy_grid[new_y, new_x] == 0):

            for source in self.smoke_sources:
                if source.id == self.selected_source_id:
                    source.center = (new_y, new_x)
                    break

            # 更新UI
            self.update_sources_list()
            self.visualize_grid()

            self.statusBar().showMessage(f"更新烟雾源中心为 ({new_x}, {new_y})")
        else:
            QMessageBox.warning(self, "警告", "坐标无效或位于障碍物上")

    def set_random_center(self):
        """随机设置选中烟雾源的中心点"""
        if self.selected_source_id is None or self.occupancy_grid is None:
            return

        height, width = self.occupancy_grid.shape

        # 找到所有非障碍物位置
        free_cells = np.argwhere(self.occupancy_grid == 0)

        if len(free_cells) == 0:
            QMessageBox.warning(self, "警告", "没有可用的非障碍物网格")
            return

        # 随机选择一个
        center_y, center_x = free_cells[np.random.choice(len(free_cells))]

        # 更新UI控件
        self.x_spin.setValue(center_x)
        self.y_spin.setValue(center_y)

        # 这会触发update_selected_source_center
        self.update_selected_source_center()

        self.statusBar().showMessage(f"随机设置中心点: ({center_x}, {center_y})")

    def enable_center_selection(self):
        """启用在地图上选择中心点模式"""
        if self.selected_source_id is None:
            QMessageBox.warning(self, "警告", "请先选择一个烟雾源")
            return

        self.center_selection_mode = True
        self.select_center_btn.setStyleSheet("background-color: lightgreen;")
        self.statusBar().showMessage("中心点选择模式: 点击地图选择烟雾源中心点")

    def update_selected_source_csv(self):
        """更新选中烟雾源的CSV文件 - 修复版"""
        if self.selected_source_id is None:
            return

        selected_text = self.csv_combo.currentText()

        if selected_text == "使用默认烟雾数据":
            # 使用默认数据
            for source in self.smoke_sources:
                if source.id == self.selected_source_id:
                    source.smoke_data = self.default_smoke_data
                    source.csv_path = self.SMOKE_CSV_PATH
                    source.user_csv_file = None  # 清除用户上传的文件
                    break
            self.statusBar().showMessage("已选择默认烟雾数据")
        else:
            # 查找对应的CSV文件路径
            csv_path = None

            # 从缓存中查找
            for cached_path in self.csv_files_cache.keys():
                if os.path.basename(cached_path) == selected_text:
                    csv_path = cached_path
                    break

            # 如果缓存中没有，尝试从文件系统中查找
            if csv_path is None or not os.path.exists(csv_path):
                # 尝试在当前目录查找
                if os.path.exists(selected_text):
                    csv_path = selected_text
                # 尝试在烟雾数据目录查找
                elif os.path.exists(os.path.join(os.path.dirname(self.SMOKE_CSV_PATH), selected_text)):
                    csv_path = os.path.join(os.path.dirname(self.SMOKE_CSV_PATH), selected_text)
                # 尝试在用户上传的文件中查找
                elif hasattr(self, 'user_csv_files'):
                    for user_file in self.user_csv_files:
                        if os.path.basename(user_file) == selected_text:
                            csv_path = user_file
                            break

            if csv_path and os.path.exists(csv_path):
                try:
                    # 加载CSV数据
                    if csv_path in self.csv_files_cache:
                        smoke_data = self.csv_files_cache[csv_path]
                    else:
                        smoke_data = self.load_smoke_csv(csv_path)

                    # 更新烟雾源
                    for source in self.smoke_sources:
                        if source.id == self.selected_source_id:
                            source.smoke_data = smoke_data
                            source.csv_path = csv_path
                            source.user_csv_file = csv_path  # 记录用户上传的文件
                            break

                    # 更新UI
                    self.update_sources_list()

                    self.statusBar().showMessage(f"已选择CSV文件: {os.path.basename(csv_path)}")
                    self.log_message(f"烟雾源 {self.selected_source_id} 使用CSV文件: {os.path.basename(csv_path)}",
                                     "INFO")
                except Exception as e:
                    QMessageBox.warning(self, "警告", f"加载CSV文件失败: {e}")
                    self.log_message(f"加载CSV文件失败: {e}", "ERROR")
            else:
                QMessageBox.warning(self, "警告", f"未找到CSV文件: {selected_text}")
                self.log_message(f"未找到CSV文件: {selected_text}", "ERROR")

        # 重置模拟
        self.reset_simulation()

    def update_traffic_area_name(self):
        """更新选中通行区域的名称"""
        if self.selected_traffic_area_id is None:
            return

        new_name = self.traffic_name_edit.text()

        for area in self.traffic_areas:
            if area.id == self.selected_traffic_area_id:
                area.name = new_name
                break

        # 更新UI
        self.update_traffic_list()

    def enable_rect_selection(self):
        """启用矩形选择模式"""
        self.area_selection_mode = True
        self.area_selection_points = []
        self.area_selection_type = "rectangle"

        self.rect_selection_btn.setStyleSheet("background-color: lightgreen;")
        self.statusBar().showMessage("矩形选择模式: 点击并拖动选择矩形区域")

    def start_area_selection(self):
        """开始区域选择模式"""
        if self.occupancy_grid is None:
            QMessageBox.warning(self, "警告", "请先加载网格数据")
            return

        self.area_selection_mode = True
        self.area_selection_points = []
        self.area_selection_type = "traffic"

        self.statusBar().showMessage("区域选择模式: 点击添加通行区域点，右键完成选择")
        self.add_traffic_btn.setStyleSheet("background-color: lightgreen;")

    def finish_area_selection(self):
        """完成区域选择"""
        if len(self.area_selection_points) < 3:
            self.statusBar().showMessage("区域选择失败: 至少需要3个点来定义多边形区域")
            return

        # 创建区域掩码
        height, width = self.occupancy_grid.shape
        mask = np.zeros((height, width), dtype=bool)

        # 将点坐标转换为numpy数组
        points = np.array(self.area_selection_points)

        # 使用简单的扫描线算法填充多边形
        min_y = int(np.min(points[:, 1]))
        max_y = int(np.max(points[:, 1]))

        for y in range(max(0, min_y), min(height, max_y + 1)):
            # 找到与水平线y相交的所有边
            intersections = []
            n = len(points)

            for i in range(n):
                x1, y1 = points[i]
                x2, y2 = points[(i + 1) % n]

                # 检查边是否与水平线相交
                if (y1 <= y < y2) or (y2 <= y < y1):
                    # 计算交点
                    if y2 != y1:
                        x_intersect = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
                        intersections.append(x_intersect)
                    else:
                        # 水平边，跳过
                        pass

            # 对交点排序
            intersections.sort()

            # 填充交点之间的区域
            for i in range(0, len(intersections), 2):
                if i + 1 < len(intersections):
                    start_x = int(np.floor(intersections[i]))
                    end_x = int(np.ceil(intersections[i + 1]))

                    for x in range(max(0, start_x), min(width, end_x + 1)):
                        if self.occupancy_grid[y, x] == 0:  # 只考虑可通行区域
                            mask[y, x] = True

        # 检查掩码是否为空
        if not mask.any():
            self.statusBar().showMessage("区域选择失败: 没有选中任何可通行网格")
            return

        # 创建通行能力区域
        traffic_area = TrafficArea(
            id=self.next_traffic_area_id,
            name=f"通行区域-{self.next_traffic_area_id}",
            mask=mask
        )

        # 初始化通行能力网格
        traffic_area.traffic_grid = np.full_like(self.occupancy_grid, -1, dtype=int)

        # 添加到列表
        self.traffic_areas.append(traffic_area)
        self.next_traffic_area_id += 1

        # 重置区域选择
        self.area_selection_mode = False
        self.area_selection_points = []
        self.add_traffic_btn.setStyleSheet("")

        # 更新UI
        self.update_traffic_list()

        # 更新可视化
        self.visualize_grid()

        cell_count = mask.sum()
        self.statusBar().showMessage(f"创建通行区域 {traffic_area.id}，包含 {cell_count} 个网格")

    def update_traffic_list(self):
        """更新通行能力区域列表显示"""
        self.traffic_list.clear()

        for area in self.traffic_areas:
            status = "✅" if area.enabled else "❌"
            cell_count = area.mask.sum() if area.mask is not None else 0
            item_text = f"{status} {area.name} ({cell_count}网格)"
            item = QListWidgetItem(item_text)

            # 设置颜色
            r, g, b = area.get_color_rgb()
            item.setForeground(QColor(r, g, b))

            # 如果是选中的区域，加粗显示
            if area.id == self.selected_traffic_area_id:
                font = item.font()
                font.setBold(True)
                item.setFont(font)

            self.traffic_list.addItem(item)

        # 更新通行区域数量显示
        self.traffic_info_label.setText(f"通行区域数量: {len(self.traffic_areas)}")

    def select_traffic_area(self, item):
        """选择通行能力区域"""
        index = self.traffic_list.row(item)

        if 0 <= index < len(self.traffic_areas):
            area = self.traffic_areas[index]
            self.select_traffic_area_by_id(area.id)

    def select_traffic_area_by_id(self, area_id):
        """通过ID选择通行能力区域"""
        self.selected_traffic_area_id = area_id

        # 找到选中的区域
        selected_area = None
        for area in self.traffic_areas:
            if area.id == area_id:
                selected_area = area
                break

        if selected_area is None:
            return

        # 更新UI控件
        self.traffic_name_edit.setText(selected_area.name)

        # 更新CSV文件选择
        self.traffic_csv_combo.clear()
        self.traffic_csv_combo.addItem("未选择")

        # 添加所有可用的CSV文件
        csv_files = []
        for area in self.traffic_areas:
            if area.csv_path and area.csv_path not in csv_files:
                csv_files.append(area.csv_path)

        for csv_file in csv_files:
            csv_name = os.path.basename(csv_file)
            self.traffic_csv_combo.addItem(csv_name)

            # 如果这是当前选中的区域的CSV文件，选中它
            if selected_area.csv_path == csv_file:
                self.traffic_csv_combo.setCurrentText(csv_name)

        # 更新区域信息
        if selected_area.mask is not None:
            cell_count = selected_area.mask.sum()
            if selected_area.traffic_data is not None:
                time_steps = len(selected_area.traffic_data)
                current_level = selected_area.update_traffic(selected_area.current_time_step)
                level_name = selected_area.get_traffic_level_name(current_level) if current_level is not None else "无数据"
                info_text = f"网格数: {cell_count}\n时间步: {time_steps}\n当前状态: {level_name}"
            else:
                info_text = f"网格数: {cell_count}\nCSV文件: 未关联"
        else:
            info_text = "区域信息: 未选择区域"

        self.traffic_info_text.setText(info_text)

        # 启用相关控件
        self.remove_traffic_btn.setEnabled(True)
        self.traffic_name_edit.setEnabled(True)
        self.traffic_csv_combo.setEnabled(True)
        self.add_traffic_csv_btn.setEnabled(True)

        # 更新列表显示（重新加载以更新选中状态）
        self.update_traffic_list()

    def remove_traffic_area(self):
        """删除选中的通行能力区域"""
        if self.selected_traffic_area_id is None:
            return

        # 找到选中的区域
        area_index = -1
        removed_area = None
        for i, area in enumerate(self.traffic_areas):
            if area.id == self.selected_traffic_area_id:
                area_index = i
                removed_area = area
                break

        if area_index == -1:
            return

        # 删除区域
        self.traffic_areas.pop(area_index)

        # 如果这是最后一个区域，重置选中状态
        if not self.traffic_areas:
            self.selected_traffic_area_id = None
            self.remove_traffic_btn.setEnabled(False)
        else:
            # 选择另一个区域
            self.select_traffic_area_by_id(self.traffic_areas[0].id)

        # 更新UI
        self.update_traffic_list()

        # 更新可视化
        self.visualize_grid()

        self.statusBar().showMessage(f'删除通行区域 {removed_area.id}')

    def update_agent_number(self, value):
        """更新人员数量"""
        self.num_agents = value
        self.agents_info_label.setText(f"人员数量: {self.num_agents}")

    def generate_agents(self):
        """生成随机人员"""
        if self.occupancy_grid is None:
            QMessageBox.warning(self, "警告", "请先加载网格数据")
            return

        # 清空现有人员
        self.agents = []
        self.next_agent_id = 0

        height, width = self.occupancy_grid.shape

        # 找到所有可通行位置
        free_cells = np.argwhere(self.occupancy_grid == 0)

        if len(free_cells) == 0:
            QMessageBox.warning(self, "警告", "没有可用的可通行网格")
            return

        # 确保不超过可用网格数
        num_to_generate = min(self.num_agents, len(free_cells))

        # 随机选择位置
        selected_indices = random.sample(range(len(free_cells)), num_to_generate)

        for idx in selected_indices:
            y, x = free_cells[idx]
            agent = Agent(self.next_agent_id, (y, x))
            self.agents.append(agent)
            self.next_agent_id += 1

        # 更新UI
        self.update_agents_list()
        self.update_statistics()
        self.update_path_info()

        # 可视化更新
        self.visualize_grid()

        self.statusBar().showMessage(f'生成 {num_to_generate} 个人员')

    def clear_agents(self):
        """清空所有人员"""
        self.agents = []
        self.next_agent_id = 0

        # 更新UI
        self.update_agents_list()
        self.update_statistics()
        self.update_path_info()

        # 可视化更新
        self.visualize_grid()

        self.statusBar().showMessage('已清空所有人员')

    def toggle_manual_placement(self):
        """切换手动放置人员模式"""
        self.agent_spawn_mode = not self.agent_spawn_mode

        if self.agent_spawn_mode:
            self.manual_placement_btn.setStyleSheet("background-color: lightgreen;")
            self.statusBar().showMessage("手动放置模式: 点击网格放置人员")
        else:
            self.manual_placement_btn.setStyleSheet("")
            self.statusBar().showMessage("退出手动放置模式")

    def update_agents_list(self):
        """更新人员列表显示"""
        self.agents_list.clear()

        for agent in self.agents:
            status = "✅" if agent.escaped else ("❌" if agent.dead else "🚶")
            item_text = f"{status} 人员-{agent.id} ({agent.current_pos[1]}, {agent.current_pos[0]})"
            item = QListWidgetItem(item_text)

            # 设置颜色
            r, g, b = agent.get_color_rgb()
            item.setForeground(QColor(r, g, b))

            # 如果是选中的人员，加粗显示
            if agent.id == self.selected_agent_id:
                font = item.font()
                font.setBold(True)
                item.setFont(font)

            self.agents_list.addItem(item)

        # 更新人员数量显示
        self.agents_info_label.setText(f"人员数量: {len(self.agents)}")

    def select_agent(self, item):
        """选择人员"""
        index = self.agents_list.row(item)

        if 0 <= index < len(self.agents):
            agent = self.agents[index]
            self.select_agent_by_id(agent.id)

    def select_agent_by_id(self, agent_id):
        """通过ID选择人员"""
        self.selected_agent_id = agent_id

        # 找到选中的人员
        selected_agent = None
        for agent in self.agents:
            if agent.id == agent_id:
                selected_agent = agent
                break

        if selected_agent is None:
            return

        # 更新详细信息表格
        self.update_agent_details()
        self.update_path_info()

    def update_agent_details(self):
        """更新人员详细信息"""
        self.agent_detail_table.setRowCount(len(self.agents))

        for row, agent in enumerate(self.agents):
            # ID
            id_item = QTableWidgetItem(str(agent.id))
            id_item.setTextAlignment(Qt.AlignCenter)
            self.agent_detail_table.setItem(row, 0, id_item)

            # 状态
            if agent.escaped:
                status = "✅ 已逃生"
            elif agent.dead:
                status = "❌ 伤亡"
            else:
                status = "🚶 未逃生"
            status_item = QTableWidgetItem(status)
            status_item.setTextAlignment(Qt.AlignCenter)
            self.agent_detail_table.setItem(row, 1, status_item)

            # 位置
            pos_item = QTableWidgetItem(f"({agent.current_pos[1]}, {agent.current_pos[0]})")
            pos_item.setTextAlignment(Qt.AlignCenter)
            self.agent_detail_table.setItem(row, 2, pos_item)

            # 烟雾暴露
            smoke_item = QTableWidgetItem(f"{agent.smoke_exposure:.1f}")
            smoke_item.setTextAlignment(Qt.AlignCenter)
            self.agent_detail_table.setItem(row, 3, smoke_item)

            # 路径成本
            path_cost_item = QTableWidgetItem(f"{agent.path_cost:.2f}")
            path_cost_item.setTextAlignment(Qt.AlignCenter)
            self.agent_detail_table.setItem(row, 4, path_cost_item)

            # 逃生时间
            if agent.escape_time is not None:
                time_item = QTableWidgetItem(f"{agent.escape_time}")
            else:
                time_item = QTableWidgetItem("--")
            time_item.setTextAlignment(Qt.AlignCenter)
            self.agent_detail_table.setItem(row, 5, time_item)

        # 自动调整列宽
        self.agent_detail_table.resizeColumnsToContents()

    def update_path_info(self):
        """更新路径规划信息"""
        if not self.agents:
            self.path_info_text.setPlainText("暂无人员路径信息")
            return

        # 获取当前路径规划参数
        smoke_weight = self.smoke_weight_slider.value() / 100.0
        traffic_weight = self.traffic_weight_slider.value() / 100.0
        distance_weight = self.distance_weight_slider.value() / 100.0

        # 统计路径信息
        total_paths = len(self.agents)
        successful_paths = sum(1 for agent in self.agents if agent.path and len(agent.path) > 1)
        escaped_agents = sum(1 for agent in self.agents if agent.escaped)
        dead_agents = sum(1 for agent in self.agents if agent.dead)

        # 计算平均路径长度和成本
        path_lengths = []
        path_costs = []
        for agent in self.agents:
            if agent.path and len(agent.path) > 1:
                path_lengths.append(len(agent.path))
                path_costs.append(agent.path_cost)

        avg_length = np.mean(path_lengths) if path_lengths else 0
        avg_cost = np.mean(path_costs) if path_costs else 0

        # 更新信息文本
        info_text = f"""=== 路径规划信息 ===

路径规划参数:
  烟雾权重: {smoke_weight:.2f}
  通行权重: {traffic_weight:.2f}
  距离权重: {distance_weight:.2f}
  安全阈值: {self.safety_threshold} ppm
  重规划间隔: {self.replan_interval} 步
  动态规划: {'启用' if self.dynamic_planning else '禁用'}

人员状态统计:
  总人数: {total_paths}
  已规划路径: {successful_paths} ({successful_paths / total_paths * 100:.1f}%)
  已逃生: {escaped_agents}
  伤亡: {dead_agents}

路径统计数据:
  平均路径长度: {avg_length:.1f} 步
  平均路径成本: {avg_cost:.2f}

当前环境信息:
  烟雾网格: {np.sum(self.smoke_grid > 0) if self.smoke_grid is not None else 0} 格
  通行区域: {np.sum(self.traffic_grid >= 0) if self.traffic_grid is not None else 0} 格
  最大烟雾浓度: {np.max(self.smoke_grid) if self.smoke_grid is not None else 0:.1f} ppm
  """

        # 添加选中人员的详细信息
        if self.selected_agent_id is not None:
            for agent in self.agents:
                if agent.id == self.selected_agent_id:
                    info_text += f"\n=== 选中人员详细信息 ===\n"
                    info_text += f"ID: {agent.id}\n"
                    info_text += f"位置: ({agent.current_pos[1]}, {agent.current_pos[0]})\n"
                    info_text += f"状态: {'已逃生' if agent.escaped else '伤亡' if agent.dead else '未逃生'}\n"
                    info_text += f"目标出口: {agent.target_exit if agent.target_exit else '无'}\n"
                    info_text += f"路径长度: {len(agent.path) if agent.path else 0}\n"
                    info_text += f"路径进度: {agent.path_index}/{len(agent.path) - 1 if agent.path else 0}\n"
                    info_text += f"当前速度: {agent.current_speed:.2f} 格/步\n"
                    info_text += f"烟雾暴露: {agent.smoke_exposure:.1f}\n"
                    info_text += f"路径成本: {agent.path_cost:.2f}\n"
                    info_text += f"上次规划: {self.current_time_step - agent.last_plan_time} 步前\n"
                    info_text += f"轨迹点数: {len(agent.trajectory)}\n"
                    break

        self.path_info_text.setPlainText(info_text)

    def update_path_weights(self):
        """更新路径规划权重"""
        # 获取滑块值并归一化
        smoke_val = self.smoke_weight_slider.value() / 100.0
        traffic_val = self.traffic_weight_slider.value() / 100.0
        distance_val = self.distance_weight_slider.value() / 100.0

        # 更新标签
        self.smoke_weight_label.setText(f"{smoke_val:.2f}")
        self.traffic_weight_label.setText(f"{traffic_val:.2f}")
        self.distance_weight_label.setText(f"{distance_val:.2f}")

        # 记录到日志
        log_msg = f"更新路径规划权重: 烟雾={smoke_val:.2f}, 通行={traffic_val:.2f}, 距离={distance_val:.2f}"
        self.log_message(log_msg)

    def plan_all_paths(self):
        """为所有人员规划路径"""
        if self.path_planner is None:
            QMessageBox.warning(self, "警告", "路径规划器未初始化")
            return

        if len(self.agents) == 0:
            QMessageBox.warning(self, "警告", "没有人员需要规划路径")
            return

        # 获取权重
        smoke_weight = self.smoke_weight_slider.value() / 100.0
        traffic_weight = self.traffic_weight_slider.value() / 100.0
        distance_weight = self.distance_weight_slider.value() / 100.0

        # 确保权重和为1
        total_weight = smoke_weight + traffic_weight + distance_weight
        if total_weight != 1.0:
            smoke_weight /= total_weight
            traffic_weight /= total_weight
            distance_weight /= total_weight

        successful_plans = 0

        for agent in self.agents:
            if agent.escaped or agent.dead:
                continue

            # 规划路径
            path, target_exit = self.path_planner.plan_path_for_agent(
                agent.current_pos,
                self.smoke_grid,
                self.traffic_grid,
                smoke_weight=smoke_weight,
                traffic_weight=traffic_weight,
                distance_weight=distance_weight
            )

            if path and len(path) > 1:
                agent.path = path
                agent.target_exit = target_exit
                agent.path_index = 0
                agent.path_cost = agent.calculate_path_cost(
                    self.smoke_grid, self.traffic_grid, self.occupancy_grid
                )
                successful_plans += 1

                # 记录日志
                log_msg = f"人员 {agent.id} 路径规划成功: 起点{agent.current_pos} -> 终点{target_exit}, 路径长度{len(path)}"
                self.log_message(log_msg)
            else:
                log_msg = f"人员 {agent.id} 路径规划失败"
                self.log_message(log_msg, "WARNING")

        # 更新UI和可视化
        self.update_statistics()
        self.update_path_info()
        self.visualize_grid()

        # 显示结果
        success_rate = (successful_plans / len(self.agents)) * 100
        result_msg = f"路径规划完成: {successful_plans}/{len(self.agents)} 成功 ({success_rate:.1f}%)"
        self.statusBar().showMessage(result_msg)
        self.log_message(result_msg, "SUCCESS")

    def clear_all_paths(self):
        """清除所有人员的路径"""
        for agent in self.agents:
            agent.path = []
            agent.path_index = 0
            agent.path_cost = 0

        # 更新可视化
        self.visualize_grid()
        self.update_path_info()

        self.statusBar().showMessage("已清除所有路径")
        self.log_message("已清除所有人员的路径")

    def update_safety_threshold(self):
        """更新安全阈值"""
        self.safety_threshold = self.safety_threshold_slider.value()
        self.safety_threshold_label.setText(f"{self.safety_threshold} ppm")

    def update_replan_interval(self):
        """更新重规划间隔"""
        self.replan_interval = self.replan_interval_slider.value()
        self.replan_interval_label.setText(f"{self.replan_interval}步")

    def toggle_dynamic_planning(self, state):
        """切换动态规划开关"""
        self.dynamic_planning = (state == Qt.Checked)
        if self.dynamic_planning:
            self.log_message("启用动态路径重规划")
        else:
            self.log_message("禁用动态路径重规划")

    def toggle_trajectory_display(self, state):
        """切换轨迹显示"""
        self.show_trajectories = (state == Qt.Checked)
        self.visualize_grid()
        if self.show_trajectories:
            self.log_message("显示人员轨迹")
        else:
            self.log_message("隐藏人员轨迹")

    def toggle_final_paths_display(self, state):
        """切换最终路径显示"""
        self.show_final_paths = (state == Qt.Checked)
        self.visualize_grid()
        if self.show_final_paths:
            self.log_message("显示最终疏散路径")
        else:
            self.log_message("隐藏最终疏散路径")

    def toggle_simulation(self):
        """开始/继续模拟"""
        if self.occupancy_grid is None:
            QMessageBox.warning(self, "警告", "请先加载网格数据")
            return

        if not self.smoke_sources and not self.traffic_areas:
            QMessageBox.warning(self, "警告", "请添加至少一个烟雾源或通行区域")
            return

        if not self.is_playing:
            # 确保动态规划已启用
            if not self.dynamic_planning:
                reply = QMessageBox.question(self, "确认",
                                             "动态规划未启用，人员可能无法避开危险区域。\n是否启用动态规划？",
                                             QMessageBox.Yes | QMessageBox.No)
                if reply == QMessageBox.Yes:
                    self.dynamic_planning = True
                    self.replan_checkbox.setChecked(True)

            # 先为所有人员规划初始路径
            if len(self.agents) > 0:
                successful = 0
                for agent in self.agents:
                    if not agent.escaped and not agent.dead:
                        agent.last_plan_time = 0  # 重置规划时间
                        self.plan_agent_path(agent)
                        if agent.path and len(agent.path) > 1:
                            successful += 1
                self.log_message(f"初始路径规划完成: {successful}/{len(self.agents)} 成功", "INFO")

                # 更新路径信息显示
                self.update_path_info()

            # 开始模拟
            self.is_playing = True
            self.play_btn.setText("⏸ 暂停")
            self.simulation_timer.timeout.connect(self.update_simulation)
            self.simulation_timer.start(self.simulation_speed)
            self.statusBar().showMessage('模拟运行中...')
            self.log_message("模拟开始运行，启用动态路径规划")
        else:
            self.pause_simulation()

    def pause_simulation(self):
        """暂停模拟"""
        if self.is_playing:
            self.is_playing = False
            self.play_btn.setText("▶ 继续")
            self.simulation_timer.stop()
            self.statusBar().showMessage('模拟暂停')

            # 模拟结束后记录最终逃生路径
            self.record_final_escape_paths()

            self.log_message("模拟暂停")

    def record_final_escape_paths(self):
        """记录最终逃生路径"""
        for agent in self.agents:
            if agent.escaped and agent.trajectory:
                # 将实际轨迹保存为逃生路径
                agent.escape_trajectory = agent.trajectory.copy()
                self.log_message(f"人员 {agent.id} 逃生路径已记录，点数: {len(agent.escape_trajectory)}", "INFO")

    def update_simulation(self):
        """更新模拟（每个时间步）"""
        # 检查是否有数据
        has_smoke_data = False
        has_traffic_data = False

        for source in self.smoke_sources:
            if source.enabled and source.smoke_data is not None:
                has_smoke_data = True
                break

        for area in self.traffic_areas:
            if area.enabled and area.traffic_data is not None:
                has_traffic_data = True
                break

        if not has_smoke_data and not has_traffic_data:
            self.pause_simulation()
            self.statusBar().showMessage('没有可用的模拟数据')
            return

        # 检查是否所有烟雾源都已完成
        all_smoke_completed = True
        for source in self.smoke_sources:
            if source.enabled and source.smoke_data is not None:
                if source.current_time_step < len(source.smoke_data):
                    all_smoke_completed = False
                    break

        # 检查是否所有通行区域都已完成
        all_traffic_completed = True
        for area in self.traffic_areas:
            if area.enabled and area.traffic_data is not None:
                if area.current_time_step < len(area.traffic_data):
                    all_traffic_completed = False
                    break

        if all_smoke_completed and all_traffic_completed:
            self.pause_simulation()
            self.statusBar().showMessage('模拟完成')
            self.record_final_escape_paths()  # 记录最终路径
            self.log_message("模拟完成")
            return

        # 重置总的烟雾网格
        self.smoke_grid = np.zeros_like(self.occupancy_grid, dtype=float)
        self.traffic_grid = np.full_like(self.occupancy_grid, -1, dtype=int)

        # 更新每个烟雾源
        for source in self.smoke_sources:
            if not source.enabled:
                continue

            # 获取当前烟雾浓度
            if source.current_time_step < len(source.smoke_data):
                current_concentration = source.smoke_data.iloc[source.current_time_step]['Smoke(ppm)']
            else:
                # 如果已经完成，使用最后的值
                current_concentration = source.smoke_data.iloc[-1]['Smoke(ppm)']

            # 更新中心网格
            center_y, center_x = source.center

            if (0 <= center_y < source.smoke_grid.shape[0] and
                    0 <= center_x < source.smoke_grid.shape[1]):

                # 确保中心点不在障碍物上
                if self.occupancy_grid[center_y, center_x] == 0:
                    # 更新中心网格为当前浓度 - 只有新浓度大于现有浓度才更新
                    old_concentration = source.smoke_grid[center_y, center_x]
                    if current_concentration > old_concentration:
                        source.smoke_grid[center_y, center_x] = current_concentration

                    # 如果这是第一次到达中心点，记录到达时间
                    if source.smoke_front[center_y, center_x] == -1:
                        source.smoke_front[center_y, center_x] = source.current_time_step

                    # 扩散到邻域网格
                    self.diffuse_smoke_for_source(source, center_y, center_x, old_concentration)

                # 累加到总的烟雾网格 - 使用最大值合并策略
                self.smoke_grid = np.maximum(self.smoke_grid, source.smoke_grid)

            # 前进到下一时间步
            if source.current_time_step < len(source.smoke_data):
                source.current_time_step += 1

        # 更新每个通行能力区域
        for area in self.traffic_areas:
            if not area.enabled:
                continue

            # 获取当前通行能力等级
            if area.traffic_data is not None:
                if area.current_time_step < len(area.traffic_data):
                    traffic_level = area.update_traffic(area.current_time_step)
                else:
                    # 如果已经完成，使用最后的值
                    traffic_level = area.update_traffic(len(area.traffic_data) - 1)

                # 更新区域内的通行能力
                if traffic_level is not None and area.mask is not None:
                    if area.traffic_grid is None:
                        area.traffic_grid = np.full_like(self.occupancy_grid, -1, dtype=int)
                    area.traffic_grid[area.mask] = traffic_level

                    # 累加到总的通行能力网格
                    self.traffic_grid[area.mask] = traffic_level

                # 前进到下一时间步
                if area.current_time_step < len(area.traffic_data):
                    area.current_time_step += 1

        # 更新人员移动
        self.update_agents_movement()

        # 更新统计信息
        self.update_statistics()

        # 更新时间信息
        self.update_time_display()

        # 可视化更新
        self.visualize_grid()

        # 更新进度条
        max_steps = 0
        for source in self.smoke_sources:
            if source.enabled and source.smoke_data is not None:
                max_steps = max(max_steps, len(source.smoke_data))
        for area in self.traffic_areas:
            if area.enabled and area.traffic_data is not None:
                max_steps = max(max_steps, len(area.traffic_data))

        if max_steps > 0:
            self.time_slider.setValue(self.current_time_step)

        # 前进总时间步
        self.current_time_step += 1

    def update_agents_movement(self):
        """更新所有人员的移动 - 增强烟雾敏感度版本"""
        for agent in self.agents:
            if agent.escaped or agent.dead:
                continue

            # 获取当前位置的烟雾浓度
            y, x = agent.current_pos
            current_smoke = 0
            if 0 <= y < self.smoke_grid.shape[0] and 0 <= x < self.smoke_grid.shape[1]:
                current_smoke = self.smoke_grid[y, x]
                agent.smoke_exposure += current_smoke

                # 增强：立即检查当前位置是否安全 - 降低死亡阈值
                if current_smoke > self.safety_threshold * 0.8:  # 从1.0降低到0.8
                    agent.dead = True
                    self.log_message(
                        f"人员 {agent.id} 因烟雾浓度过高伤亡: {current_smoke:.1f} ppm (阈值: {self.safety_threshold * 0.8:.1f})",
                        "WARNING")
                    continue

            # 获取当前位置的通行能力
            traffic_level = self.traffic_grid[y, x] if self.traffic_grid is not None else -1

            # 根据通行能力调整移动速度
            agent.update_speed_based_on_traffic(traffic_level)

            # 新增：根据烟雾浓度调整移动速度
            agent.update_speed_based_on_smoke(current_smoke)

            # 增强：更敏感的动态重规划检查
            need_replan = False
            emergency_replan = False
            proactive_replan = False  # 新增：主动预防性重规划

            if self.dynamic_planning:
                # 1. 定期重规划（保持原有逻辑）
                steps_since_last_plan = self.current_time_step - agent.last_plan_time
                if steps_since_last_plan >= self.replan_interval:
                    need_replan = True
                    self.log_message(f"人员 {agent.id}: 定期重规划触发（{steps_since_last_plan}步未重规划）", "INFO")

                # 2. 当前位置危险，立即重规划 - 大幅降低阈值
                elif current_smoke > self.safety_threshold * 0.3:  # 从0.7降低到0.3
                    emergency_replan = True
                    self.log_message(f"人员 {agent.id}: 紧急重规划触发（当前烟雾: {current_smoke:.1f} ppm）", "WARNING")

                # 3. 检查路径前方是否危险 - 增强检查
                elif agent.path and agent.path_index < len(agent.path) - 1:
                    # 向前看更多步（根据烟雾权重调整）
                    smoke_weight = self.smoke_weight_slider.value() / 100.0
                    look_ahead = min(8 if smoke_weight > 0.7 else 5, len(agent.path) - agent.path_index - 1)

                    for i in range(1, look_ahead + 1):
                        idx = agent.path_index + i
                        if idx < len(agent.path):
                            ny, nx = agent.path[idx]
                            if (0 <= ny < self.smoke_grid.shape[0] and
                                    0 <= nx < self.smoke_grid.shape[1]):

                                # 检查前方路径烟雾 - 使用渐进式阈值
                                future_smoke = self.smoke_grid[ny, nx]

                                # 根据距离和烟雾权重调整阈值
                                distance_factor = 1.0 - (i / look_ahead) * 0.3  # 距离越近，阈值越低
                                effective_threshold = self.safety_threshold * 0.2 * distance_factor

                                if future_smoke > effective_threshold:
                                    need_replan = True
                                    self.log_message(
                                        f"人员 {agent.id}: 前方{look_ahead}步内检测到危险（烟雾: {future_smoke:.1f} ppm）",
                                        "INFO")
                                    break

                                # 检查前方路径通行能力 - 增强拥堵检查
                                if (self.traffic_grid is not None and
                                        self.traffic_grid[ny, nx] >= 3):  # 重度拥堵
                                    need_replan = True
                                    self.log_message(f"人员 {agent.id}: 前方{look_ahead}步内检测到重度拥堵", "INFO")
                                    break

                    # 新增：检查路径上的平均烟雾浓度
                    if agent.path and len(agent.path) > 1:
                        path_smoke_sum = 0
                        path_points = min(10, len(agent.path) - agent.path_index - 1)
                        for i in range(1, path_points + 1):
                            idx = agent.path_index + i
                            if idx < len(agent.path):
                                ny, nx = agent.path[idx]
                                if 0 <= ny < self.smoke_grid.shape[0] and 0 <= nx < self.smoke_grid.shape[1]:
                                    path_smoke_sum += self.smoke_grid[ny, nx]

                        if path_points > 0:
                            avg_path_smoke = path_smoke_sum / path_points
                            if avg_path_smoke > self.safety_threshold * 0.25:  # 路径平均烟雾阈值
                                proactive_replan = True
                                self.log_message(
                                    f"人员 {agent.id}: 路径平均烟雾浓度过高（{avg_path_smoke:.1f} ppm），主动重规划",
                                    "INFO")

                # 4. 新增：检查周围环境变化
                # 获取当前烟雾权重，如果很高则增加检查频率
                smoke_weight = self.smoke_weight_slider.value() / 100.0
                if smoke_weight > 0.7 and steps_since_last_plan >= max(2, self.replan_interval // 2):
                    # 高烟雾权重模式下，更频繁检查环境变化
                    need_replan = True

            # 紧急情况立即重规划（最高优先级）
            if emergency_replan:
                self.plan_agent_path(agent)
                agent.last_plan_time = self.current_time_step
                agent.stuck_time = 0
                self.log_message(f"人员 {agent.id}: 执行紧急重规划，当前位置危险", "WARNING")
                continue

            # 主动预防性重规划
            if proactive_replan:
                self.plan_agent_path(agent)
                agent.last_plan_time = self.current_time_step
                agent.stuck_time = 0
                continue

            if need_replan or not agent.path or len(agent.path) <= agent.path_index + 1:
                self.plan_agent_path(agent)
                agent.last_plan_time = self.current_time_step
                agent.stuck_time = 0

            # 沿路径移动（考虑速度）- 增强安全性检查
            if agent.path and len(agent.path) > 1 and agent.path_index < len(agent.path) - 1:
                next_pos = agent.path[agent.path_index + 1]
                ny, nx = next_pos

                # 增强：更严格的安全性检查
                if (0 <= ny < self.smoke_grid.shape[0] and
                        0 <= nx < self.smoke_grid.shape[1]):
                    next_smoke = self.smoke_grid[ny, nx]
                    next_traffic = self.traffic_grid[ny, nx] if self.traffic_grid is not None else -1

                    # 获取烟雾权重
                    smoke_weight = self.smoke_weight_slider.value() / 100.0

                    # 动态调整安全检查阈值（基于烟雾权重）
                    smoke_safety_factor = 0.5 if smoke_weight > 0.7 else 0.7
                    traffic_safety_factor = 2 if smoke_weight > 0.7 else 3  # 高烟雾权重下，更容忍拥堵

                    # 如果下一个位置有危险，立即重新规划
                    if (next_smoke > self.safety_threshold * smoke_safety_factor or  # 动态阈值
                            next_traffic >= traffic_safety_factor):  # 动态拥堵容忍度

                        self.plan_agent_path(agent)
                        agent.last_plan_time = self.current_time_step

                        # 如果连续多次重规划，增加被困时间
                        if agent.stuck_time > 2.0:
                            self.log_message(f"人员 {agent.id}: 连续多次重规划，可能被困", "WARNING")

                        continue

                # 累计移动进度（考虑烟雾对速度的影响）
                # 烟雾浓度越高，移动越困难
                speed_penalty = 1.0
                if current_smoke > self.safety_threshold * 0.5:
                    speed_penalty = 0.5  # 烟雾浓度高时速度减半
                elif current_smoke > self.safety_threshold * 0.2:
                    speed_penalty = 0.8  # 烟雾浓度中等时轻微减速

                agent.stuck_time += 1 / max(agent.current_speed * speed_penalty, 0.1)

                # 当累计进度达到1时，移动到下一个格子
                if agent.stuck_time >= 1.0:
                    if (0 <= ny < self.occupancy_grid.shape[0] and
                            0 <= nx < self.occupancy_grid.shape[1] and
                            self.occupancy_grid[ny, nx] == 0):

                        # 再次检查目标位置烟雾浓度（移动前最后检查）
                        final_check_smoke = self.smoke_grid[ny, nx] if self.smoke_grid is not None else 0

                        # 使用动态阈值进行最终检查
                        final_safety_factor = 0.6 if smoke_weight > 0.7 else 0.8

                        if final_check_smoke <= self.safety_threshold * final_safety_factor:
                            agent.update_position(next_pos)
                            agent.stuck_time = 0

                            # 检查是否到达出口
                            if self.exits_mask[ny, nx] == 1:
                                agent.escaped = True
                                agent.escape_time = self.current_time_step
                                self.log_message(
                                    f"人员 {agent.id} 成功逃生，用时 {agent.escape_time} 步，烟雾暴露 {agent.smoke_exposure:.1f}",
                                    "SUCCESS")
                        else:
                            # 目标位置危险，重新规划
                            self.plan_agent_path(agent)
                            agent.last_plan_time = self.current_time_step
                            agent.stuck_time = min(agent.stuck_time, 0.5)  # 部分保留进度
                            self.log_message(
                                f"人员 {agent.id}: 移动前目标位置变得危险（{final_check_smoke:.1f} ppm），重新规划",
                                "INFO")
                    else:
                        # 目标位置不可达，重新规划
                        self.plan_agent_path(agent)
                        agent.last_plan_time = self.current_time_step
                        agent.stuck_time = 0
            else:
                # 没有路径或已到达终点
                agent.stuck_time = 0
                if not agent.escaped and not agent.dead:
                    # 尝试重新规划路径
                    if self.current_time_step - agent.last_plan_time >= 1:  # 至少1步间隔
                        self.plan_agent_path(agent)
                        agent.last_plan_time = self.current_time_step

                        # 如果多次尝试仍无路径，标记为被困
                        if not agent.path or len(agent.path) <= 1:
                            agent.stuck_time += 1
                            if agent.stuck_time > 5:
                                self.log_message(f"人员 {agent.id}: 长时间无法规划路径，可能被困", "ERROR")

    def get_surrounding_smoke_levels(self, smoke_grid):
        """获取周围8个方向的烟雾浓度"""
        y, x = self.current_pos
        height, width = smoke_grid.shape

        smoke_levels = {}
        directions = [(-1, 0), (1, 0), (0, -1), (0, 1),
                      (-1, -1), (-1, 1), (1, -1), (1, 1)]

        for dy, dx in directions:
            ny, nx = y + dy, x + dx
            if 0 <= ny < height and 0 <= nx < width:
                smoke_levels[(ny, nx)] = smoke_grid[ny, nx]

        return smoke_levels


    def plan_agent_path(self, agent):
        """为单个人员规划路径 - 增强烟雾敏感度版本"""
        if self.path_planner is None:
            self.log_message(f"人员 {agent.id}: 路径规划器未初始化", "ERROR")
            return

        # 获取当前权重
        smoke_weight = self.smoke_weight_slider.value() / 100.0
        traffic_weight = self.traffic_weight_slider.value() / 100.0
        distance_weight = self.distance_weight_slider.value() / 100.0

        # 确保权重和为1
        total_weight = smoke_weight + traffic_weight + distance_weight
        if total_weight > 0 and abs(total_weight - 1.0) > 0.01:  # 允许小误差
            self.log_message(f"人员 {agent.id}: 权重和为{total_weight:.2f}，正在归一化", "INFO")
            smoke_weight /= total_weight
            traffic_weight /= total_weight
            distance_weight /= total_weight

        # 检查当前烟雾浓度，用于调整规划策略
        y, x = agent.current_pos
        current_smoke = 0
        if (0 <= y < self.smoke_grid.shape[0] and
                0 <= x < self.smoke_grid.shape[1]):
            current_smoke = self.smoke_grid[y, x]

        # 记录当前环境状态
        current_danger_level = 0
        if current_smoke > self.safety_threshold * 0.7:
            current_danger_level = 3  # 高危险
        elif current_smoke > self.safety_threshold * 0.4:
            current_danger_level = 2  # 中等危险
        elif current_smoke > self.safety_threshold * 0.1:
            current_danger_level = 1  # 低危险

        # 根据烟雾权重和当前位置危险等级调整规划策略
        path = None
        target_exit = None
        attempt_count = 0
        max_attempts = 3  # 最多尝试3种不同的规划策略

        # 策略1：标准规划（考虑所有因素）
        self.log_message(f"人员 {agent.id}: 尝试标准路径规划 (烟雾权重={smoke_weight:.2f})", "INFO")

        # 创建增强的避障网格
        obstacle_grid = np.zeros_like(self.smoke_grid, dtype=float)
        if self.smoke_grid is not None:
            # 多层次危险区域惩罚
            # 极度危险区域（超过阈值） - 极高成本
            extreme_danger_mask = self.smoke_grid > self.safety_threshold
            obstacle_grid[extreme_danger_mask] = 50.0  # 从10增加到50

            # 高危险区域（阈值70-100%） - 高成本
            high_danger_mask = (self.smoke_grid > self.safety_threshold * 0.7) & ~extreme_danger_mask
            obstacle_grid[high_danger_mask] = 15.0

            # 中等危险区域（阈值40-70%） - 中等成本
            medium_danger_mask = (self.smoke_grid > self.safety_threshold * 0.4) & ~high_danger_mask
            obstacle_grid[medium_danger_mask] = 5.0

            # 低危险区域（阈值10-40%） - 低成本但显著
            low_danger_mask = (self.smoke_grid > self.safety_threshold * 0.1) & ~medium_danger_mask
            obstacle_grid[low_danger_mask] = 1.5

            # 轻微危险区域（阈值1-10%） - 轻微成本
            slight_danger_mask = (self.smoke_grid > self.safety_threshold * 0.01) & ~low_danger_mask
            obstacle_grid[slight_danger_mask] = 0.3

        # 组合网格：烟雾网格 + 避障网格
        combined_grid = self.smoke_grid + obstacle_grid

        # 如果烟雾权重很高，进一步调整规划参数
        if smoke_weight > 0.7:
            # 高烟雾权重模式：烟雾成本主导
            self.log_message(f"人员 {agent.id}: 进入高烟雾权重模式", "INFO")

            # 调整权重，使烟雾影响更显著
            adjusted_smoke_weight = smoke_weight * 1.2  # 放大烟雾权重
            adjusted_traffic_weight = traffic_weight * 0.6  # 降低通行权重
            adjusted_distance_weight = distance_weight * 0.6  # 降低距离权重

            # 归一化调整后的权重
            adj_total = adjusted_smoke_weight + adjusted_traffic_weight + adjusted_distance_weight
            adjusted_smoke_weight /= adj_total
            adjusted_traffic_weight /= adj_total
            adjusted_distance_weight /= adj_total

            # 尝试高烟雾权重规划
            path, target_exit = self.path_planner.plan_path_for_agent(
                agent.current_pos,
                combined_grid,
                self.traffic_grid,
                smoke_weight=adjusted_smoke_weight,
                traffic_weight=adjusted_traffic_weight,
                distance_weight=adjusted_distance_weight
            )
        else:
            # 标准规划
            path, target_exit = self.path_planner.plan_path_for_agent(
                agent.current_pos,
                combined_grid,
                self.traffic_grid,
                smoke_weight=smoke_weight,
                traffic_weight=traffic_weight,
                distance_weight=distance_weight
            )

        attempt_count += 1

        # 策略2：如果标准规划失败且当前位置危险，尝试更严格的烟雾规避
        if (not path or len(path) <= 1) and current_danger_level >= 1:
            self.log_message(f"人员 {agent.id}: 标准规划失败，尝试严格烟雾规避策略", "WARNING")

            # 创建更严格的避障网格
            strict_obstacle_grid = np.zeros_like(self.smoke_grid, dtype=float)
            if self.smoke_grid is not None:
                # 降低所有危险阈值
                # 任何超过阈值50%的区域都视为高危险
                strict_danger_mask = self.smoke_grid > self.safety_threshold * 0.5
                strict_obstacle_grid[strict_danger_mask] = 30.0

                # 中等危险区域阈值降低到20%
                strict_medium_mask = (self.smoke_grid > self.safety_threshold * 0.2) & ~strict_danger_mask
                strict_obstacle_grid[strict_medium_mask] = 8.0

                # 低危险区域阈值降低到5%
                strict_low_mask = (self.smoke_grid > self.safety_threshold * 0.05) & ~strict_medium_mask
                strict_obstacle_grid[strict_low_mask] = 2.0

            strict_combined_grid = self.smoke_grid + strict_obstacle_grid

            # 使用极高的烟雾权重
            strict_smoke_weight = 0.9
            strict_traffic_weight = 0.05
            strict_distance_weight = 0.05

            path, target_exit = self.path_planner.plan_path_for_agent(
                agent.current_pos,
                strict_combined_grid,
                self.traffic_grid,
                smoke_weight=strict_smoke_weight,
                traffic_weight=strict_traffic_weight,
                distance_weight=strict_distance_weight
            )

            attempt_count += 1

        # 策略3：如果仍然失败，尝试放宽条件但保持烟雾规避
        if (not path or len(path) <= 1) and attempt_count < max_attempts:
            self.log_message(f"人员 {agent.id}: 严格规划失败，尝试放宽条件但仍规避烟雾", "WARNING")

            # 创建临时烟雾网格，降低危险区域成本但不完全忽略
            temp_smoke_grid = self.smoke_grid.copy() if self.smoke_grid is not None else None

            if temp_smoke_grid is not None:
                # 降低危险区域的影响，但不完全消除
                danger_mask = self.smoke_grid > self.safety_threshold
                temp_smoke_grid[danger_mask] = self.smoke_grid[danger_mask] * 0.5  # 降低50%影响

                # 降低中等危险区域的影响
                medium_mask = (self.smoke_grid > self.safety_threshold * 0.3) & ~danger_mask
                temp_smoke_grid[medium_mask] = self.smoke_grid[medium_mask] * 0.7  # 降低30%影响

            # 使用适中的烟雾权重
            moderate_smoke_weight = max(0.5, smoke_weight * 0.8)  # 不低于0.5
            moderate_traffic_weight = traffic_weight
            moderate_distance_weight = distance_weight * 1.5  # 增加距离权重

            # 归一化
            mod_total = moderate_smoke_weight + moderate_traffic_weight + moderate_distance_weight
            if mod_total > 0:
                moderate_smoke_weight /= mod_total
                moderate_traffic_weight /= mod_total
                moderate_distance_weight /= mod_total

            path, target_exit = self.path_planner.plan_path_for_agent(
                agent.current_pos,
                temp_smoke_grid,
                self.traffic_grid,
                smoke_weight=moderate_smoke_weight,
                traffic_weight=moderate_traffic_weight,
                distance_weight=moderate_distance_weight
            )

            attempt_count += 1

        # 策略4：如果仍然失败，尝试寻找任何可达的路径（最后手段）
        if (not path or len(path) <= 1) and attempt_count < max_attempts:
            self.log_message(f"人员 {agent.id}: 所有策略失败，尝试寻找任何可达路径", "ERROR")

            # 完全忽略烟雾，只考虑障碍物和通行能力
            # 创建只包含障碍物的网格
            obstacle_only_grid = np.zeros_like(self.occupancy_grid, dtype=float)

            # 将障碍物转换为高成本
            obstacle_only_grid[self.occupancy_grid == 1] = 100.0

            # 使用极低烟雾权重
            last_resort_smoke_weight = 0.1
            last_resort_traffic_weight = 0.3
            last_resort_distance_weight = 0.6

            path, target_exit = self.path_planner.plan_path_for_agent(
                agent.current_pos,
                obstacle_only_grid,  # 使用障碍物网格代替烟雾网格
                self.traffic_grid,
                smoke_weight=last_resort_smoke_weight,
                traffic_weight=last_resort_traffic_weight,
                distance_weight=last_resort_distance_weight
            )

            attempt_count += 1

        # 处理规划结果
        if path and len(path) > 1:
            agent.path = path
            agent.target_exit = target_exit
            agent.path_index = 0

            # 计算路径成本
            agent.path_cost = agent.calculate_path_cost(
                self.smoke_grid, self.traffic_grid, self.occupancy_grid
            )

            agent.last_plan_time = self.current_time_step

            # 分析路径质量
            path_smoke_exposure = 0
            path_length = len(path)
            dangerous_steps = 0

            for pos in path:
                y, x = pos
                if 0 <= y < self.smoke_grid.shape[0] and 0 <= x < self.smoke_grid.shape[1]:
                    smoke_val = self.smoke_grid[y, x]
                    path_smoke_exposure += smoke_val
                    if smoke_val > self.safety_threshold * 0.5:
                        dangerous_steps += 1

            avg_path_smoke = path_smoke_exposure / path_length if path_length > 0 else 0
            danger_percentage = (dangerous_steps / path_length) * 100 if path_length > 0 else 0

            # 记录路径质量信息
            quality = "优"
            if danger_percentage > 30:
                quality = "差"
            elif danger_percentage > 10:
                quality = "中"

            log_msg = (f"人员 {agent.id}: 路径规划成功 (策略{attempt_count}) "
                       f"长度={path_length}, 成本={agent.path_cost:.2f}, "
                       f"平均烟雾={avg_path_smoke:.1f}ppm, 危险步数={danger_percentage:.1f}%, 质量={quality}")

            if danger_percentage > 20:
                self.log_message(log_msg, "WARNING")
            else:
                self.log_message(log_msg, "INFO")

            # 如果路径质量很差，记录警告
            if danger_percentage > 40:
                self.log_message(f"人员 {agent.id}: 警告！规划的路径有高风险（{danger_percentage:.1f}%的危险区域）",
                                 "WARNING")

            # 特别处理：如果当前位置危险且路径仍经过危险区域，考虑立即移动
            if current_danger_level >= 2 and path_length > 1:
                # 检查下一步是否安全
                next_y, next_x = path[1]
                if (0 <= next_y < self.smoke_grid.shape[0] and
                        0 <= next_x < self.smoke_grid.shape[1]):
                    next_smoke = self.smoke_grid[next_y, next_x]
                    if next_smoke < current_smoke * 0.7:  # 下一步烟雾显著减少
                        self.log_message(
                            f"人员 {agent.id}: 当前位置危险，下一步将改善（{current_smoke:.1f} -> {next_smoke:.1f} ppm）",
                            "INFO")
                    elif next_smoke > current_smoke * 1.3:  # 下一步烟雾增加
                        self.log_message(
                            f"人员 {agent.id}: 警告！下一步烟雾增加（{current_smoke:.1f} -> {next_smoke:.1f} ppm）",
                            "WARNING")

        else:
            # 规划失败
            log_msg = f"人员 {agent.id}: 路径规划失败，尝试了{attempt_count}种策略"

            # 检查是否被困在危险区域
            if current_danger_level >= 2:
                log_msg += f"，且当前处于危险区域（烟雾={current_smoke:.1f} ppm）"
                self.log_message(log_msg, "ERROR")

                # 如果被困在危险区域，尝试向最近的烟雾减少方向移动
                if self.smoke_grid is not None:
                    # 寻找8个方向中烟雾最低的可行方向
                    best_direction = None
                    best_smoke = float('inf')
                    directions = [(-1, 0), (1, 0), (0, -1), (0, 1),
                                  (-1, -1), (-1, 1), (1, -1), (1, 1)]

                    for dy, dx in directions:
                        ny, nx = y + dy, x + dx
                        if (0 <= ny < self.occupancy_grid.shape[0] and
                                0 <= nx < self.occupancy_grid.shape[1] and
                                self.occupancy_grid[ny, nx] == 0):
                            smoke_val = self.smoke_grid[ny, nx]
                            if smoke_val < best_smoke:
                                best_smoke = smoke_val
                                best_direction = (ny, nx)

                    if best_direction is not None:
                        # 创建紧急逃生路径
                        agent.path = [agent.current_pos, best_direction]
                        agent.path_index = 0
                        agent.target_exit = best_direction
                        agent.last_plan_time = self.current_time_step
                        self.log_message(
                            f"人员 {agent.id}: 创建紧急逃生路径到 {best_direction} (烟雾={best_smoke:.1f} ppm)",
                            "WARNING")
                    else:
                        self.log_message(f"人员 {agent.id}: 无法找到任何逃生方向，可能被困", "ERROR")
            else:
                self.log_message(log_msg, "ERROR")

    def update_statistics(self):
        """更新统计信息"""
        total_agents = len(self.agents)
        escaped_agents = sum(1 for agent in self.agents if agent.escaped)
        dead_agents = sum(1 for agent in self.agents if agent.dead)

        # 计算平均逃生时间
        escape_times = [agent.escape_time for agent in self.agents if agent.escaped]
        avg_escape_time = np.mean(escape_times) if escape_times else 0

        # 计算平均烟雾暴露
        smoke_exposures = [agent.smoke_exposure for agent in self.agents if not agent.dead]
        avg_smoke_exposure = np.mean(smoke_exposures) if smoke_exposures else 0

        # 计算平均路径成本
        path_costs = [agent.path_cost for agent in self.agents if agent.path]
        avg_path_cost = np.mean(path_costs) if path_costs else 0

        # 更新UI
        self.total_agents_label.setText(f"总人数: {total_agents}")
        self.escaped_agents_label.setText(f"已逃生: {escaped_agents}")
        self.dead_agents_label.setText(f"伤亡人数: {dead_agents}")
        self.avg_escape_time_label.setText(f"平均逃生时间: {avg_escape_time:.1f} 步")
        self.avg_smoke_exposure_label.setText(f"平均烟雾暴露: {avg_smoke_exposure:.1f}")
        self.avg_path_cost_label.setText(f"平均路径成本: {avg_path_cost:.2f}")

        # 更新模拟结果
        self.simulation_results = {
            'total_agents': total_agents,
            'escaped_agents': escaped_agents,
            'dead_agents': dead_agents,
            'average_escape_time': avg_escape_time,
            'average_smoke_exposure': avg_smoke_exposure,
            'average_path_cost': avg_path_cost
        }

        # 更新路径规划信息
        self.update_path_info()

    def update_time_display(self):
        """更新时间显示"""
        max_steps = 0
        for source in self.smoke_sources:
            if source.enabled and source.smoke_data is not None:
                max_steps = max(max_steps, len(source.smoke_data))
        for area in self.traffic_areas:
            if area.enabled and area.traffic_data is not None:
                max_steps = max(max_steps, len(area.traffic_data))

        if max_steps > 0:
            self.time_label.setText(f"时间步: {self.current_time_step}/{max_steps}")

    def log_message(self, message, level="INFO"):
        """记录日志消息"""
        timestamp = datetime.now().strftime("%H:%M:%S")

        if level == "WARNING":
            formatted_message = f'<font color="orange">[{timestamp}] {message}</font>'
        elif level == "ERROR":
            formatted_message = f'<font color="red">[{timestamp}] {message}</font>'
        elif level == "SUCCESS":
            formatted_message = f'<font color="green">[{timestamp}] {message}</font>'
        else:
            formatted_message = f'[{timestamp}] {message}'

        # 添加到日志文本框
        self.log_text.append(formatted_message)

        # 滚动到底部
        scrollbar = self.log_text.verticalScrollBar()
        scrollbar.setValue(scrollbar.maximum())

    def diffuse_smoke_for_source(self, source, center_y, center_x, concentration):
        """将烟雾扩散到邻域网格 - 针对单个烟雾源"""
        if source.current_time_step <= 0:
            return

        # 检查是否达到扩散间隔
        diffusion_interval = self.diffusion_interval_slider.value()
        if source.current_time_step % diffusion_interval != 0:
            return

        height, width = source.smoke_grid.shape

        # 8个方向：上下左右 + 对角线
        directions = [
            (-1, 0), (1, 0), (0, -1), (0, 1),  # 上下左右
            (-1, -1), (-1, 1), (1, -1), (1, 1)  # 对角线
        ]

        # 根据扩散速度决定扩散层数
        diffusion_layers = self.diffusion_speed_slider.value()

        for layer in range(diffusion_layers):
            cells_to_diffuse = []

            # 找到所有已到达的网格
            for y in range(height):
                for x in range(width):
                    if source.smoke_front[y, x] != -1:
                        # 检查这个网格是否应该在本时间步扩散
                        if (source.smoke_front[y, x] <= source.current_time_step and
                                (source.current_time_step - source.smoke_front[y, x]) % diffusion_interval == 0):
                            cells_to_diffuse.append((y, x))

            # 如果没有找到需要扩散的网格，从中心点开始
            if not cells_to_diffuse and self.occupancy_grid[center_y, center_x] == 0:
                cells_to_diffuse.append((center_y, center_x))
                if source.smoke_front[center_y, center_x] == -1:
                    source.smoke_front[center_y, center_x] = source.current_time_step

            new_cells = []

            for y, x in cells_to_diffuse:
                # 更新当前网格浓度（根据到达时间）- 只有新浓度大于现有浓度才更新
                if source.smoke_front[y, x] != -1:
                    time_diff = source.current_time_step - source.smoke_front[y, x]
                    if time_diff < len(source.smoke_data):
                        new_concentration = source.smoke_data.iloc[time_diff]['Smoke(ppm)']
                        # 比较：只有当新浓度大于现有浓度时才更新
                        if new_concentration > source.smoke_grid[y, x]:
                            source.smoke_grid[y, x] = new_concentration

                # 向8个方向扩散
                for dy, dx in directions:
                    ny, nx = y + dy, x + dx

                    # 检查边界和障碍物
                    if (0 <= ny < height and 0 <= nx < width and
                            self.occupancy_grid[ny, nx] == 0 and
                            source.smoke_front[ny, nx] == -1):
                        # 标记为已到达（在当前时间步）
                        source.smoke_front[ny, nx] = source.current_time_step
                        new_cells.append((ny, nx))

            if not new_cells:
                break

    def visualize_grid(self):
        """可视化网格、烟雾、通行能力和人员"""
        if self.occupancy_grid is None:
            print("无法可视化: 占用网格为空")
            return

        try:
            self.ax.clear()

            height, width = self.occupancy_grid.shape

            # 1. 创建RGB图像用于显示
            rgb_image = np.ones((height, width, 3))

            # 2. 绘制障碍物（暗红色）
            obstacle_mask = self.occupancy_grid == 1
            rgb_image[obstacle_mask] = [165 / 255, 42 / 255, 42 / 255]

            # 3. 绘制出口（青色）
            if self.exits_mask is not None:
                exit_mask = (self.exits_mask == 1) & ~obstacle_mask
                rgb_image[exit_mask] = [0, 1, 1]

            # 4. 绘制楼梯（蓝色）
            if self.stairs_mask is not None:
                stair_mask = (self.stairs_mask == 1) & ~obstacle_mask
                rgb_image[stair_mask] = [0, 0, 1]

            # 显示背景图像
            self.ax.imshow(rgb_image, interpolation='nearest', alpha=0.7)

            # 5. 先显示通行能力（在烟雾之下，但更明显）
            if self.traffic_grid is not None:
                # 创建通行能力显示图像 - 使用更鲜艳的颜色
                traffic_display = np.zeros((height, width, 4))

                # 定义更鲜艳的通行能力颜色
                traffic_colors = {
                    -1: [0.9, 0.9, 0.9, 0.0],  # 无数据，浅灰色透明
                    0: [0, 1, 0, 0.4],  # 不拥堵，绿色半透明
                    1: [1, 1, 0, 0.5],  # 轻度拥堵，黄色半透明
                    2: [1, 0.65, 0, 0.6],  # 较为拥挤，橙色半透明
                    3: [1, 0, 0, 0.7]  # 重度拥堵，红色半透明
                }

                for y in range(height):
                    for x in range(width):
                        if self.occupancy_grid[y, x] == 0:  # 只显示在可通行区域
                            traffic_level = self.traffic_grid[y, x]
                            traffic_display[y, x] = traffic_colors.get(traffic_level, [0.9, 0.9, 0.9, 0.0])
                        else:
                            traffic_display[y, x] = [0, 0, 0, 0]

                # 显示通行能力 - 在背景之上，烟雾之下
                self.ax.imshow(traffic_display, interpolation='nearest', alpha=0.8)

            # 6. 显示烟雾浓度（使用渐变色）
            if self.smoke_grid is not None:
                max_smoke = self.smoke_grid.max()

                if max_smoke > 0:
                    smoke_normalized = self.smoke_grid / max_smoke
                else:
                    smoke_normalized = np.zeros_like(self.smoke_grid)

                # 创建烟雾显示图像
                smoke_display = np.zeros((height, width, 4))

                for y in range(height):
                    for x in range(width):
                        if self.occupancy_grid[y, x] == 0:  # 只显示在可通行区域
                            smoke_value = smoke_normalized[y, x]
                            if smoke_value > 0:
                                # 根据浓度调整透明度
                                alpha = min(0.8, smoke_value * 0.9)
                                color = self.smoke_cmap(smoke_value)
                                smoke_display[y, x] = [color[0], color[1], color[2], alpha]
                            else:
                                smoke_display[y, x] = [1, 1, 1, 0]
                        else:
                            smoke_display[y, x] = [0, 0, 0, 0]

                # 显示烟雾 - 在通行能力之上
                self.ax.imshow(smoke_display, interpolation='nearest')

            # 7. 绘制人员轨迹（如果启用）
            if self.show_trajectories:
                for agent in self.agents:
                    if agent.trajectory and len(agent.trajectory) > 1:
                        traj_x = [pos[1] for pos in agent.trajectory]
                        traj_y = [pos[0] for pos in agent.trajectory]

                        # 根据人员状态设置轨迹颜色
                        if agent.escaped:
                            color = 'green'
                            alpha = 0.3
                        elif agent.dead:
                            color = 'black'
                            alpha = 0.2
                        else:
                            color = 'red'
                            alpha = 0.4

                        # 绘制轨迹线
                        self.ax.plot(traj_x, traj_y, '-', color=color,
                                     linewidth=1, alpha=alpha)

                        # 绘制轨迹点（每隔5个点绘制一个）
                        if len(traj_x) > 5:
                            for i in range(0, len(traj_x), 5):
                                if i < len(traj_x):
                                    self.ax.plot(traj_x[i], traj_y[i], '.',
                                                 color=color, markersize=2, alpha=0.5)

            # 8. 绘制最终疏散路径（如果启用）
            if self.show_final_paths and not self.is_playing:
                for agent in self.agents:
                    if agent.escaped and agent.escape_trajectory:
                        # 绘制最终逃生路径
                        traj_x = [pos[1] for pos in agent.escape_trajectory]
                        traj_y = [pos[0] for pos in agent.escape_trajectory]

                        # 使用渐变色显示路径
                        if len(traj_x) > 1:
                            # 绘制路径线
                            self.ax.plot(traj_x, traj_y, '-', color=agent.color,
                                         linewidth=2, alpha=0.7, label=f'Agent {agent.id}')

                            # 绘制起点和终点
                            self.ax.plot(traj_x[0], traj_y[0], 'o',
                                         color=agent.color, markersize=8,
                                         markeredgecolor='black', markeredgewidth=1)
                            self.ax.plot(traj_x[-1], traj_y[-1], 's',
                                         color=agent.color, markersize=10,
                                         markeredgecolor='black', markeredgewidth=1)

            # 9. 绘制人员当前位置
            for agent in self.agents:
                y, x = agent.current_pos
                if 0 <= y < height and 0 <= x < width:
                    # 根据人员状态设置颜色
                    if agent.escaped:
                        color = 'green'
                        marker = '^'
                        size = 10
                    elif agent.dead:
                        color = 'black'
                        marker = 'x'
                        size = 12
                    else:
                        # 根据当前位置烟雾浓度调整颜色
                        smoke_level = 0
                        if self.smoke_grid is not None:
                            smoke_level = self.smoke_grid[y, x]

                        if smoke_level > self.safety_threshold:
                            color = 'darkred'  # 危险中的红色
                            marker = 's'  # 方形
                            size = 9
                        elif smoke_level > self.safety_threshold * 0.7:
                            color = 'orange'  # 警告中的橙色
                            marker = 's'
                            size = 9
                        else:
                            color = 'red'  # 安全的红色
                            marker = 'o'
                            size = 8

                    # 绘制人员当前位置
                    self.ax.plot(x, y, marker, markersize=size, color=color,
                                 markeredgecolor='black', markeredgewidth=1, alpha=0.9)

                    # 绘制当前规划路径
                    if agent.path and len(agent.path) > 1:
                        path_x = [pos[1] for pos in agent.path]
                        path_y = [pos[0] for pos in agent.path]

                        # 根据人员状态设置路径透明度
                        if agent.escaped:
                            alpha = 0.3
                            linewidth = 1
                        elif agent.dead:
                            alpha = 0.2
                            linewidth = 0.5
                        else:
                            alpha = 0.6
                            linewidth = 1.5

                        self.ax.plot(path_x, path_y, '-', color=agent.color,
                                     linewidth=linewidth, alpha=alpha)

                        # 绘制当前路径段
                        if agent.path_index < len(agent.path) - 1:
                            current_x = [agent.current_pos[1], agent.path[agent.path_index + 1][1]]
                            current_y = [agent.current_pos[0], agent.path[agent.path_index + 1][0]]
                            self.ax.plot(current_x, current_y, '--', color='yellow',
                                         linewidth=2, alpha=0.8)

            # 10. 绘制烟雾源
            for source in self.smoke_sources:
                if source.enabled:
                    cy, cx = source.center
                    if 0 <= cy < height and 0 <= cx < width:
                        # 绘制烟雾源中心
                        self.ax.plot(cx, cy, '*', markersize=12,
                                     color=source.color, markeredgecolor='black',
                                     markeredgewidth=1, alpha=0.9)

                        # 绘制烟雾源影响范围
                        if source.smoke_grid is not None:
                            # 找到有烟雾的网格
                            smoke_cells = np.where(source.smoke_grid > 0)
                            if len(smoke_cells[0]) > 0:
                                # 绘制外轮廓
                                ys, xs = smoke_cells
                                self.ax.scatter(xs, ys, s=1, color=source.color, alpha=0.1)

            # 11. 绘制通行区域边界
            for area in self.traffic_areas:
                if area.enabled and area.mask is not None:
                    # 找到区域的边界
                    from scipy import ndimage
                    structure = ndimage.generate_binary_structure(2, 2)
                    eroded = ndimage.binary_erosion(area.mask, structure)
                    boundary = area.mask & ~eroded

                    # 绘制边界
                    boundary_y, boundary_x = np.where(boundary)
                    if len(boundary_y) > 0:
                        self.ax.scatter(boundary_x, boundary_y, s=5,
                                        color=area.color, alpha=0.6, marker='s')

            # 12. 设置图表属性
            self.ax.set_xlim(-0.5, width - 0.5)
            self.ax.set_ylim(height - 0.5, -0.5)
            self.ax.set_xlabel('X坐标 (网格列)')
            self.ax.set_ylabel('Y坐标 (网格行)')

            # 添加标题
            if self.is_playing:
                status = "模拟运行中"
            else:
                status = "模拟暂停"

            # 统计信息
            smoke_cells = np.sum(self.smoke_grid > 0) if self.smoke_grid is not None else 0
            traffic_cells = np.sum(self.traffic_grid >= 0) if self.traffic_grid is not None else 0

            title = f'火灾烟雾扩散与人员疏散路径规划 - {status}\n'
            title += f'网格尺寸: {width}×{height} | 时间步: {self.current_time_step}\n'
            title += f'烟雾源: {len(self.smoke_sources)}个 | 通行区域: {len(self.traffic_areas)}个 | 人员: {len(self.agents)}个\n'
            title += f'烟雾网格: {smoke_cells} | 通行网格: {traffic_cells}'

            # 添加显示状态
            if self.show_trajectories:
                title += " | 显示轨迹"
            if self.show_final_paths and not self.is_playing:
                title += " | 显示最终路径"

            self.ax.set_title(title, fontsize=11, fontweight='bold')

            # 调整布局
            self.figure.tight_layout(rect=[0, 0, 0.85, 1])

            # 强制刷新画布
            self.canvas.draw()
            QApplication.processEvents()

        except Exception as e:
            print(f"可视化失败: {e}")
            traceback.print_exc()

    def on_canvas_click(self, event):
        """处理matplotlib画布点击事件"""
        if event.inaxes != self.ax:
            return

        if event.button == 1:  # 左键
            grid_x = int(round(event.xdata))
            grid_y = int(round(event.ydata))

            if self.center_selection_mode:
                # 中心点选择模式
                if (0 <= grid_y < self.occupancy_grid.shape[0] and
                        0 <= grid_x < self.occupancy_grid.shape[1] and
                        self.occupancy_grid[grid_y, grid_x] == 0):

                    # 更新选中的烟雾源中心
                    if self.selected_source_id is not None:
                        self.x_spin.setValue(grid_x)
                        self.y_spin.setValue(grid_y)

                    # 退出中心点选择模式
                    self.center_selection_mode = False
                    self.select_center_btn.setStyleSheet("")
                    self.statusBar().showMessage("中心点选择完成")
                else:
                    self.statusBar().showMessage('错误：不能在障碍物上选择中心点')

            elif self.area_selection_mode:
                # 区域选择模式：添加点
                if (0 <= grid_y < self.occupancy_grid.shape[0] and
                        0 <= grid_x < self.occupancy_grid.shape[1] and
                        self.occupancy_grid[grid_y, grid_x] == 0):

                    self.area_selection_points.append((grid_x, grid_y))
                    self.statusBar().showMessage(
                        f"添加点 ({grid_x}, {grid_y})，已选择 {len(self.area_selection_points)} 个点")
                    self.visualize_grid()
                else:
                    self.statusBar().showMessage('错误：不能在障碍物上选择点')

            elif self.agent_spawn_mode:
                # 手动放置人员模式
                if (0 <= grid_y < self.occupancy_grid.shape[0] and
                        0 <= grid_x < self.occupancy_grid.shape[1] and
                        self.occupancy_grid[grid_y, grid_x] == 0):

                    # 创建新人员
                    agent = Agent(self.next_agent_id, (grid_y, grid_x))
                    self.agents.append(agent)
                    self.next_agent_id += 1

                    # 更新UI
                    self.update_agents_list()
                    self.update_statistics()
                    self.update_path_info()

                    # 可视化更新
                    self.visualize_grid()

                    self.statusBar().showMessage(f'添加人员 {agent.id} 在 ({grid_x}, {grid_y})')
                else:
                    self.statusBar().showMessage('错误：不能在障碍物上放置人员')

        elif event.button == 3:  # 右键
            if self.area_selection_mode:
                # 完成区域选择
                self.finish_area_selection()

    def on_canvas_motion(self, event):
        """处理matplotlib画布鼠标移动事件"""
        pass

    def on_canvas_release(self, event):
        """处理matplotlib画布鼠标释放事件"""
        pass

    def update_diffusion_speed(self, value):
        """更新扩散速度"""
        self.diffusion_speed_label.setText(f"{value}层/步")

    def update_diffusion_interval(self, value):
        """更新扩散间隔"""
        self.diffusion_interval_label.setText(f"{value}步/次")

    def update_simulation_speed(self):
        """更新模拟速度"""
        self.simulation_speed = self.speed_slider.value()
        if self.is_playing:
            self.simulation_timer.setInterval(self.simulation_speed)

    def go_to_timestep(self, step):
        """跳转到指定时间步"""
        max_steps = 0
        for source in self.smoke_sources:
            if source.enabled and source.smoke_data is not None:
                max_steps = max(max_steps, len(source.smoke_data))
        for area in self.traffic_areas:
            if area.enabled and area.traffic_data is not None:
                max_steps = max(max_steps, len(area.traffic_data))

        if max_steps == 0 or step == self.current_time_step:
            return

        # 暂停模拟
        self.pause_simulation()

        # 重置模拟到指定步骤
        self.reset_simulation()

        # 执行到指定步骤
        for i in range(min(step, max_steps)):
            self.update_simulation()

        self.visualize_grid()
        self.update_path_info()

    def reset_simulation(self):
        """重置模拟"""
        self.current_time_step = 0
        self.smoke_grid = np.zeros_like(self.occupancy_grid, dtype=float)
        self.traffic_grid = np.full_like(self.occupancy_grid, -1, dtype=int)
        self.concentration_history = {}

        # 重置每个烟雾源
        for source in self.smoke_sources:
            source.current_time_step = 0
            source.smoke_grid = np.zeros_like(self.occupancy_grid, dtype=float)
            source.smoke_front = np.full_like(self.occupancy_grid, -1, dtype=int)

        # 重置每个通行区域
        for area in self.traffic_areas:
            area.current_time_step = 0
            if area.mask is not None and area.traffic_data is not None:
                # 重新初始化通行能力
                area.traffic_grid = np.full_like(self.occupancy_grid, -1, dtype=int)
                initial_level = area.update_traffic(0)
                if initial_level is not None:
                    area.traffic_grid[area.mask] = initial_level

        # 重置每个人员
        for agent in self.agents:
            agent.current_pos = agent.start_pos
            agent.escaped = False
            agent.dead = False
            agent.smoke_exposure = 0.0
            agent.escape_time = None
            agent.path_index = 0
            agent.path_cost = 0
            agent.stuck_time = 0
            agent.last_plan_time = 0
            agent.trajectory = [agent.start_pos]  # 重置轨迹
            agent.escape_trajectory = []  # 清空逃生路径

        # 重新计算总网格
        self.recalculate_total_smoke_grid()
        self.recalculate_total_traffic_grid()

        self.pause_simulation()
        self.play_btn.setText("▶ 开始模拟")

        self.time_slider.setValue(0)
        self.visualize_grid()
        self.update_time_display()
        self.update_statistics()
        self.update_path_info()

        self.statusBar().showMessage('模拟已重置')
        self.log_message("模拟已重置")

    def export_simulation_results(self):
        """导出模拟结果"""
        try:
            # 选择保存文件
            file_path, _ = QFileDialog.getSaveFileName(
                self, "保存模拟结果", "", "CSV Files (*.csv);;All Files (*)"
            )

            if file_path:
                # 创建结果数据
                results_data = []

                # 整体统计
                results_data.append(["模拟统计", ""])
                results_data.append(["总人数", self.simulation_results['total_agents']])
                results_data.append(["已逃生人数", self.simulation_results['escaped_agents']])
                results_data.append(["伤亡人数", self.simulation_results['dead_agents']])
                results_data.append(["平均逃生时间", f"{self.simulation_results['average_escape_time']:.2f}"])
                results_data.append(["平均烟雾暴露", f"{self.simulation_results['average_smoke_exposure']:.2f}"])
                results_data.append(["平均路径成本", f"{self.simulation_results['average_path_cost']:.2f}"])
                results_data.append(["", ""])

                # 烟雾源信息
                results_data.append(["烟雾源信息", ""])
                for source in self.smoke_sources:
                    results_data.append([f"烟雾源 {source.id}", f"位置: ({source.center[1]}, {source.center[0]})"])
                results_data.append(["", ""])

                # 人员详细信息
                results_data.append(["人员详细信息", ""])
                results_data.append(["ID", "状态", "起点位置", "终点位置", "烟雾暴露", "路径成本", "逃生时间"])

                for agent in self.agents:
                    if agent.escaped:
                        status = "已逃生"
                    elif agent.dead:
                        status = "伤亡"
                    else:
                        status = "未逃生"

                    start_pos = f"({agent.start_pos[1]}, {agent.start_pos[0]})"
                    current_pos = f"({agent.current_pos[1]}, {agent.current_pos[0]})"

                    escape_time = agent.escape_time if agent.escape_time is not None else "N/A"

                    results_data.append([
                        agent.id, status, start_pos, current_pos,
                        f"{agent.smoke_exposure:.2f}", f"{agent.path_cost:.2f}", escape_time
                    ])

                # 写入CSV文件
                with open(file_path, 'w', newline='', encoding='utf-8') as f:
                    for row in results_data:
                        f.write(','.join([str(item) for item in row]) + '\n')

                self.statusBar().showMessage(f'模拟结果已导出到: {file_path}')
                self.log_message(f"模拟结果已导出到: {file_path}", "SUCCESS")

        except Exception as e:
            error_msg = f"导出模拟结果失败: {e}"
            QMessageBox.critical(self, "导出错误", error_msg)
            self.log_message(error_msg, "ERROR")

    def export_paths_data(self):
        """导出路径数据"""
        try:
            # 选择保存文件
            file_path, _ = QFileDialog.getSaveFileName(
                self, "保存路径数据", "", "CSV Files (*.csv);;All Files (*)"
            )

            if file_path:
                # 创建路径数据
                paths_data = []
                paths_data.append(["人员ID", "路径点序号", "X坐标", "Y坐标"])

                for agent in self.agents:
                    if agent.path:
                        for i, pos in enumerate(agent.path):
                            y, x = pos
                            paths_data.append([agent.id, i, x, y])

                # 写入CSV文件
                with open(file_path, 'w', newline='', encoding='utf-8') as f:
                    for row in paths_data:
                        f.write(','.join([str(item) for item in row]) + '\n')

                self.statusBar().showMessage(f'路径数据已导出到: {file_path}')
                self.log_message(f"路径数据已导出到: {file_path}", "SUCCESS")

        except Exception as e:
            error_msg = f"导出路径数据失败: {e}"
            QMessageBox.critical(self, "导出错误", error_msg)
            self.log_message(error_msg, "ERROR")

    def export_trajectories_data(self):
        """导出人员轨迹数据"""
        try:
            # 选择保存文件
            file_path, _ = QFileDialog.getSaveFileName(
                self, "保存轨迹数据", "", "CSV Files (*.csv);;All Files (*)"
            )

            if file_path:
                # 创建轨迹数据
                trajectories_data = []
                trajectories_data.append(["人员ID", "时间步", "X坐标", "Y坐标", "状态"])

                # 收集所有时间步的最大值
                max_time_step = 0
                for agent in self.agents:
                    if agent.trajectory:
                        max_time_step = max(max_time_step, len(agent.trajectory) - 1)

                # 为每个时间步记录所有人员的位置
                for time_step in range(max_time_step + 1):
                    for agent in self.agents:
                        if time_step < len(agent.trajectory):
                            y, x = agent.trajectory[time_step]

                            # 确定该时间步的状态
                            status = ""
                            if agent.escaped:
                                # 如果已经逃生，检查是否在这个时间步之前就逃生了
                                if agent.escape_time and time_step >= agent.escape_time:
                                    status = "已逃生"
                                else:
                                    status = "逃生中"
                            elif agent.dead:
                                # 如果已经死亡，检查是否在这个时间步之前就死亡了
                                # 这里简化处理，实际应该记录死亡时间
                                status = "已死亡"
                            else:
                                status = "移动中"

                            trajectories_data.append([agent.id, time_step, x, y, status])
                        else:
                            # 如果轨迹长度不足，使用最后一个位置
                            if agent.trajectory:
                                y, x = agent.trajectory[-1]
                                status = "轨迹结束"
                                trajectories_data.append([agent.id, time_step, x, y, status])

                # 写入CSV文件
                with open(file_path, 'w', newline='', encoding='utf-8') as f:
                    for row in trajectories_data:
                        f.write(','.join([str(item) for item in row]) + '\n')

                self.statusBar().showMessage(f'轨迹数据已导出到: {file_path}')
                self.log_message(f"轨迹数据已导出到: {file_path}，包含{len(self.agents)}人，{max_time_step + 1}时间步",
                                 "SUCCESS")

        except Exception as e:
            error_msg = f"导出轨迹数据失败: {e}"
            QMessageBox.critical(self, "导出错误", error_msg)
            self.log_message(error_msg, "ERROR")

    def closeEvent(self, event):
        """关闭窗口时停止计时器"""
        if self.is_playing:
            self.simulation_timer.stop()
        event.accept()

    def load_traffic_csv(self, csv_path):
        """加载通行能力CSV数据"""
        print(f"加载通行能力CSV数据: {csv_path}")

        if not os.path.exists(csv_path):
            raise FileNotFoundError(f"未找到文件: {csv_path}")

        traffic_data = pd.read_csv(csv_path)

        # 确保有PersonnelDensity列
        if 'PersonnelDensity' not in traffic_data.columns:
            raise ValueError(f"CSV文件必须包含'PersonnelDensity'列: {csv_path}")

        # 添加时间步列
        traffic_data['Timestep'] = range(len(traffic_data))

        return traffic_data

    def add_traffic_csv_file(self):
        """添加新的通行CSV文件"""
        file_path, _ = QFileDialog.getOpenFileName(
            self, "选择通行能力CSV文件", "", "CSV Files (*.csv);;All Files (*)"
        )

        if file_path:
            try:
                # 加载CSV数据
                traffic_data = self.load_traffic_csv(file_path)

                # 添加到组合框
                csv_name = os.path.basename(file_path)

                # 检查是否已经存在
                if csv_name not in [self.traffic_csv_combo.itemText(i) for i in range(self.traffic_csv_combo.count())]:
                    self.traffic_csv_combo.addItem(csv_name)

                # 更新选中的区域
                if self.selected_traffic_area_id is not None:
                    for area in self.traffic_areas:
                        if area.id == self.selected_traffic_area_id:
                            area.traffic_data = traffic_data
                            area.csv_path = file_path
                            # 初始化通行能力网格
                            if area.mask is not None:
                                if area.traffic_grid is None:
                                    area.traffic_grid = np.full_like(self.occupancy_grid, -1, dtype=int)
                                # 设置初始通行能力
                                initial_level = area.update_traffic(0)
                                if initial_level is not None:
                                    area.traffic_grid[area.mask] = initial_level
                            break

                    # 重新计算总通行能力网格
                    self.recalculate_total_traffic_grid()

                    # 选择新添加的CSV文件
                    self.traffic_csv_combo.setCurrentText(csv_name)

                    # 更新区域信息
                    self.select_traffic_area_by_id(self.selected_traffic_area_id)

                self.statusBar().showMessage(f"添加通行CSV文件: {csv_name}")
                self.log_message(f"添加通行CSV文件: {csv_name}", "SUCCESS")

            except Exception as e:
                error_msg = f"加载CSV文件失败: {e}"
                QMessageBox.warning(self, "警告", error_msg)
                self.log_message(error_msg, "ERROR")

    def update_selected_traffic_csv(self):
        """更新选中通行区域的CSV文件"""
        if self.selected_traffic_area_id is None:
            return

        # 获取选中的CSV文件
        selected_csv = self.traffic_csv_combo.currentText()

        if selected_csv == "未选择":
            # 清除数据
            for area in self.traffic_areas:
                if area.id == self.selected_traffic_area_id:
                    area.traffic_data = None
                    area.csv_path = None
                    area.traffic_grid = np.full_like(self.occupancy_grid, -1,
                                                     dtype=int) if area.mask is not None else None
                    break
        else:
            # 查找对应的CSV文件路径
            csv_path = None
            # 首先在当前目录查找
            if os.path.exists(selected_csv):
                csv_path = selected_csv
            # 如果不是完整路径，可能是文件名
            elif os.path.exists(os.path.join(os.path.dirname(self.SMOKE_CSV_PATH), selected_csv)):
                csv_path = os.path.join(os.path.dirname(self.SMOKE_CSV_PATH), selected_csv)

            if csv_path:
                try:
                    # 加载CSV数据
                    traffic_data = self.load_traffic_csv(csv_path)
                    # 更新区域
                    for area in self.traffic_areas:
                        if area.id == self.selected_traffic_area_id:
                            area.traffic_data = traffic_data
                            area.csv_path = csv_path
                            # 初始化通行能力网格
                            if area.mask is not None:
                                if area.traffic_grid is None:
                                    area.traffic_grid = np.full_like(self.occupancy_grid, -1, dtype=int)
                                # 设置初始通行能力
                                initial_level = area.update_traffic(0)
                                if initial_level is not None:
                                    area.traffic_grid[area.mask] = initial_level
                            break

                    # 重新计算总通行能力网格
                    self.recalculate_total_traffic_grid()

                except Exception as e:
                    QMessageBox.warning(self, "警告", f"加载CSV文件失败: {e}")

        # 更新区域信息
        self.select_traffic_area_by_id(self.selected_traffic_area_id)

        # 重置模拟
        self.reset_simulation()

    def recalculate_total_traffic_grid(self):
        """重新计算总通行能力网格"""
        if self.occupancy_grid is None:
            return

        # 重置总通行能力网格为-1（无数据）
        self.traffic_grid = np.full_like(self.occupancy_grid, -1, dtype=int)

        # 叠加所有启用状态的通行区域，使用后添加的覆盖先添加的
        for area in self.traffic_areas:
            if area.enabled and area.mask is not None and area.traffic_grid is not None:
                # 只更新该区域的网格
                self.traffic_grid[area.mask] = area.traffic_grid[area.mask]

    def add_smoke_csv_file(self):
        """添加新的烟雾CSV文件"""
        file_path, _ = QFileDialog.getOpenFileName(
            self, "选择烟雾CSV文件", "", "CSV Files (*.csv);;All Files (*)"
        )

        if file_path:
            try:
                # 加载CSV数据
                smoke_data = self.load_smoke_csv(file_path)

                # 缓存CSV数据
                self.csv_files_cache[file_path] = smoke_data

                # 添加到组合框
                csv_name = os.path.basename(file_path)

                # 检查是否已经存在
                if csv_name not in [self.csv_combo.itemText(i) for i in range(self.csv_combo.count())]:
                    self.csv_combo.addItem(csv_name)

                # 选择新添加的文件
                self.csv_combo.setCurrentText(csv_name)

                # 如果有选中的烟雾源，更新其数据
                if self.selected_source_id is not None:
                    self.update_selected_source_csv()

                self.statusBar().showMessage(f"添加烟雾CSV文件: {csv_name}")
                self.log_message(f"添加烟雾CSV文件: {csv_name}", "SUCCESS")

            except Exception as e:
                error_msg = f"加载烟雾CSV文件失败: {e}"
                QMessageBox.warning(self, "警告", error_msg)
                self.log_message(error_msg, "ERROR")


def main():
    """主函数"""
    print("=" * 50)
    print("综合疏散模拟系统启动")
    print("=" * 50)

    try:
        app = QApplication(sys.argv)
        print("QApplication创建成功")

        # 设置应用样式
        app.setStyle('Fusion')

        # 设置应用字体
        font = QFont("Arial", 9)
        app.setFont(font)

        # 创建并显示主窗口
        print("正在创建主窗口...")
        window = EvacuationSimulationSystem()
        print("主窗口创建成功")

        # 显示窗口
        window.show()
        window.raise_()
        window.activateWindow()
        print("主窗口显示成功")

        # 打印窗口信息
        print(f"窗口尺寸: {window.width()}x{window.height()}")
        print(f"窗口位置: {window.x()}, {window.y()}")

        print("=" * 50)
        print("系统启动完成，进入事件循环...")
        print("=" * 50)

        # 启动事件循环
        ret = app.exec_()
        print(f"应用程序退出，返回码: {ret}")
        sys.exit(ret)

    except Exception as e:
        print(f"程序启动失败: {e}")
        traceback.print_exc()
        input("按回车键退出...")


if __name__ == '__main__':
    main()