import numpy as np
import random
import matplotlib.pyplot as plt
import torch
from collections import deque
import math
import multiprocessing as mp

class DummyGorgeEnv:
    def __init__(self, usr_conf, env_id=0, **kwargs):
        self.log_events = bool((usr_conf or {}).get("log_events", False))
        self.width = 64
        self.height = 64
        self.usr_conf = usr_conf
        self.env_id = env_id
        self.episode_idx = 0  # 当前环境已进行的回合数
        self.global_steps = 0
        self.position = [0, 0]
        self.end = [0, 0]
        self.treasure_positions = []
        self.treasure_status = [0] * 10
        self.steps = 0
        self.max_steps = 2000
        self.total_score = 0
        self.memory_map = np.zeros((self.width, self.height), dtype=float)
        self.trajectory = []
        self.target_box = None  # 当前锁定的目标宝箱位置
        self.best_tid = None
        self.curriculum_phase = 2  # 课程学习阶段：1为第一阶段，2为第二阶段
        self.alive_boxes = []
        self.treasure_total = 0

        # 64x64障碍地图（1表示障碍，0表示空地）
        self.obstacle_map = np.array([[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
 [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
 [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
 [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
 [1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
 [1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
 [1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
 [1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1],
 [1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1],
 [1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1],
 [1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1],
 [1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1],
 [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1],
 [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1],
 [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1],
 [1, 1, 1, 1, 1, 1, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1],
 [1, 1, 1, 1, 1, 1, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1],
 [1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1],
 [1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1],
 [1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1],
 [1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1],
 [1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1],
 [1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1],
 [1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1],
 [1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1],
 [1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1],
 [1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1],
 [1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1],
 [1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1],
 [1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1],
 [1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1],
 [1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1],
 [1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
 [1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
 [1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
 [1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
 [1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
 [1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
 [1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
 [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
 [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
 [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
 [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
 [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
 [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
 [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
 [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
 [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
 [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
 [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
 [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
 [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
 [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
 [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
 [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
 [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
 [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
 [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
 [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
 [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
 [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
 [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
 [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
 [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]])
        self.default_start = [54, 28]
        self.default_end = [8, 10]
        self.treasure_all_positions = [[49, 19], [35, 9], [19, 9], [18, 42], [40, 32], [7, 49], [5, 35], [8, 23], [29, 41], [22, 54]]
        self.dis_map = np.load("dis_map.npy", allow_pickle=True)

        self.task_id = int(kwargs.get("task_id", 1))
        # 保存一份基准障碍，用于任务3每回合重置后再叠加扰动
        self.obstacle_base = self.obstacle_map.copy()

    def _random_free_cell(self):
        # 在空地随机采样一个格子（避开障碍）
        while True:
            y = random.randint(0, self.height - 1)
            x = random.randint(0, self.width - 1)
            if self.obstacle_map[y, x] == 0:
                return [y, x]

    def _random_unique_cells(self, n, banned=None):
        # 采样 n 个互不重复的空地格子，避开 banned（例如起点/终点/已有宝箱）
        banned = set(tuple(p) for p in (banned or []))
        out = []
        guard = 0
        while len(out) < n and guard < n * 200:  # 防死循环
            p = self._random_free_cell()
            tp = tuple(p)
            if tp in banned:
                guard += 1
                continue
            banned.add(tp)
            out.append(p)
        return out

    def get_obs_auto(self):
        """
        自动根据 task_id 选择观测函数：
        - task_id == 1: 使用全局观测 get_obs()
        - task_id != 1: 使用局部观测 get_obs_local()
        返回值保持与 get_obs / get_obs_local 完全一致：(maps, tokens, masks)
        """
        tid = getattr(self, "task_id", 1)
        if tid == 1:
            return self.get_obs()
        else:
            return self.get_obs_local()

    def _apply_obstacle_variant(self, coords):
        base = self.obstacle_base.copy()
        for (x, y) in coords:
            if 0 <= x < self.width and 0 <= y < self.height:
                base[x, y] = 1
        self.obstacle_map = base

    def _task3_obstacle_variants(self):
        """
        返回若干“候选封堵方案”，每个方案是一个待置障的坐标列表。
        你可根据地图实际通道把这些坐标挪一挪；也可以写成矩形生成器。
        """
        v = []
        # 方案A：左侧环与中环之间的“竖向细通道”加闸
        v.append([(x, 14) for x in range(22, 26)])
        # 方案B：中环与右侧大环之间的“竖向细通道”加闸
        v.append([(x, 27) for x in range(23, 29)])
        # 方案C：上中通道的一处“横向口”加闸
        v.append([(31, y) for y in range(19, 23)])
        return v

    def _log(self, msg):
        # 带环境 id 与进程名，避免串日志
        pname = mp.current_process().name
        print(f"[E{self.env_id}|{pname}] {msg}", flush=True)

    def _neighbors(self, x, y):
        # 4-连通，障碍=1、可行=0；obstacle_map 为 [H,W] => 索引 [y][x]
        for nx, ny in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
            if 0 <= nx < self.width and 0 <= ny < self.height and self.obstacle_map[nx][ny] == 0:
                yield nx, ny

    def _bfs_from(self, tx, ty):
        """从目标点 (tx,ty) 出发做 BFS，返回 shape [W,H] 的最短步数图；按 [x,y] 存，方便后面 self.dis_map[x,y,ch] 使用"""
        dist = np.full((self.width, self.height), np.inf, dtype=np.float32)
        if 0 <= tx < self.width and 0 <= ty < self.height and self.obstacle_map[tx][ty] == 0:
            q = deque([(tx, ty)])
            dist[tx, ty] = 0.0
            while q:
                x, y = q.popleft()
                nd = dist[x, y] + 1.0
                for nx, ny in self._neighbors(x, y):
                    if nd < dist[nx, ny]:
                        dist[nx, ny] = nd
                        q.append((nx, ny))
        return dist  # [W,H]

    def _rebuild_dis_map(self):
        """
        用“本回合宝箱坐标 + 终点坐标”重建 dis_map，形状 [W,H, K+1]，
        通道 0..K-1 对应 treasure_all_positions 的顺序，最后一维是终点。
        """
        # 若你后面要做宝箱坐标随机化，可把 treasures_this_episode 改成那份列表；当前用固定表即可
        treasures = getattr(self, "treasures_this_episode", None)
        if treasures is None:
            treasures = [list(p) for p in self.treasure_all_positions]

        chs = [self._bfs_from(tx, ty) for (tx, ty) in treasures]  # 每个宝箱一张距离图
        chs.append(self._bfs_from(self.end[0], self.end[1]))  # 终点一张距离图（放最后）
        self.dis_map = np.stack(chs, axis=2)  # [W,H,K+1]

    def _is_free(self, x, y):
        return (0 <= x < self.width) and (0 <= y < self.height) and (self.obstacle_map[x, y] == 0)

    def _reach(self, sx, sy):
        """从 (sx,sy) BFS，返回可达布尔图"""
        vis = np.zeros((self.width, self.height), dtype=np.uint8)
        if not self._is_free(sx, sy):
            return vis
        from collections import deque
        q = deque([(sx, sy)])
        vis[sx, sy] = 1
        while q:
            x, y = q.popleft()
            for nx, ny in self._neighbors(x, y):
                if not vis[nx, ny]:
                    vis[nx, ny] = 1
                    q.append((nx, ny))
        return vis

    def _relocate_if_blocked(self, p):
        """若点落在障碍上，尝试就近挪动；实在不行全局重采"""
        x, y = p
        if self._is_free(x, y):
            return p
        for radius in range(1, 6):
            for dx in range(-radius, radius + 1):
                for dy in range(-radius, radius + 1):
                    xx, yy = x + dx, y + dy
                    if self._is_free(xx, yy):
                        return [xx, yy]
        # 兜底：全图重采
        while True:
            xx = random.randint(1, self.width - 2)
            yy = random.randint(1, self.height - 2)
            if self._is_free(xx, yy):
                return [xx, yy]

    def render(self):
        self.render_trajectory()

    def reset(self, usr_conf=None):
        self.usr_conf = usr_conf or self.usr_conf
        self.steps = 0
        self.total_score = 0
        self.memory_map[:] = 0
        self.trajectory = []
        self.target_box = None
        self.best_tid = None
        self.episode_idx += 1
        self.total_score = 0.0
        self.collected_prev = 0

        diy = self.usr_conf.get("diy", {}) if self.usr_conf else {}

        # ========== 任务3：随机障碍 ==========
        if getattr(self, "task_id", 1) == 3:
            variants = self._task3_obstacle_variants()
            coords = random.choice(variants)
            self._apply_obstacle_variant(coords)
        else:
            # 任务1/2用基图
            self.obstacle_map = self.obstacle_base.copy()

        def _rand_free():
            # 从地图上随机挑一个非障碍点（注意索引顺序与障碍图一致）
            while True:
                x = random.randint(1, self.width - 2)
                y = random.randint(1, self.height - 2)
                if self.obstacle_map[x][y] == 0:
                    return [x, y]

        def _rand_k_unique_free(k, banned=None):
            # 采样 k 个互不重复的空地点，避开 banned
            banned = set(tuple(p) for p in (banned or []))
            out = []
            guard = 0
            while len(out) < k and guard < k * 300:
                p = _rand_free()
                tp = tuple(p)
                if tp in banned:
                    guard += 1
                    continue
                banned.add(tp)
                out.append(p)
            return out

        # 覆盖 max_steps（你已有逻辑保留）
        if "max_step" in diy:
            self.max_steps = diy["max_step"]

        # 起终点：支持随机或固定
        if diy.get("start_end_random", 0) == 1:
            self.position = _rand_free()
            # 终点与起点不同
            self.end = _rand_k_unique_free(1, banned=[self.position])[0]
        else:
            self.position = diy.get("start", self.default_start)
            self.end = diy.get("end", self.default_end)

        # ---------【宝箱生成逻辑（改动点）】---------
        # 说明：保证每回合都有“10个宝箱坐标位”，以匹配模型 token 维度（起点+10宝箱+终点=12）:contentReference[oaicite:4]{index=4}
        TREASURE_SLOTS = 10

        if diy.get("treasure_random", 0) == 1:
            # 1) 先随机出 10 个互不重叠、且不与起终点冲突的宝箱“坐标”
            rand_positions = _rand_k_unique_free(
                TREASURE_SLOTS,
                banned=[self.position, self.end]
            )
            self.treasure_all_positions = [list(p) for p in rand_positions]

            # 2) 再随机决定本回合启用多少个（数量范围）
            nmin = int(diy.get("treasure_num_min", diy.get("treasure_num", TREASURE_SLOTS)))
            nmax = int(diy.get("treasure_num_max", diy.get("treasure_num", TREASURE_SLOTS)))
            if nmax < nmin:
                nmax = nmin
            num = min(random.randint(nmin, nmax), TREASURE_SLOTS)

            # 3) 构造启用状态
            self.treasure_status = [0] * TREASURE_SLOTS
            enable_ids = random.sample(range(TREASURE_SLOTS), num)
            for i in enable_ids:
                self.treasure_status[i] = 1
            self.treasure_total = num

        else:
            # 固定模式：沿用固定坐标表，只按 treasure_id 选择启用
            # 若你有 self.treasure_all_positions 的默认表，保持不变；只改启用状态
            self.treasure_status = [0] * len(self.treasure_all_positions)
            for i in diy.get("treasure_id", []):
                if 0 <= i < len(self.treasure_all_positions):
                    self.treasure_status[i] = 1
            self.treasure_total = int(sum(self.treasure_status))
        # ---------【宝箱生成结束】---------

        # 记录本回合的宝箱坐标快照（可视化等）
        self.treasures_this_episode = [list(p) for p in self.treasure_all_positions]

        # ========== 统一重建 dis_map ==========
        self._rebuild_dis_map()

        # 设置目标宝箱为离起点最近的一个（仅在宝箱存在时）
        self.alive_boxes = [
            tpos for tid, tpos in enumerate(self.treasure_all_positions)
            if self.treasure_status[tid] == 1
        ]
        if self.alive_boxes:
            x_now, y_now = self.position  # 当前起点
            min_dis = float('inf')
            self.best_tid = None
            for tid, pos in enumerate(self.treasure_all_positions):
                if self.treasure_status[tid] == 1:
                    d = self.dis_map[x_now][y_now][tid]
                    if np.isfinite(d) and d < min_dis:
                        min_dis = d
                        self.best_tid = tid
            if self.best_tid is not None:
                self.target_box = self.treasure_all_positions[self.best_tid]
        else:
            self.target_box = self.end
            self.best_tid = -1

        # 起点加入轨迹记录
        self.trajectory.append(tuple(self.position))

        return self.get_obs_auto()

    def get_obs(self):
        """
        返回两个张量：
        map_input: torch.Tensor of shape [4,5,5]
        token_input: torch.Tensor of shape [T,3]
        """
        x, y = self.position
        # 构造 token 序列
        tokens = []
        token_mask = []
        # 当前坐标 token
        tokens.append([x/63, y/63, 0.0])
        token_mask.append(1)
        # 宝箱 token（前10个）
        for i, (tx, ty) in enumerate(self.treasure_all_positions[:10]):
            if self.treasure_status[i] == 1:
                dx, dy = (tx - x) / 63, (ty - y) / 63
                d = self.dis_map[x, y][i] / 103
                tokens.append([dx, dy, d])
                token_mask.append(1)
            else:
                tokens.append([-1.0, -1.0, -1.0])
                token_mask.append(0)
        # 终点 token
        dx_e, dy_e = (self.end[0] - x) / 63, (self.end[1] - y) / 63
        d_e = self.dis_map[x, y][-1] / 103
        tokens.append([dx_e, dy_e, d_e])
        token_mask.append(1)
        '''
        # 枚举前10个宝箱中仍存在的索引
        alive_ids = [i for i in range(10) if self.treasure_status[i] == 1]
        if not alive_ids:
            # 无活宝箱，使用终点
            tokens.append([dx_e, dy_e, d_e])
        else:
            # 选择距离当前位置最近的宝箱
            min_id = min(alive_ids, key=lambda i: self.dis_map[x, y][i])
            tx, ty = self.treasure_all_positions[min_id]
            d_min = self.dis_map[x, y][min_id] / 103
            tokens.append([(tx - x) / 63, (ty - y) / 63, d_min])
        '''
        token_input = torch.tensor(tokens, dtype=torch.float32)
        token_mask = torch.tensor(token_mask, dtype=torch.float32)

        # 构造局部 5x5 四个单通道图层
        def build_layer(mat):
            arr = []
            for dx in range(-2, 3):
                for dy in range(-2, 3):
                    xx, yy = x + dx, y + dy
                    v = mat[xx, yy] if 0 <= xx < 64 and 0 <= yy < 64 else 1.0
                    arr.append(v)
            layer = torch.tensor(arr, dtype=torch.float32).view(1, 5, 5)
            return layer

        obstacle_l = build_layer(self.obstacle_map)
        tm = np.ones((64, 64), dtype=float)
        for i, (tx, ty) in enumerate(self.treasure_all_positions):
            if self.treasure_status[i] == 1:
                tm[tx, ty] = 0.0
        treasure_l = build_layer(tm)
        end_m = np.ones((64, 64), dtype=float)
        end_m[self.end[0], self.end[1]] = 0.0
        end_l = build_layer(end_m)
        memory_l = build_layer(self.memory_map)

        map_input = torch.cat([obstacle_l, treasure_l, end_l, memory_l], dim=0)  # [4,5,5]
        return map_input, token_input, token_mask

    def get_obs_local(self):
        """
        返回两个张量：
        map_input: torch.Tensor of shape [4,5,5]
        token_input: torch.Tensor of shape [T,3]
        """
        x, y = self.position
        # ========= 辅助函数：方向与距离分桶（粗粒度） =========
        def _bucket_bounds(d):
            if d <= 5:    return 0, 0.0, 5.0
            if d <= 12:   return 1, 6.0, 12.0
            if d <= 25:   return 2, 13.0, 25.0
            if d <= 50:   return 3, 26.0, 50.0
            return 4, 60.0, 60.0

        def _quantize_dir8(dx, dy):
            if dx == 0 and dy == 0:
                return 0.0, 0.0
            ang = math.degrees(math.atan2(dy, dx))  # (-180,180]
            if ang < 0:
                ang += 360.0  # [0,360)
            bin_idx = int(round(ang / 45.0)) % 8
            center_deg = bin_idx * 45.0
            rad = math.radians(center_deg)
            ux, uy = math.cos(rad), math.sin(rad)
            return ux, uy

        def _coarse_from_bucket(dx, dy, d):
            b, lo, hi = _bucket_bounds(d)
            if b == 0:
                m = float(d)  # 理论上不会走到这里；兜底
                return dx/63.0, dy/63.0, d/103.0
            else:
                m = 0.5 * (lo + hi)
            ux, uy = _quantize_dir8(dx, dy)
            dx_apx = m * ux
            dy_apx = m * uy
            # 与现有模型保持一致的归一化
            return dx_apx / 63.0, dy_apx / 63.0, m / 103.0

        # 构造 token 序列
        tokens = []
        token_mask = []
        # 当前坐标 token
        tokens.append([x/63, y/63, 0.0])
        token_mask.append(1)
        # 宝箱 token（前10个）
        for i, (tx, ty) in enumerate(self.treasure_all_positions[:10]):
            if self.treasure_status[i] == 1:
                dx_g, dy_g = (tx - x), (ty - y)
                d_steps = self.dis_map[x, y][i]
                if np.isfinite(d_steps):
                    if d_steps <= 5:
                        # 近处 => 精确坐标/距离（与你原逻辑一致）
                        tokens.append([dx_g / 63.0, dy_g / 63.0, d_steps / 103.0])
                    else:
                        # 远处 => 粗粒度（方向 + 距离分桶）
                        dxp, dyp, dp = _coarse_from_bucket(dx_g, dy_g, d_steps)
                        tokens.append([dxp, dyp, dp])
                    token_mask.append(1)
                else:
                    # 不可达，当作不可见
                    tokens.append([-1.0, -1.0, -1.0])
                    token_mask.append(0)
            else:
                tokens.append([-1.0, -1.0, -1.0])
                token_mask.append(0)
        # 终点 token
        dx_e, dy_e = (self.end[0] - x), (self.end[1] - y)
        d_e = self.dis_map[x, y][-1]
        if np.isfinite(d_e):
            if d_e <= 5.0:
                tokens.append([dx_e / 63.0, dy_e / 63.0, d_e / 103.0])
            else:
                dxp, dyp, dp = _coarse_from_bucket(dx_e, dy_e, d_e)
                tokens.append([dxp, dyp, dp])
            token_mask.append(1)
        else:
            tokens.append([-1.0, -1.0, -1.0])
            token_mask.append(0)

        token_input = torch.tensor(tokens, dtype=torch.float32)
        token_mask = torch.tensor(token_mask, dtype=torch.float32)

        # 构造局部 5x5 四个单通道图层
        def build_layer(mat):
            arr = []
            for dx in range(-2, 3):
                for dy in range(-2, 3):
                    xx, yy = x + dx, y + dy
                    v = mat[xx, yy] if 0 <= xx < 64 and 0 <= yy < 64 else 1.0
                    arr.append(v)
            layer = torch.tensor(arr, dtype=torch.float32).view(1, 5, 5)
            return layer

        obstacle_l = build_layer(self.obstacle_map)
        tm = np.ones((64, 64), dtype=float)
        for i, (tx, ty) in enumerate(self.treasure_all_positions):
            if self.treasure_status[i] == 1:
                tm[tx, ty] = 0.0
        treasure_l = build_layer(tm)
        end_m = np.ones((64, 64), dtype=float)
        end_m[self.end[0], self.end[1]] = 0.0
        end_l = build_layer(end_m)
        memory_l = build_layer(self.memory_map)

        map_input = torch.cat([obstacle_l, treasure_l, end_l, memory_l], dim=0)  # [4,5,5]
        return map_input, token_input, token_mask

    def step(self, action,status = "training"):
        if status == "training":
            pass
        elif status == "testing":
            self.curriculum_phase = 2
        else:
            pass
        self.steps += 1
        self.global_steps += 1
        x, y = self.position
        nx, ny = x, y
        # 根据动作更新位置 (0: 上, 1: 下, 2: 左, 3: 右)
        if action == 0 and x > 0:
            nx -= 1
        elif action == 1 and x < 63:
            nx += 1
        elif action == 2 and y > 0:
            ny -= 1
        elif action == 3 and y < 63:
            ny += 1

        if self.obstacle_map[nx][ny] == 1:
            nx, ny = x, y
        else:
            self.position = [nx, ny]

        prev_pos = [x, y]
        new_pos = [nx, ny]
        terminated = (self.position == self.end)

        x, y = self.position

        if self.memory_map[x][y] < 0.2:
            pass
        self.memory_map[nx][ny] += 1
        self.memory_map[x][y] = self.memory_map[x][y] + 0.1
        visited_val = self.memory_map[x][y]

        if not self.trajectory or (x, y) != self.trajectory[-1]:
            self.trajectory.append((x, y))

        # ===== 只保留“采宝箱 + 更新 target_box”的逻辑，不再在这里加 reward =====
        if self.curriculum_phase == 2:
            # 宝箱采集处理
            for tid, tpos in enumerate(self.treasure_all_positions):
                if self.treasure_status[tid] == 1 and self.position == tpos:
                    self.treasure_status[tid] = 0

                    if self.log_events:
                        self._log(
                            f"已采集！treasure:{self.treasure_all_positions[tid]}, "
                            f"now_position:{self.position}，"
                            f"treasure_status:{self.treasure_status}，"
                            f"target_box:{self.target_box}"
                        )

                    # 更新 alive_boxes 和 target_box
                    self.alive_boxes = [
                        tpos for tid, tpos in enumerate(self.treasure_all_positions)
                        if self.treasure_status[tid] == 1
                    ]

                    if self.alive_boxes:
                        x_now, y_now = self.position
                        min_dis = float('inf')
                        self.best_tid = None
                        for tid2, pos in enumerate(self.treasure_all_positions):
                            if self.treasure_status[tid2] == 1:
                                d = self.dis_map[x_now][y_now][tid2]
                                if np.isfinite(d) and d < min_dis:
                                    min_dis = d
                                    self.best_tid = tid2
                                    self.target_box = pos
                    else:
                        # 没有宝箱了，目标切到终点
                        self.target_box = self.end
                        self.best_tid = -1

        # ---------- r1：终点目标（到达=1，靠近/远离终点 ±0.01） ----------
        x0, y0 = prev_pos
        x1, y1 = new_pos
        goal_prev = self.dis_map[x0][y0][-1]
        goal_new = self.dis_map[x1][y1][-1]

        r1_step = 0.0
        if np.isfinite(goal_prev) and np.isfinite(goal_new):
            delta_g = goal_prev - goal_new  # >0 说明更靠近终点
            if delta_g > 0:
                r1_step = 0 #0.001
            elif delta_g < 0:
                r1_step = 0 #-0.001

        r1_goal = 2.0 if terminated else 0.0
        # 终点分量总和
        r1_total = r1_goal + r1_step

        # ---------- r2：宝箱目标（靠近目标宝箱 ±0.01，采集 +1） ----------
        r2_step = 0.0
        if self.best_tid is not None and self.best_tid >= 0:
            chest_prev = self.dis_map[x0][y0][self.best_tid]
            chest_new = self.dis_map[x1][y1][self.best_tid]
            if np.isfinite(chest_prev) and np.isfinite(chest_new):
                delta_c = chest_prev - chest_new  # >0 靠近目标宝箱
                if delta_c > 0:
                    r2_step = 0 #0.001
                elif delta_c < 0:
                    r2_step = 0 #-0.001

        collected_now = self.treasure_total - sum(self.treasure_status)
        r2_sparse = float(collected_now - getattr(self, "collected_prev", 0))
        self.collected_prev = collected_now

        r2_total = r2_step + r2_sparse * 0.2

        truncated = (self.steps >= self.max_steps)
        # ---------- r3：路径代价（每步 -0.01，可以加回头惩罚） ----------
        if terminated or truncated:
            # episode 最后一步，一次性扣掉与长度成比例的惩罚
            #r2_total = r2_step + collected_now * 2
            r3_path = -0.001 #* float(self.steps)
        else:
            #r2_total = 0
            # 中间步骤不再扣路径代价（真正 sparse）
            r3_path = -0.001

        # ---------- 标量 reward：策略只优化 r1_total（终点优先） ----------
        # 你可以设置 reward = r1_total，或者 reward = r1_total + 某些与终点相关的 shaping
        reward = r1_total + r2_total + r3_path


        self.total_score += reward

        obs = self.get_obs_auto()
        done = terminated or truncated

        info = {
            "env_id": self.env_id,
            "episode_idx": int(self.episode_idx),
            "step": int(self.steps),
            "global_step": int(self.global_steps),
            "terminated": bool(terminated),
            "all_chests":bool(sum(self.treasure_status) == 0),
            "task_id": int(self.task_id),
            "pos": tuple(self.position),
            "pos_x": int(self.position[0]),
            "pos_z": int(self.position[1]),
            "target": tuple(self.target_box) if self.target_box is not None else None,

            "treasure_status": self.treasure_status.copy(),
            "treasure_count": int(sum(1 for s in self.treasure_status if s == 0)),
            "treasure_score": float(self.total_score),
            "total_score": float(self.total_score),

            # 多目标 reward 分量（注意用的是整理后的 total）
            "r1_goal": float(r1_total),
            "r2_chest": float(r2_total),
            "r3_path": float(r3_path),
        }

        return obs, float(reward), done, info

    def render_trajectory(self):
        fig, ax = plt.subplots(figsize=(8, 8))
        ax.imshow(1 - self.obstacle_map, cmap='gray', origin='upper')
        for (x, y) in self.trajectory:
            ax.plot(y, x, 'b.')
        for tid, pos in enumerate(self.treasure_all_positions):
            if tid < len(self.treasure_status):
                ax.plot(pos[1], pos[0], 'ro' if self.treasure_status[tid] else 'ko')
        ex, ey = self.end
        ax.plot(ey, ex, 'rx')
        if self.trajectory:
            sx, sy = self.trajectory[0]
            ax.plot(sy, sx, 'gs')
        ax.set_title("Trajectory: Green=Start, Red=End, RedCircle=Treasure, Black=Collected")
        plt.grid(True)
        plt.show()