"""
# @Author: ywwsnowboy@outlook.com
# @Date: 2025-10-20 18:51:49
# @LastEditors: m0_66238629@noreply.gitcode.com
# @LastEditTime: 2025-12-10 16:41:08
# @FilePath: /AirCombat/envs/JSBSim/tasks/task_base.py
# @Description: 
# @Input: 
# @Output: 
# @
# @Copyright (c) 2025 by ywwsnowboy@outlook.com, All Rights Reserved. 
"""
import numpy as np  # 导入numpy库，用于数值计算
from gymnasium import spaces  # 导入gymnasium库的spaces模块，用于定义观测和动作空间
from typing import List, Tuple  # 导入typing模块的List和Tuple类型，用于类型注解
from abc import ABC, abstractmethod  # 导入abc模块的ABC和abstractmethod，用于定义抽象基类
from ..core.catalog import Catalog as c  # 导入Catalog类并重命名为c，用于访问飞行器状态变量


class BaseTask(ABC):  # 基础任务抽象类，定义了所有任务类的通用接口
    """
    基础任务类。
    一个用于子类化的类，以便创建具有自己的观测变量、
    动作变量、终止条件和奖励函数的任务。

    Base Task class.
    A class to subclass in order to create a task with its own observation variables,
    action variables, termination conditions and reward functions.
    """
    def __init__(self, config):  # 初始化方法，接收配置参数
        self.config = config  # 保存配置参数
        self.reward_functions = []  # 初始化奖励函数列表
        self.termination_conditions = []  # 初始化终止条件列表
        self.load_variables()  # 加载任务变量
        self.load_observation_space()  # 加载观测空间
        self.load_action_space()  # 加载动作空间

    @property
    def num_agents(self):  # 定义只读属性，返回代理数量
        return 1  # 返回代理数量为 1

    @abstractmethod
    def load_variables(self):  # 抽象方法，用于加载任务变量
        self.state_var = [  # 定义状态变量列表
            c.position_long_gc_deg,  # 地理经度（度）
            c.position_lat_geod_deg,  # 地理纬度（度）
            c.position_h_sl_m,  # 海平面高度（米）
        ]
        self.action_var = [  # 定义动作变量列表
            c.fcs_aileron_cmd_norm,  # 副翼控制指令（归一化）
            c.fcs_elevator_cmd_norm,  # 升降舵控制指令（归一化）
            c.fcs_rudder_cmd_norm,  # 方向舵控制指令（归一化）
            c.fcs_throttle_cmd_norm,  # 油门控制指令（归一化）
        ]

    @abstractmethod
    def load_observation_space(self):  # 抽象方法，用于加载观测空间
        """
        加载观测空间
        Load observation space
        """
        self.observation_space = spaces.Discrete(5)  # 定义离散观测空间，大小为5

    @abstractmethod
    def load_action_space(self):  # 抽象方法，用于加载动作空间
        """
        加载动作空间
        Load action space
        """
        self.action_space = spaces.Discrete(5)  # 定义离散动作空间，大小为5

    def reset(self, env):  # 任务重置方法，接收环境实例
        """
        特定任务的重置逻辑

        参数：
            env: 环境实例

        Task-specific reset

        Args:
            env: environment instance
        """
        for reward_function in self.reward_functions:  # 遍历奖励函数列表
            reward_function.reset(self, env)  # 重置每个奖励函数

    def step(self, env):  # 任务步进方法，接收环境实例
        """
        特定任务的步进逻辑

        参数：
            env: 环境实例

        Task-specific step

        Args:
            env: environment instance
        """
        pass  # 空实现，具体逻辑由子类实现

    def get_reward(self, env, agent_id, info={}):  # 获取奖励方法，接收环境实例、代理ID和额外信息
        """
        聚合奖励函数

        参数：
            env: 环境实例
            agent_id: 当前代理ID
            info: 额外信息

        返回：
            (tuple):
                reward(float): 当前时间步的总奖励
                info(dict): 额外信息

        Aggregate reward functions

        Args:
            env: environment instance
            agent_id: current agent id
            info: additional info

        Returns:
            (tuple):
                reward(float): total reward of the current timestep
                info(dict): additional info
        """
        reward = 0.0  # 初始化奖励值为0
        for reward_function in self.reward_functions:  # 遍历奖励函数列表
            reward += reward_function.get_reward(self, env, agent_id)  # 累加每个奖励函数的返回值
        return reward, info  # 返回总奖励值和额外信息

    def get_termination(self, env, agent_id, info={}):  # 获取终止条件方法，接收环境实例、代理ID和额外信息
        """
        聚合终止条件

        参数：
            env: 环境实例
            agent_id: 当前代理ID
            info: 额外信息

        返回：
            (tuple):
                done(bool): episode是否已终止
                info(dict): 额外信息

        Aggregate termination conditions

        Args:
            env: environment instance
            agent_id: current agent id
            info: additional info

        Returns:
            (tuple):
                done(bool): whether the episode has terminated
                info(dict): additional info
        """
        done = False  # 初始化完成标志为False
        success = True  # 初始化成功标志为True
        for condition in self.termination_conditions:  # 遍历终止条件列表
            d, s, info = condition.get_termination(self, env, agent_id, info)  # 获取每个终止条件的结果
            done = done or d  # 更新完成标志（任一条件满足即为完成）
            success = success and s  # 更新成功标志（所有条件都满足才为成功）
            if done:  # 如果已完成
                break  # 提前退出循环
        return done, info  # 返回完成标志和额外信息

    def get_obs(self, env, agent_id):  # 获取观测值方法，接收环境实例和代理ID
        """
        从环境中为特定 agent_id 提取有用信息。
        Extract useful informations from environment for specific agent_id.
        """
        return np.zeros(2)  # 返回长度为2的零数组作为观测值

    def normalize_action(self, env, agent_id, action):  # 动作归一化方法，接收环境实例、代理ID和动作
        """
        将动作归一化以与动作空间保持一致。
        Normalize action to be consistent with action space.
        """
        return np.array(action)  # 将动作转换为numpy数组并返回
