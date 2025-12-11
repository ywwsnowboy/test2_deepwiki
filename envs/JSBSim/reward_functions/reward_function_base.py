"""
# @Author: ywwsnowboy@outlook.com
# @Date: 2025-10-20 18:51:49
# @LastEditors: m0_66238629@noreply.gitcode.com
# @LastEditTime: 2025-12-10 17:31:55
# @FilePath: /AirCombat/envs/JSBSim/reward_functions/reward_function_base.py
# @Description: 
# @Input: 
# @Output: 
# @
# @Copyright (c) 2025 by ywwsnowboy@outlook.com, All Rights Reserved. 
"""
import numpy as np  # 导入numpy库，用于数值计算
from abc import ABC, abstractmethod  # 从abc模块导入ABC类和abstractmethod装饰器，用于定义抽象基类
from collections import defaultdict  # 从collections模块导入defaultdict类，用于创建带有默认值的字典


class BaseRewardFunction(ABC):  # 定义BaseRewardFunction抽象基类，继承自ABC类
    """
    基础奖励函数类
    特定于奖励的 reset 和 get_reward 方法在子类中实现

    Base RewardFunction class
    Reward-specific reset and get_reward methods are implemented in subclasses
    """
    def __init__(self, config):  # 初始化方法，接收配置参数
        self.config = config  # 保存配置参数
        # inner variables
        self.reward_scale = getattr(self.config, f'{self.__class__.__name__}_scale', 1.0)  # 从配置中获取奖励缩放因子，默认为1.0
        self.is_potential = getattr(self.config, f'{self.__class__.__name__}_potential', False)  # 从配置中获取是否使用势能奖励，默认为False
        self.pre_rewards = defaultdict(float)  # 创建默认值为0.0的字典，用于存储先前的奖励值
        self.reward_trajectory = defaultdict(list)  # 创建默认值为空列表的字典，用于存储奖励轨迹
        self.reward_item_names = [self.__class__.__name__]  # 定义奖励项名称列表，初始包含类名

    def reset(self, task, env):  # 重置方法，接收任务和环境参数
        """
        在 episode 重置后执行特定于奖励函数的重置。
        由子类重写。

        参数：
            task: 任务实例
            env: 环境实例

        Perform reward function-specific reset after episode reset.
        Overwritten by subclasses.

        Args:
            task: task instance
            env: environment instance
        """
        if self.is_potential:  # 如果使用势能奖励
            self.pre_rewards.clear()  # 清空先前奖励字典
            for agent_id in env.agents.keys():  # 遍历环境中所有智能体的ID
                self.pre_rewards[agent_id] = self.get_reward(task, env, agent_id)  # 获取并存储每个智能体的当前奖励值
        self.reward_trajectory.clear()  # 清空奖励轨迹字典

    @abstractmethod
    def get_reward(self, task, env, agent_id):  # 抽象方法，用于获取奖励值，接收任务、环境和智能体ID参数
        """
        计算当前时间步的奖励。
        由子类重写。

        参数：
            task: 任务实例
            env: 环境实例

        返回：
            (float): 奖励值

        Compute the reward at the current timestep.
        Overwritten by subclasses.

        Args:
            task: task instance
            env: environment instance

        Returns:
            (float): reward
        """
        raise NotImplementedError  # 抛出NotImplementedError异常，要求子类必须实现此方法

    def _process(self, new_reward, agent_id, render_items=()):  # 内部处理方法，接收新奖励值、智能体ID和渲染项参数
        """
        处理奖励和内部变量。

        参数：
            new_reward (float): 新奖励值
            agent_id (str): 智能体ID
            render_items (tuple, optional): 如果 `len(reward_item_names)>1` 则必须设置。默认为 None。

        返回：
            [type]: [description]

        Process reward and inner variables.

        Args:
            new_reward (float)
            agent_id (str)
            render_items (tuple, optional): Must set if `len(reward_item_names)>1`. Defaults to None.

        Returns:
            [type]: [description]
        """
        reward = new_reward * self.reward_scale  # 根据缩放因子调整奖励值
        if self.is_potential:  # 如果使用势能奖励
            reward, self.pre_rewards[agent_id] = reward - self.pre_rewards[agent_id], reward  # 计算势能奖励差值并更新先前奖励值
        self.reward_trajectory[agent_id].append([reward, *render_items])  # 将奖励值和渲染项添加到奖励轨迹中
        return reward  # 返回处理后的奖励值

    def get_reward_trajectory(self):  # 获取奖励轨迹方法
        """
        获取当前 episode 的所有奖励历史。

        返回：
            (dict): {reward_name(str): reward_trajectory(np.array)}

        Get all the reward history of current episode.py

        Returns:
            (dict): {reward_name(str): reward_trajectory(np.array)}
        """
        return dict(zip(self.reward_item_names, np.array(self.reward_trajectory.values()).transpose(2, 0, 1)))  # 将奖励项名称和奖励轨迹数组打包成字典并返回
