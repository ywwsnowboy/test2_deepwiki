"""
# @Author: ywwsnowboy@outlook.com
# @Date: 2025-10-20 18:51:49
# @LastEditors: m0_66238629@noreply.gitcode.com
# @LastEditTime: 2025-12-10 17:26:28
# @FilePath: /AirCombat/envs/JSBSim/reward_functions/posture_reward.py
# @Description: 
# @Input: 
# @Output: 
# @
# @Copyright (c) 2025 by ywwsnowboy@outlook.com, All Rights Reserved. 
"""
import numpy as np  # 导入numpy库，用于数值计算
from wandb import agent  # 从wandb库导入agent模块，用于实验跟踪
from .reward_function_base import BaseRewardFunction  # 从当前包导入基础奖励函数类
from ..utils.utils import get_AO_TA_R  # 从上级目录的utils模块导入get_AO_TA_R函数，用于计算角度参数


class PostureReward(BaseRewardFunction):  # 定义PostureReward类，继承自BaseRewardFunction基础奖励函数类
    """
    姿态奖励 = 角度奖励 * 距离奖励
    - 角度：鼓励指向敌机，惩罚被敌机指向。
    - 距离：鼓励接近敌机，惩罚距离过远。

    注意：
    - 仅支持一对一环境。

    PostureReward = Orientation * Range
    - Orientation: Encourage pointing at enemy fighter, punish when is pointed at.
    - Range: Encourage getting closer to enemy fighter, punish if too far away.

    NOTE:
    - Only support one-to-one environments.
    """
    def __init__(self, config):  # 初始化方法，接收配置参数
        super().__init__(config)  # 调用父类的初始化方法，传入配置参数
        self.orientation_version = getattr(self.config, f'{self.__class__.__name__}_orientation_version', 'v2')  # 从配置中获取方向版本，默认为'v2'
        self.range_version = getattr(self.config, f'{self.__class__.__name__}_range_version', 'v3')  # 从配置中获取距离版本，默认为'v3'
        self.target_dist = getattr(self.config, f'{self.__class__.__name__}_target_dist', 3.0)  # 从配置中获取目标距离，默认为3.0

        self.orientation_fn = self.get_orientation_function(self.orientation_version)  # 根据方向版本获取对应的方向函数
        self.range_fn = self.get_range_funtion(self.range_version)  # 根据距离版本获取对应的距离函数
        self.reward_item_names = [self.__class__.__name__ + item for item in ['', '_orn', '_range']]  # 定义奖励项名称列表

    def get_reward(self, task, env, agent_id):  # 获取奖励值的方法，接收任务、环境和智能体ID参数
        """
        奖励是上一时间步的 AO, TA 和 R 的复杂函数。

        参数：
            task: 任务实例
            env: 环境实例

        返回：
            (float): 奖励值

        Reward is a complex function of AO, TA and R in the last timestep.

        Args:
            task: task instance
            env: environment instance

        Returns:
            (float): reward
        """
        new_reward = 0  # 初始化奖励值为0
        # feature: (north, east, down, vn, ve, vd)
        ego_feature = np.hstack([env.agents[agent_id].get_position(),  # 获取智能体位置信息
                                 env.agents[agent_id].get_velocity()])  # 获取智能体速度信息并水平拼接
        for enm in env.agents[agent_id].enemies:  # 遍历智能体的敌人
            enm_feature = np.hstack([enm.get_position(),  # 获取敌人位置信息
                                    enm.get_velocity()])  # 获取敌人速度信息并水平拼接
            AO, TA, R = get_AO_TA_R(ego_feature, enm_feature)  # 调用get_AO_TA_R函数计算攻击角度、跟踪角度和距离
            orientation_reward = self.orientation_fn(AO, TA)  # 根据攻击角度和跟踪角度计算方向奖励
            range_reward = self.range_fn(R / 1000)  # 根据距离计算范围奖励，距离单位转换为千米
            new_reward += orientation_reward * range_reward  # 累加方向奖励和范围奖励的乘积
        return self._process(new_reward, agent_id, (orientation_reward, range_reward))  # 调用_process方法处理并返回奖励值

    def get_orientation_function(self, version):  # 获取方向函数的方法，接收版本参数
        if version == 'v0':  # 如果版本为'v0'
            return lambda AO, TA: (1. - np.tanh(9 * (AO - np.pi / 9))) / 3. + 1 / 3. \
                + min((np.arctanh(1. - max(2 * TA / np.pi, 1e-4))) / (2 * np.pi), 0.) + 0.5  # 返回v0版本的方向函数
        elif version == 'v1':  # 如果版本为'v1'
            return lambda AO, TA: (1. - np.tanh(2 * (AO - np.pi / 2))) / 2. \
                * (np.arctanh(1. - max(2 * TA / np.pi, 1e-4))) / (2 * np.pi) + 0.5  # 返回v1版本的方向函数
        elif version == 'v2':  # 如果版本为'v2'
            return lambda AO, TA: 1 / (50 * AO / np.pi + 2) + 1 / 2 \
                + min((np.arctanh(1. - max(2 * TA / np.pi, 1e-4))) / (2 * np.pi), 0.) + 0.5  # 返回v2版本的方向函数
        else:  # 如果版本不匹配
            raise NotImplementedError(f"Unknown orientation function version: {version}")  # 抛出未实现错误

    def get_range_funtion(self, version):  # 获取距离函数的方法，接收版本参数
        if version == 'v0':  # 如果版本为'v0'
            return lambda R: np.exp(-(R - self.target_dist) ** 2 * 0.004) / (1. + np.exp(-(R - self.target_dist + 2) * 2))  # 返回v0版本的距离函数
        elif version == 'v1':  # 如果版本为'v1'
            return lambda R: np.clip(1.2 * np.min([np.exp(-(R - self.target_dist) * 0.21), 1]) /  # 计算指数衰减项
                                     (1. + np.exp(-(R - self.target_dist + 1) * 0.8)), 0.3, 1)  # 返回v1版本的距离函数
        elif version == 'v2':  # 如果版本为'v2'
            return lambda R: max(np.clip(1.2 * np.min([np.exp(-(R - self.target_dist) * 0.21), 1]) /  # 计算指数衰减项
                                         (1. + np.exp(-(R - self.target_dist + 1) * 0.8)), 0.3, 1), np.sign(7 - R))  # 返回v2版本的距离函数
        elif version == 'v3':  # 如果版本为'v3'
            return lambda R: 1 * (R < 5) + (R >= 5) * np.clip(-0.032 * R**2 + 0.284 * R + 0.38, 0, 1) + np.clip(np.exp(-0.16 * R), 0, 0.2)  # 返回v3版本的距离函数
        else:  # 如果版本不匹配
            raise NotImplementedError(f"Unknown range function version: {version}")  # 抛出未实现错误
