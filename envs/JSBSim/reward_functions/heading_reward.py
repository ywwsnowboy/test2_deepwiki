"""
# @Author: m0_66238629@noreply.gitcode.com
# @Date: 2025-11-27 17:33:13
# @LastEditors: m0_66238629@noreply.gitcode.com
# @LastEditTime: 2025-12-10 17:18:30
# @FilePath: /AirCombat/envs/JSBSim/reward_functions/heading_reward.py
# @Description: 
# @Input: 
# @Output: 
# @
# @Copyright (c) 2025 by ywwsnowboy@outlook.com, All Rights Reserved. 
"""
import math  # 导入数学库，用于数学计算
from .reward_function_base import BaseRewardFunction  # 从当前包导入基础奖励函数类
from ..core.catalog import Catalog as c  # 从上级包的core模块导入Catalog类并重命名为c


class HeadingReward(BaseRewardFunction):  # 定义HeadingReward类，继承自BaseRewardFunction
    """
    测量当前航向与目标航向之间的差异

    Measure the difference between the current heading and the target heading
    """
    def __init__(self, config):  # 初始化方法，接收配置参数
        super().__init__(config)  # 调用父类的初始化方法
        self.reward_item_names = [self.__class__.__name__ + item for item in ['', '_heading', '_alt', '_roll', '_speed']]  # 定义奖励项名称列表

    def get_reward(self, task, env, agent_id):  # 获取奖励值的方法，接收任务、环境和智能体ID参数
        """
        奖励是每个相关变量的缩放高斯奖励的几何平均值

        参数：
            task: 任务实例
            env: 环境实例

        返回：
            (float): 奖励值

        Reward is built as a geometric mean of scaled gaussian rewards for each relevant variable

        Args:
            task: task instance
            env: environment instance

        Returns:
            (float): reward
        """

        heading_error_scale = 5.0  # degrees  # 航向误差缩放因子，单位为度
        heading_r = math.exp(-((env.agents[agent_id].get_property_value(c.delta_heading) / heading_error_scale) ** 2))  # 计算航向奖励值

        alt_error_scale = 15.24  # m  # 高度误差缩放因子，单位为米
        alt_r = math.exp(-((env.agents[agent_id].get_property_value(c.delta_altitude) / alt_error_scale) ** 2))  # 计算高度奖励值

        roll_error_scale = 0.35  # radians ~= 20 degrees  # 滚转误差缩放因子，单位为弧度，约等于20度
        roll_r = math.exp(-((env.agents[agent_id].get_property_value(c.attitude_roll_rad) / roll_error_scale) ** 2))  # 计算滚转奖励值

        speed_error_scale = 24  # mps (~10%)  # 速度误差缩放因子，单位为米每秒，约等于10%
        speed_r = math.exp(-((env.agents[agent_id].get_property_value(c.delta_velocities_u) / speed_error_scale) ** 2))  # 计算速度奖励值

        reward = (heading_r * alt_r * roll_r * speed_r) ** (1 / 4)  # 计算几何平均奖励值
        return self._process(reward, agent_id, (heading_r, alt_r, roll_r, speed_r))  # 处理并返回奖励值
