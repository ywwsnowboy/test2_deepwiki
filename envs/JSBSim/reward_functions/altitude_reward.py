"""
# @Author: ywwsnowboy@outlook.com
# @Date: 2025-10-20 18:51:49
# @LastEditors: m0_66238629@noreply.gitcode.com
# @LastEditTime: 2025-12-10 17:04:49
# @FilePath: /AirCombat/envs/JSBSim/reward_functions/altitude_reward.py
# @Description: 
# @Input: 
# @Output: 
# @
# @Copyright (c) 2025 by ywwsnowboy@outlook.com, All Rights Reserved. 
"""
import numpy as np  # 导入numpy库，用于数值计算
from .reward_function_base import BaseRewardFunction  # 从当前包导入基础奖励函数类


class AltitudeReward(BaseRewardFunction):  # 定义AltitudeReward类，继承自BaseRewardFunction
    """
    高度奖励
    如果当前战机不满足某些约束条件则给予惩罚。通常为负值。
    - 当低于安全高度时的速度惩罚 (范围: [-1, 0])
    - 当低于危险高度时的高度惩罚 (范围: [-1, 0])

    AltitudeReward
    Punish if current fighter doesn't satisfy some constraints. Typically negative.
    - Punishment of velocity when lower than safe altitude   (range: [-1, 0])
    - Punishment of altitude when lower than danger altitude (range: [-1, 0])
    """
    def __init__(self, config):  # 初始化方法，接收配置参数
        super().__init__(config)  # 调用父类的初始化方法
        self.safe_altitude = getattr(self.config, f'{self.__class__.__name__}_safe_altitude', 4.0)         # km  # 安全高度阈值，默认4.0km
        self.danger_altitude = getattr(self.config, f'{self.__class__.__name__}_danger_altitude', 3.5)     # km  # 危险高度阈值，默认3.5km
        self.Kv = getattr(self.config, f'{self.__class__.__name__}_Kv', 0.2)     # mh  # 速度惩罚系数，默认0.2马赫

        self.reward_item_names = [self.__class__.__name__ + item for item in ['', '_Pv', '_PH']]  # 定义奖励项名称列表

    def get_reward(self, task, env, agent_id):  # 获取奖励值的方法，接收任务、环境和智能体ID参数
        """
        奖励是所有惩罚的总和。

        参数：
            task: 任务实例
            env: 环境实例

        返回：
            (float): 奖励值

        Reward is the sum of all the punishments.

        Args:
            task: task instance
            env: environment instance

        Returns:
            (float): reward
        """
        ego_z = env.agents[agent_id].get_position()[-1] / 1000    # unit: km  # 获取智能体当前高度并转换为千米
        ego_vz = env.agents[agent_id].get_velocity()[-1] / 340    # unit: mh  # 获取智能体垂直速度并转换为马赫数
        Pv = 0.  # 初始化速度惩罚项为0
        if ego_z <= self.safe_altitude:  # 如果当前高度低于安全高度
            Pv = -np.clip(ego_vz / self.Kv * (self.safe_altitude - ego_z) / self.safe_altitude, 0., 1.)  # 计算速度惩罚项
        PH = 0.  # 初始化高度惩罚项为0
        if ego_z <= self.danger_altitude:  # 如果当前高度低于危险高度
            PH = np.clip(ego_z / self.danger_altitude, 0., 1.) - 1. - 1.  # 计算高度惩罚项
        new_reward = Pv + PH  # 计算总奖励值（惩罚项之和）
        return self._process(new_reward, agent_id, (Pv, PH))  # 处理并返回奖励值
