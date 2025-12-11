"""
# @Author: ywwsnowboy@outlook.com
# @Date: 2025-10-20 18:51:49
# @LastEditors: m0_66238629@noreply.gitcode.com
# @LastEditTime: 2025-12-10 17:28:50
# @FilePath: /AirCombat/envs/JSBSim/reward_functions/relative_altitude_reward.py
# @Description: 
# @Input: 
# @Output: 
# @
# @Copyright (c) 2025 by ywwsnowboy@outlook.com, All Rights Reserved. 
"""
import numpy as np  # 导入numpy库，用于数值计算
from .reward_function_base import BaseRewardFunction  # 从当前包导入基础奖励函数类


class RelativeAltitudeReward(BaseRewardFunction):  # 定义RelativeAltitudeReward类，继承自BaseRewardFunction基础奖励函数类
    """
    相对高度奖励
    如果当前战机不满足某些约束条件则给予惩罚。通常为负值。
    - 当相对高度差大于1000米时的惩罚 (范围: [-1, 0])

    注意：
    - 仅支持一对一环境。

    RelativeAltitudeReward
    Punish if current fighter doesn't satisfy some constraints. Typically negative.
    - Punishment of relative altitude when larger than 1000  (range: [-1, 0])

    NOTE:
    - Only support one-to-one environments.
    """
    def __init__(self, config):  # 初始化方法，接收配置参数
        super().__init__(config)  # 调用父类的初始化方法，传入配置参数
        self.KH = getattr(self.config, f'{self.__class__.__name__}_KH', 1.0)     # km  # 从配置中获取高度惩罚系数KH，默认为1.0，单位为千米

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
        ego_z = env.agents[agent_id].get_position()[-1] / 1000    # unit: km  # 获取智能体的z轴位置（高度），转换为千米单位
        enm_z = env.agents[agent_id].enemies[0].get_position()[-1] / 1000    # unit: km  # 获取敌机的z轴位置（高度），转换为千米单位
        new_reward = min(self.KH - np.abs(ego_z - enm_z), 0)  # 计算相对高度惩罚，当相对高度大于KH时给予负奖励
        return self._process(new_reward, agent_id)  # 调用_process方法处理并返回奖励值
