"""
# @Author: ywwsnowboy@outlook.com
# @Date: 2025-10-20 18:51:49
# @LastEditors: m0_66238629@noreply.gitcode.com
# @LastEditTime: 2025-12-10 17:22:55
# @FilePath: /AirCombat/envs/JSBSim/reward_functions/missile_posture_reward.py
# @Description: 
# @Input: 
# @Output: 
# @
# @Copyright (c) 2025 by ywwsnowboy@outlook.com, All Rights Reserved. 
"""
import numpy as np  # 导入numpy库，用于数值计算
from .reward_function_base import BaseRewardFunction  # 从当前包导入基础奖励函数类


class MissilePostureReward(BaseRewardFunction):  # 定义MissilePostureReward类，继承自BaseRewardFunction
    """
    导弹态势奖励
    使用速度衰减
    MissilePostureReward
    Use the velocity attenuation
    """
    def __init__(self, config):  # 初始化方法，接收配置参数
        super().__init__(config)  # 调用父类的初始化方法
        self.previous_missile_v = None  # 初始化导弹速度记录为None

    def reset(self, task, env):  # 重置方法，接收任务和环境参数
        self.previous_missile_v = None  # 将导弹速度记录重置为None
        return super().reset(task, env)  # 调用父类的重置方法并返回结果

    def get_reward(self, task, env, agent_id):  # 获取奖励值的方法，接收任务、环境和智能体ID参数
        """
        奖励是导弹的速度衰减

        参数：
            task: 任务实例
            env: 环境实例

        返回：
            (float): 奖励值

        Reward is velocity attenuation of the missile

        Args:
            task: task instance
            env: environment instance

        Returns:
            (float): reward
        """
        reward = 0  # 初始化奖励值为0
        missile_sim = env.agents[agent_id].check_missile_warning()  # 检查导弹警告，获取导弹模拟器
        if missile_sim is not None:  # 如果存在导弹威胁
            missile_v = missile_sim.get_velocity()  # 获取导弹速度
            aircraft_v = env.agents[agent_id].get_velocity()  # 获取飞机速度
            if self.previous_missile_v is None:  # 如果之前没有记录导弹速度
                self.previous_missile_v = missile_v  # 记录当前导弹速度
            v_decrease = (np.linalg.norm(self.previous_missile_v) - np.linalg.norm(missile_v)) / 340 * self.reward_scale  # 计算导弹速度衰减
            angle = np.dot(missile_v, aircraft_v) / (np.linalg.norm(missile_v) * np.linalg.norm(aircraft_v))  # 计算导弹与飞机之间的夹角余弦值
            if angle < 0:  # 如果夹角余弦值小于0（即夹角大于90度）
                reward = angle / (max(v_decrease, 0) + 1)  # 计算奖励值
            else:  # 如果夹角余弦值大于等于0（即夹角小于等于90度）
                reward = angle * max(v_decrease, 0)  # 计算奖励值
        else:  # 如果不存在导弹威胁
            self.previous_missile_v = None  # 将导弹速度记录重置为None
            reward = 0  # 奖励值设为0
        self.reward_trajectory[agent_id].append([reward])  # 将奖励值添加到奖励轨迹中
        return reward  # 返回奖励值
