"""
# @Author: ywwsnowboy@outlook.com
# @Date: 2025-10-20 18:51:49
# @LastEditors: m0_66238629@noreply.gitcode.com
# @LastEditTime: 2025-12-10 17:13:56
# @FilePath: /AirCombat/envs/JSBSim/reward_functions/event_driven_reward.py
# @Description: 
# @Input: 
# @Output: 
# @
# @Copyright (c) 2025 by ywwsnowboy@outlook.com, All Rights Reserved. 
"""
from .reward_function_base import BaseRewardFunction  # 从当前包导入基础奖励函数类


class EventDrivenReward(BaseRewardFunction):  # 定义EventDrivenReward类，继承自BaseRewardFunction
    """
    事件驱动奖励 EventDrivenReward

    当发生以下事件时获得奖励：
    - 被导弹击落：-200
    - 意外坠毁：-200
    - 击落敌机：+200
    Achieve reward when the following event happens:
    - Shot down by missile: -200
    - Crash accidentally: -200
    - Shoot down other aircraft: +200
    """
    def __init__(self, config):  # 初始化方法，接收配置参数
        super().__init__(config)  # 调用父类的初始化方法

    def get_reward(self, task, env, agent_id):  # 获取奖励值的方法，接收任务、环境和智能体ID参数
        """
        奖励是所有事件奖励的总和。Reward is the sum of all the events.

        参数：
            task: 任务实例
            env: 环境实例
        Args:
            task: task instance
            env: environment instance

        返回：
            (float): 奖励值
        Returns:
            (float): reward
        """
        reward = 0  # 初始化奖励值为0
        if env.agents[agent_id].is_shotdown:  # 如果智能体被导弹击落
            reward -= 200  # 奖励值减少200
        elif env.agents[agent_id].is_crash:  # 否则如果智能体意外坠毁
            reward -= 200  # 奖励值减少200
        for missile in env.agents[agent_id].launch_missiles:  # 遍历智能体发射的所有导弹
            if missile.is_success:  # 如果导弹成功击中目标
                reward += 200  # 奖励值增加200
        return self._process(reward, agent_id)  # 处理并返回奖励值
