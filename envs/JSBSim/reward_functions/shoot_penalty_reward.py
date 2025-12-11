"""
# @Author: ywwsnowboy@outlook.com
# @Date: 2025-10-20 18:51:49
# @LastEditors: m0_66238629@noreply.gitcode.com
# @LastEditTime: 2025-12-10 17:37:03
# @FilePath: /AirCombat/envs/JSBSim/reward_functions/shoot_penalty_reward.py
# @Description: 
# @Input: 
# @Output: 
# @
# @Copyright (c) 2025 by ywwsnowboy@outlook.com, All Rights Reserved. 
"""
from .reward_function_base import BaseRewardFunction  # 从基础奖励函数模块导入BaseRewardFunction类


class ShootPenaltyReward(BaseRewardFunction):  # 定义ShootPenaltyReward类，继承自BaseRewardFunction基类
    """
    射击惩罚奖励
    当发射导弹时，给予 -10 的惩罚奖励，
    以避免一次性发射所有导弹。

    ShootPenaltyReward
    when launching a missile, give -10 reward for penalty, 
    to avoid launching all missiles at once 
    """
    def __init__(self, config):  # 初始化方法，接收配置参数
        super().__init__(config)  # 调用父类的初始化方法

    def reset(self, task, env):  # 重置方法，在每个训练回合开始时调用
        self.pre_remaining_missiles = {agent_id: agent.num_missiles for agent_id, agent in env.agents.items()}  # 保存每个智能体的导弹初始数量
        return super().reset(task, env)  # 调用父类的重置方法

    def get_reward(self, task, env, agent_id):  # 获取奖励值的方法
        """
        奖励是所有事件的总和。

        参数：
            task: 任务实例
            env: 环境实例

        返回：
            (float): 奖励值

        Reward is the sum of all the events.

        Args:
            task: task instance
            env: environment instance

        Returns:
            (float): reward
        """
        reward = 0  # 初始化奖励值为0
        if task.remaining_missiles[agent_id] == self.pre_remaining_missiles[agent_id] - 1:  # 如果当前剩余导弹数比之前少1，说明发射了一枚导弹
            reward -= 10  # 给予-10的惩罚奖励
        self.pre_remaining_missiles[agent_id] = task.remaining_missiles[agent_id]  # 更新之前的导弹数量
        return self._process(reward, agent_id)  # 调用父类的_process方法处理奖励并返回
