"""
# @Author: ywwsnowboy@outlook.com
# @Date: 2025-10-20 18:51:49
# @LastEditors: ywwsnowboy@outlook.com
# @LastEditTime: 2025-10-21 10:47:18
# @FilePath: /CloseAirCombat/envs/JSBSim/termination_conditions/safe_return.py
# @Description: 
# @Input: 
# @Output: 
# @
# @Copyright (c) 2025 by ywwsnowboy@outlook.com, All Rights Reserved. 
"""
from .termination_condition_base import BaseTerminationCondition  # 从当前包导入基础终止条件类


class SafeReturn(BaseTerminationCondition):  # 定义SafeReturn类，继承自BaseTerminationCondition
    """
    SafeReturn.
    End up the simulation if:
        - the current aircraft has been shot down.
        - all the enemy-aircrafts has been destroyed while current aircraft is not under attack.
    """

    def __init__(self, config):  # 初始化方法，接收配置参数
        super().__init__(config)  # 调用父类的初始化方法

    def get_termination(self, task, env, agent_id, info={}):  # 终止条件判断方法，接收任务实例、环境实例、代理ID和附加信息
        """
        Return whether the episode should terminate.

        End up the simulation if:
            - the current aircraft has been shot down.
            - all the enemy-aircrafts has been destroyed while current aircraft is not under attack.

        Args:
            task: task instance
            env: environment instance

        Returns:
            (tuple): (done, success, info)
        """
        # the current aircraft has crashed
        if env.agents[agent_id].is_shotdown:  # 如果当前代理被击落
            self.log(f'{agent_id} has been shot down! Total Steps={env.current_step}')  # 记录日志信息
            return True, False, info  # 返回(终止标志True, 成功标志False, 附加信息)

        elif env.agents[agent_id].is_crash:  # 如果当前代理坠毁
            self.log(f'{agent_id} has crashed! Total Steps={env.current_step}')  # 记录日志信息
            return True, False, info  # 返回(终止标志True, 成功标志False, 附加信息)

        # all the enemy-aircrafts has been destroyed while current aircraft is not under attack
        elif all([not enemy.is_alive for enemy in env.agents[agent_id].enemies]) \
                and all([not missile.is_alive for missile in env.agents[agent_id].under_missiles]):  # 如果所有敌机都被摧毁且当前飞机未受攻击
            self.log(f'{agent_id} mission completed! Total Steps={env.current_step}')  # 记录任务完成日志
            return True, True, info  # 返回(终止标志True, 成功标志True, 附加信息)

        else:  # 其他情况
            return False, False, info  # 返回(终止标志False, 成功标志False, 附加信息)
