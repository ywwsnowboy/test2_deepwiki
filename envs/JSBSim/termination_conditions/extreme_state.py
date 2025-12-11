"""
# @Author: ywwsnowboy@outlook.com
# @Date: 2025-10-20 18:51:49
# @LastEditors: ywwsnowboy@outlook.com
# @LastEditTime: 2025-10-21 10:42:19
# @FilePath: /CloseAirCombat/envs/JSBSim/termination_conditions/extreme_state.py
# @Description: 
# @Input: 
# @Output: 
# @
# @Copyright (c) 2025 by ywwsnowboy@outlook.com, All Rights Reserved. 
"""
from .termination_condition_base import BaseTerminationCondition  # 从当前包导入基础终止条件类
from ..core.catalog import Catalog as c  # 从上级包的core模块导入Catalog类并重命名为c


class ExtremeState(BaseTerminationCondition):  # 定义ExtremeState类，继承自BaseTerminationCondition
    """
    ExtremeState
    End up the simulation if the aircraft is on an extreme state.
    """

    def __init__(self, config):  # 初始化方法，接收配置参数
        super().__init__(config)  # 调用父类的初始化方法

    def get_termination(self, task, env, agent_id, info={}):  # 终止条件判断方法，接收任务实例、环境实例、代理ID和附加信息
        """
        Return whether the episode should terminate.
        End up the simulation if the aircraft is on an extreme state.

        Args:
            task: task instance
            env: environment instance

        Returns:
            (tuple): (done, success, info)
        """
        done = bool(env.agents[agent_id].get_property_value(c.detect_extreme_state))  # 获取代理的极端状态检测值并转换为布尔值
        if done:  # 如果检测到极端状态
            env.agents[agent_id].crash()  # 使代理坠毁
            self.log(f'{agent_id} is on an extreme state! Total Steps={env.current_step}')  # 记录日志信息
        success = False  # 设置成功标志为False
        return done, success, info  # 返回终止标志、成功标志和附加信息
