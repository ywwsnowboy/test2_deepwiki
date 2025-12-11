"""
# @Author: ywwsnowboy@outlook.com
# @Date: 2025-10-20 18:51:49
# @LastEditors: ywwsnowboy@outlook.com
# @LastEditTime: 2025-10-21 10:48:41
# @FilePath: /CloseAirCombat/envs/JSBSim/termination_conditions/timeout.py
# @Description: 
# @Input: 
# @Output: 
# @
# @Copyright (c) 2025 by ywwsnowboy@outlook.com, All Rights Reserved. 
"""
from .termination_condition_base import BaseTerminationCondition  # 从当前包导入基础终止条件类


class Timeout(BaseTerminationCondition):  # 定义超时类，继承自基础终止条件类
    """
    Timeout
    Episode terminates if max_step steps have passed.
    """

    def __init__(self, config):  # 初始化方法，接收配置参数
        super().__init__(config)  # 调用父类的初始化方法
        self.max_steps = getattr(self.config, 'max_steps', 500)  # 从配置中获取最大步数，如果不存在则默认为500

    def get_termination(self, task, env, agent_id, info={}):  # 实现终止条件判断方法
        """
        Return whether the episode should terminate.
        Terminate if max_step steps have passed

        Args:
            task: task instance
            env: environment instance

        Returns:
            (tuple): (done, success, info)
        """
        done = env.current_step >= self.max_steps  # 判断当前步数是否超过最大步数限制
        if done:  # 如果已超时
            self.log(f"{agent_id} step limits! Total Steps={env.current_step}")  # 记录超时日志信息
        success = False  # 设置成功标志为False
        return done, success, info  # 返回终止状态、成功标志和附加信息
