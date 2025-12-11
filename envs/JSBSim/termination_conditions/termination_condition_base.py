"""
# @Author: ywwsnowboy@outlook.com
# @Date: 2025-10-20 18:51:49
# @LastEditors: ywwsnowboy@outlook.com
# @LastEditTime: 2025-10-21 10:48:07
# @FilePath: /CloseAirCombat/envs/JSBSim/termination_conditions/termination_condition_base.py
# @Description: 
# @Input: 
# @Output: 
# @
# @Copyright (c) 2025 by ywwsnowboy@outlook.com, All Rights Reserved. 
"""
import logging  # 导入日志模块，用于记录调试信息
from abc import ABC, abstractmethod  # 从abc模块导入ABC类和abstractmethod装饰器，用于定义抽象基类


class BaseTerminationCondition(ABC):  # 定义基础终止条件类，继承自ABC抽象基类
    """
    Base TerminationCondition class
    Condition-specific get_termination method is implemented in subclasses
    """

    def __init__(self, config):  # 初始化方法，接收配置参数
        self.config = config  # 将配置参数保存为实例属性

    @abstractmethod
    def get_termination(self, task, env, agent_id, info={}):  # 定义抽象方法get_termination，子类必须实现
        """
        Return whether the episode should terminate.
        Overwritten by subclasses.

        Args:
            task: task instance
            env: environment instance

        Returns:
            (tuple): (done, success, info)
        """
        raise NotImplementedError  # 抛出NotImplementedError异常，要求子类必须重写此方法

    def log(self, msg):  # 定义日志记录方法，接收消息参数
        logging.debug(msg)  # 使用logging模块的debug级别记录消息
