"""
# @Author: ywwsnowboy@outlook.com
# @Date: 2025-10-20 18:51:49
# @LastEditors: ywwsnowboy@outlook.com
# @LastEditTime: 2025-10-21 10:46:41
# @FilePath: /CloseAirCombat/envs/JSBSim/termination_conditions/overload.py
# @Description: 
# @Input: 
# @Output: 
# @
# @Copyright (c) 2025 by ywwsnowboy@outlook.com, All Rights Reserved. 
"""
import math  # 导入数学库，用于数学计算
from .termination_condition_base import BaseTerminationCondition  # 从当前包导入基础终止条件类
from ..core.catalog import Catalog as c  # 从上级包的core模块导入Catalog类并重命名为c


class Overload(BaseTerminationCondition):  # 定义Overload类，继承自BaseTerminationCondition
    """
    Overload
    End up the simulation if acceleration are too high.
    """

    def __init__(self, config):  # 初始化方法，接收配置参数
        super().__init__(config)  # 调用父类的初始化方法
        self.acceleration_limit_x = getattr(config, 'acceleration_limit_x', 10.0)  # unit: g  # 从配置中获取X轴加速度限制，默认值为10.0g
        self.acceleration_limit_y = getattr(config, 'acceleration_limit_y', 10.0)  # unit: g  # 从配置中获取Y轴加速度限制，默认值为10.0g
        self.acceleration_limit_z = getattr(config, 'acceleration_limit_z', 10.0)  # unit: g  # 从配置中获取Z轴加速度限制，默认值为10.0g

    def get_termination(self, task, env, agent_id, info={}):  # 终止条件判断方法，接收任务实例、环境实例、代理ID和附加信息
        """
        Return whether the episode should terminate.
        End up the simulation if acceleration are too high.

        Args:
            task: task instance
            env: environment instance

        Returns:
            (tuple): (done, success, info)
        """
        done = self._judge_overload(env.agents[agent_id])  # 调用内部方法判断是否过载
        if done:  # 如果检测到过载
            env.agents[agent_id].crash()  # 使代理坠毁
            self.log(f'{agent_id} acceleration is too high! Total Steps={env.current_step}')  # 记录日志信息
        success = False  # 设置成功标志为False
        return done, success, info  # 返回终止标志、成功标志和附加信息

    def _judge_overload(self, sim):  # 内部方法，判断是否过载，接收仿真实例
        flag_overload = False  # 初始化过载标志为False
        if sim.get_property_value(c.simulation_sim_time_sec) > 10:  # 如果仿真时间超过10秒
            if math.fabs(sim.get_property_value(c.accelerations_n_pilot_x_norm)) > self.acceleration_limit_x \
                    or math.fabs(sim.get_property_value(c.accelerations_n_pilot_y_norm)) > self.acceleration_limit_y \
                    or math.fabs(sim.get_property_value(c.accelerations_n_pilot_z_norm) + 1) > self.acceleration_limit_z:  # 判断各轴加速度是否超过限制
                flag_overload = True  # 设置过载标志为True
        return flag_overload  # 返回过载标志
