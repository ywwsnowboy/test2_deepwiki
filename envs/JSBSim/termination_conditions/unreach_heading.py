"""
# @Author: ywwsnowboy@outlook.com
# @Date: 2025-10-20 18:51:49
# @LastEditors: ywwsnowboy@outlook.com
# @LastEditTime: 2025-10-23 11:17:37
# @FilePath: /CloseAirCombat/envs/JSBSim/termination_conditions/unreach_heading.py
# @Description: 
# @Input: 
# @Output: 
# @
# @Copyright (c) 2025 by ywwsnowboy@outlook.com, All Rights Reserved. 
"""
import math  # 导入数学模块，用于数学计算
from ..core.catalog import Catalog as c  # 从上级core目录导入Catalog类并重命名为c
from .termination_condition_base import BaseTerminationCondition  # 从当前包导入基础终止条件类


class UnreachHeading(BaseTerminationCondition):  # 定义未到达航向类，继承自基础终止条件类
    """
    UnreachHeading [0, 1]
    End up the simulation if the aircraft didn't reach the target heading or attitude in limited time.
    """

    def __init__(self, config):  # 初始化方法，接收配置参数
        super().__init__(config)  # 调用父类的初始化方法
        uid = list(config.aircraft_configs.keys())[0]  # 获取飞机配置中的第一个uid
        aircraft_config = config.aircraft_configs[uid]  # 获取对应uid的飞机配置
        self.max_heading_increment = aircraft_config['max_heading_increment']  # 从飞机配置中获取最大航向增量
        self.max_altitude_increment = aircraft_config['max_altitude_increment']  # 从飞机配置中获取最大高度增量
        self.max_velocities_u_increment = aircraft_config['max_velocities_u_increment']  # 从飞机配置中获取最大速度u分量增量
        self.check_interval = aircraft_config['check_interval']  # 从飞机配置中获取检查间隔
        self.increment_size = [0.2, 0.4, 0.6, 0.8, 1.0] + [1.0] * 10  # 定义增量大小数组，前5个值递增，后10个值为1.0

    def get_termination(self, task, env, agent_id, info={}):  # 实现终止条件判断方法
        """
        Return whether the episode should terminate.
        End up the simulation if the aircraft didn't reach the target heading in limited time.

        Args:
            task: task instance
            env: environment instance

        Returns:Q
            (tuple): (done, success, info)
        """
        done = False  # 初始化终止标志为False
        success = False  # 初始化成功标志为False
        cur_step = info['current_step']  # 从info中获取当前步数
        check_time = env.agents[agent_id].get_property_value(c.heading_check_time)  # 获取航向检查时间
        # check heading when simulation_time exceed check_time
        if env.agents[agent_id].get_property_value(c.simulation_sim_time_sec) >= check_time:  # 如果仿真时间超过检查时间
            if math.fabs(env.agents[agent_id].get_property_value(c.delta_heading)) > 10:  # 如果航向偏差绝对值大于10度
                done = True  # 设置终止标志为True
            # if current target heading is reached, random generate a new target heading
            else:  # 如果当前目标航向已到达
                # 确保heading_turn_counts不超出increment_size列表范围
                if env.heading_turn_counts >= len(self.increment_size):
                    env.heading_turn_counts = len(self.increment_size) - 1
                delta = self.increment_size[env.heading_turn_counts]  # 根据转向次数获取增量大小
                delta_heading = env.np_random.uniform(-delta, delta) * self.max_heading_increment  # 随机生成航向增量
                delta_altitude = env.np_random.uniform(-delta, delta) * self.max_altitude_increment  # 随机生成高度增量
                delta_velocities_u = env.np_random.uniform(-delta, delta) * self.max_velocities_u_increment  # 随机生成速度u分量增量
                new_heading = env.agents[agent_id].get_property_value(c.target_heading_deg) + delta_heading  # 计算新航向
                new_heading = (new_heading + 360) % 360  # 确保航向在0-360度范围内
                new_altitude = env.agents[agent_id].get_property_value(c.target_altitude_ft) + delta_altitude  # 计算新高度
                new_altitude = max(new_altitude, 15000) # assert the value in safe region  # 确保高度在安全区域内(不低于15000英尺)
                new_velocities_u = env.agents[agent_id].get_property_value(c.target_velocities_u_mps) + delta_velocities_u  # 计算新速度u分量
                new_velocities_u = max(new_velocities_u, 120.) # assert the value in safe region  # 确保速度u分量在安全区域内(不低于120米/秒)
                env.agents[agent_id].set_property_value(c.target_heading_deg, new_heading)  # 设置新的目标航向
                env.agents[agent_id].set_property_value(c.target_altitude_ft, new_altitude)  # 设置新的目标高度
                env.agents[agent_id].set_property_value(c.target_velocities_u_mps, new_velocities_u)  # 设置新的目标速度u分量
                env.agents[agent_id].set_property_value(c.heading_check_time, check_time + self.check_interval)  # 更新航向检查时间
                env.heading_turn_counts += 1  # 增加转向次数计数
                self.log(f'current_step:{cur_step} target_heading:{new_heading} '
                         f'target_altitude_ft:{new_altitude} target_velocities_u_mps:{new_velocities_u}')  # 记录日志信息
        if done:  # 如果已终止
            self.log(f'agent[{agent_id}] unreached heading. Total Steps={env.current_step}')  # 记录未到达航向的日志
            info['heading_turn_counts'] = env.heading_turn_counts  # 将转向次数添加到info中
        success = False  # 设置成功标志为False
        return done, success, info  # 返回终止状态、成功标志和附加信息
