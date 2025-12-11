"""
# @Author: ywwsnowboy@outlook.com
# @Date: 2025-10-20 18:51:49
# @LastEditors: ywwsnowboy@outlook.com
# @LastEditTime: 2025-10-21 09:52:49
# @FilePath: /CloseAirCombat/envs/JSBSim/model/baseline.py
# @Description: 
# @Input: 
# @Output: 
# @
# @Copyright (c) 2025 by ywwsnowboy@outlook.com, All Rights Reserved. 
"""
from abc import ABC  # 从abc模块导入ABC类，用于定义抽象基类
import sys  # 导入sys模块，用于处理系统相关的操作
import os  # 导入os模块，用于处理操作系统相关的功能
# Deal with import error  # 处理导入错误的注释
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))))  # 将项目根目录添加到Python路径中，以解决模块导入问题
import torch  # 导入PyTorch库，用于张量计算和深度学习操作
import numpy as np  # 导入NumPy库，用于数值计算
from typing import Literal  # 从typing模块导入Literal类型，用于类型提示
import matplotlib.pyplot as plt  # 导入matplotlib.pyplot模块，用于绘图
from abc import ABC, abstractmethod  # 从abc模块导入ABC类和abstractmethod装饰器，用于定义抽象基类和抽象方法
from ..utils.utils import get_root_dir  # 从上级目录的utils模块导入get_root_dir函数，用于获取项目根目录
from .baseline_actor import BaselineActor  # 从当前目录的baseline_actor模块导入BaselineActor类


class BaselineAgent(ABC):  # 定义BaselineAgent基类，继承自ABC抽象基类
    def __init__(self, agent_id) -> None:  # 初始化函数，接收agent_id参数
        self.model_path = get_root_dir() + '/model/baseline_model.pt'  # 设置模型文件路径
        self.actor = BaselineActor()  # 创建BaselineActor实例
        self.actor.load_state_dict(torch.load(self.model_path, map_location=torch.device('cpu'), weights_only=True))  # 加载预训练模型权重
        self.actor.eval()  # 设置模型为评估模式
        self.agent_id = agent_id  # 保存agent_id
        self.reset()  # 重置agent状态

    def reset(self):  # 重置函数
        self.rnn_states = np.zeros((1, 1, 128))  # 初始化RNN状态为零矩阵

    @abstractmethod  # 抽象方法装饰器
    def set_delta_value(self, observation):  # 定义抽象方法set_delta_value，子类必须实现
        raise NotImplementedError  # 抛出NotImplementedError异常

    def get_observation(self, observation, delta_value):  # 获取观察值函数
        '''
        construct baseline observation from task observation 

        Baseline  observation:
        #  0. ego delta altitude      (unit: 1km)
        #  1. ego delta heading       (unit rad)
        #  2. ego delta velocities_u  (unit: mh)
        #  3. ego_altitude            (unit: 5km)
        #  4. ego_roll_sin
        #  5. ego_roll_cos
        #  6. ego_pitch_sin
        #  7. ego_pitch_cos
        #  8. ego_body_v_x            (unit: mh)
        #  9. ego_body_v_y            (unit: mh)
        #  10. ego_body_v_z           (unit: mh)
        #  11. ego_vc                 (unit: mh)
        '''
        norm_obs = np.zeros(12)  # 创建12维零数组作为标准化观察值
        norm_obs[:3] = delta_value  # 将delta_value赋值给前3个元素
        norm_obs[3:12] = observation[:9]  # 将observation的前9个元素赋值给第4到第12个元素
        norm_obs = np.expand_dims(norm_obs, axis=0)  # dim: (1,12)  # 扩展维度以匹配模型输入要求
        return norm_obs  # 返回标准化观察值

    def get_action(self, observation):  # 获取动作函数
        delta_value = self.set_delta_value(observation[self.agent_id])  # 根据观察值计算delta_value
        obs = self.get_observation(observation[self.agent_id], delta_value)  # 获取标准化观察值
        _action, self.rnn_states = self.actor(obs, self.rnn_states)  # 通过actor模型获取动作和更新RNN状态
        action = _action.detach().cpu().numpy().squeeze()  # 将动作张量转换为NumPy数组并去除多余维度
        return action  # 返回动作


class PursueAgent(BaselineAgent):  # 定义PursueAgent类，继承自BaselineAgent
    def __init__(self, agent_id) -> None:  # 初始化函数，接收agent_id参数
        super().__init__(agent_id)  # 调用父类初始化函数

    def set_delta_value(self, observation):  # 实现父类的抽象方法
        delta_altitude = observation[10]  # 从观察值中提取高度差
        delta_heading = observation[14]*observation[11]  # 计算航向差
        delta_velocity = observation[9]  # 从观察值中提取速度差
        return np.array([delta_altitude, delta_heading, delta_velocity])  # 返回delta值数组


class ManeuverAgent(BaselineAgent):  # 定义ManeuverAgent类，继承自BaselineAgent
    def __init__(self, agent_id, maneuver: Literal['l', 'r', 'n']) -> None:  # 初始化函数，接收agent_id和maneuver参数
        super().__init__(agent_id)  # 调用父类初始化函数
        self.turn_interval = 7         # unit: s  # 设置转弯间隔为7秒
        self.env_time_interval = 0.2   # unit: s  # 设置环境时间间隔为0.2秒
        self.dodge_missile = True      # start turn when missile is detected, if set true  # 设置是否躲避导弹标志
        if maneuver == 'l':  # 如果maneuver为'l'
            self.delta_heading_list = [0, 0, 0, 0]  # 设置左转航向列表
        elif maneuver == 'r':  # 如果maneuver为'r'
            self.delta_heading_list = [np.pi/2, 0, 0, 0]  # 设置右转航向列表
        elif maneuver == 'n':  # 如果maneuver为'n'
            self.delta_heading_list = [np.pi/2, np.pi/2, 0, 0]  # 设置正常航向列表
        self.target_altitude_list = [6096] * 4  # 设置目标高度列表
        self.target_velocity_list = [243] * 4  # 设置目标速度列表

    def reset(self):  # 重置函数
        self.step = 0  # 重置步数计数器
        self.rnn_states = np.zeros((1, 1, 128))  # 重置RNN状态

    def set_delta_value(self, observation):  # 实现父类的抽象方法
        step_list = np.arange(1, len(self.delta_heading_list) + 1) * self.turn_interval / self.env_time_interval  # 计算步数列表
        if not self.dodge_missile or (len(observation) > 15 and observation[15] != 0):  # 如果不躲避导弹或检测到导弹
            for i, interval in enumerate(step_list):  # 遍历步数列表
                if self.step <= interval:  # 如果当前步数小于等于间隔
                    break  # 跳出循环
            delta_heading = self.delta_heading_list[i]  # 获取航向差
            delta_altitude = (self.target_altitude_list[i] - observation[0] * 5000) / 1000  # 计算高度差
            delta_velocity = (self.target_velocity_list[i] - observation[5] * 340) / 340  # 计算速度差
            self.step += 1  # 步数加1
        else:  # 否则
            delta_heading = 0  # 航向差为0
            delta_altitude = (6096 - observation[0] * 5000) / 1000  # 计算高度差
            delta_velocity = (243 - observation[5] * 340) / 340  # 计算速度差
        return np.array([delta_altitude, delta_heading, delta_velocity])  # 返回delta值数组
