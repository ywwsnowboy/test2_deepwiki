"""
# @Author: ywwsnowboy@outlook.com
# @Date: 2025-10-20 18:51:49
# @LastEditors: ywwsnowboy@outlook.com
# @LastEditTime: 2025-10-21 10:54:54
# @FilePath: /CloseAirCombat/envs/JSBSim/test/test_baseline_use_obs.py
# @Description: 
# @Input: 
# @Output: 
# @
# @Copyright (c) 2025 by ywwsnowboy@outlook.com, All Rights Reserved. 
"""
from abc import ABC  # 从abc模块导入ABC类，用于定义抽象基类
import sys  # 导入sys模块，用于系统相关操作
import os  # 导入os模块，用于操作系统相关操作
# Deal with import error  # 处理导入错误
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))))  # 添加项目根目录到Python路径，解决导入问题
import torch  # 导入PyTorch库，用于深度学习相关操作
import numpy as np  # 导入NumPy库，用于数值计算
from typing import Literal  # 从typing模块导入Literal类型注解
import matplotlib.pyplot as plt  # 导入matplotlib.pyplot，用于绘图
from abc import ABC, abstractmethod  # 从abc模块导入ABC类和abstractmethod装饰器
from envs.JSBSim.envs import SingleCombatEnv  # 从环境目录导入SingleCombatEnv类
from envs.JSBSim.utils.utils import get_root_dir  # 从工具目录导入get_root_dir函数
from envs.JSBSim.model.baseline_actor import BaselineActor  # 从模型目录导入BaselineActor类

class BaselineAgent(ABC):  # 定义基线智能体抽象类，继承自ABC
    def __init__(self, agent_id) -> None:  # 初始化方法，接收智能体ID参数
        self.model_path = get_root_dir() + '/model/baseline_model.pt'  # 获取模型文件路径
        self.actor = BaselineActor()  # 创建BaselineActor实例
        self.actor.load_state_dict(torch.load(self.model_path, weights_only=True))  # 加载预训练模型权重
        self.actor.eval()  # 设置模型为评估模式
        self.agent_id = agent_id  # 保存智能体ID
        self.reset()  # 调用重置方法

    def reset(self):  # 重置方法
        self.rnn_states = np.zeros((1, 1, 128))  # 初始化RNN状态为零矩阵

    @abstractmethod
    def set_delta_value(self, observation):  # 定义抽象方法set_delta_value，子类必须实现
        raise NotImplementedError  # 抛出NotImplementedError异常

    def get_observation(self, observation, delta_value):  # 获取观测值方法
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
        norm_obs = np.zeros(12)  # 初始化归一化观测值数组
        norm_obs[:3] = delta_value  # 设置前3个观测值为delta值
        norm_obs[3:12] = observation[:9]  # 设置后9个观测值为原始观测值
        norm_obs = np.expand_dims(norm_obs, axis=0)  # dim: (1,12)  # 扩展维度以匹配模型输入
        return norm_obs  # 返回归一化观测值

    def get_action(self, observation):  # 获取动作方法
        delta_value = self.set_delta_value(observation[self.agent_id])  # 获取delta值
        obs = self.get_observation(observation[self.agent_id], delta_value)  # 获取观测值
        _action, self.rnn_states = self.actor(obs, self.rnn_states)  # 通过模型获取动作和新的RNN状态
        action = _action.detach().cpu().numpy().squeeze()  # 将动作张量转换为NumPy数组
        return action  # 返回动作


class PursueAgent(BaselineAgent):  # 定义追击智能体类，继承自BaselineAgent
    def __init__(self, agent_id) -> None:  # 初始化方法，接收智能体ID参数
        super().__init__(agent_id)  # 调用父类初始化方法

    def set_delta_value(self, observation):  # 实现父类的抽象方法
        delta_altitude = observation[10]  # 获取高度差
        delta_heading = observation[14]*observation[11]  # 计算航向差
        delta_velocity = observation[9]  # 获取速度差
        return np.array([delta_altitude, delta_heading, delta_velocity])  # 返回delta值数组


class ManeuverAgent(BaselineAgent):  # 定义机动智能体类，继承自BaselineAgent
    def __init__(self, agent_id, maneuver: Literal['l', 'r', 'n']) -> None:  # 初始化方法，接收智能体ID和机动类型参数
        super().__init__(agent_id)  # 调用父类初始化方法
        self.turn_interval = 7         # unit: s  # 设置转弯间隔为7秒
        self.env_time_interval = 0.2   # unit: 0.2s  # 设置环境时间间隔为0.2秒
        self.dodge_missile = True      # start turn when missile is detected, if set true  # 设置是否躲避导弹标志
        if maneuver == 'l':  # 根据机动类型设置目标航向列表
            self.delta_heading_list = [0, 0, 0, 0]  # 左转机动的目标航向列表
        elif maneuver == 'r':
            self.delta_heading_list = [np.pi/2, 0, 0, 0]  # 右转机动的目标航向列表
        elif maneuver == 'n':
            self.delta_heading_list = [np.pi/2, np.pi/2, 0, 0]  # 正常机动的目标航向列表

        self.target_altitude_list = [6096] * 4  # 设置目标高度列表（英尺）
        self.target_velocity_list = [243] * 4  # 设置目标速度列表（米/秒）

    def reset(self):  # 重置方法
        self.step = 0  # 初始化步数计数器
        self.rnn_states = np.zeros((1, 1, 128))  # 初始化RNN状态为零矩阵

    def set_delta_value(self, observation):  # 实现父类的抽象方法
        step_list = np.arange(1, len(self.delta_heading_list)+1) * self.turn_interval / self.env_time_interval  # 计算步数列表
        if not self.dodge_missile or (len(observation) > 15 and observation[15] != 0):  # 如果不躲避导弹或检测到导弹警告
            for i, interval in enumerate(step_list):  # 遍历步数列表
                if self.step <= interval:  # 如果当前步数小于等于间隔
                    break
            delta_heading = self.delta_heading_list[i]  # 获取航向差
            delta_altitude = (self.target_altitude_list[i] - observation[0]*5000) / 1000  # 计算高度差
            delta_velocity = (self.target_velocity_list[i] - observation[5]*340) / 340  # 计算速度差
            self.step += 1  # 增加步数计数器
        else:  # 否则
            delta_heading = 0  # 航向差为0
            delta_altitude = 0  # 高度差为0
            delta_velocity = 0  # 速度差为0

        return np.array([delta_altitude, delta_heading, delta_velocity])  # 返回delta值数组


def test_maneuver():  # 定义测试机动函数
    env = SingleCombatEnv(config_name='1v1/DodgeMissile/Selfplay')  # 创建单机对战环境实例
    env.seed(0)  # 设置环境随机种子
    obs = env.reset()  # 重置环境并获取初始观测值
    env.render()  # 渲染环境
    agent0 = ManeuverAgent(agent_id=0, maneuver='n')  # 创建机动智能体实例
    agent1 = PursueAgent(agent_id=1)  # 创建追击智能体实例
    reward_list = []  # 初始化奖励列表
    step = 0  # 初始化步数计数器
    bloods_list = []  # 初始化血量列表
    while True:  # 循环执行
        actions = [agent0.get_action(obs), agent1.get_action(obs)]  # 获取两个智能体的动作
        obs, reward, done, info = env.step(actions)  # 执行动作并获取结果
        env.render()  # 渲染环境
        bloods = [env.agents[agent_id].bloods for agent_id in env.agents.keys()]  # 获取所有智能体的血量
        print(f"step:{step}, bloods:{bloods}")  # 打印步数和血量信息
        reward_list.append(reward[0])  # 将奖励添加到列表
        if np.array(done).all():  # 如果所有智能体都完成
            print(info)  # 打印信息
            break
        step += 1  # 增加步数计数器
    
    env.seed(0)  # 设置环境随机种子
    obs = env.reset()  # 重置环境并获取初始观测值
    env.render()  # 渲染环境
    agent0 = ManeuverAgent(agent_id=0, maneuver='n')  # 创建机动智能体实例
    agent1 = PursueAgent(agent_id=1)  # 创建追击智能体实例
    reward_list = []  # 初始化奖励列表
    step = 0  # 初始化步数计数器
    bloods_list = []  # 初始化血量列表
    while True:  # 循环执行
        actions = [agent0.get_action(obs), agent1.get_action(obs)]  # 获取两个智能体的动作
        obs, reward, done, info = env.step(actions)  # 执行动作并获取结果
        env.render()  # 渲染环境
        bloods = [env.agents[agent_id].bloods for agent_id in env.agents.keys()]  # 获取所有智能体的血量
        print(f"step:{step}, bloods:{bloods}")  # 打印步数和血量信息
        reward_list.append(reward[0])  # 将奖励添加到列表
        if np.array(done).all():  # 如果所有智能体都完成
            print(info)  # 打印信息
            break
        step += 1  # 增加步数计数器
    plt.plot(reward_list)  # 绘制奖励曲线
    # plt.savefig('rewards.png')  # 保存奖励图像


if __name__ == '__main__':  # 主程序入口
    test_maneuver()  # 调用测试机动函数