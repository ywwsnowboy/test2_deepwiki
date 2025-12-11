from abc import ABC  # 从abc模块导入ABC类，用于定义抽象基类
import sys  # 导入sys模块，用于系统相关操作
import os  # 导入os模块，用于操作系统相关操作
# Deal with import error
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))))  # 添加项目根目录到Python路径，解决导入问题
import torch  # 导入PyTorch库，用于深度学习相关操作
import numpy as np  # 导入NumPy库，用于数值计算
import matplotlib.pyplot as plt  # 导入matplotlib.pyplot，用于绘图
from abc import ABC, abstractmethod  # 从abc模块导入ABC类和abstractmethod装饰器
from typing import Literal  # 从typing模块导入Literal类型注解
from envs.JSBSim.core.catalog import Catalog as c  # 从核心目录导入Catalog类并重命名为c
from envs.JSBSim.utils.utils import in_range_rad, get_root_dir  # 从工具目录导入工具函数
from envs.JSBSim.envs import SingleCombatEnv, SingleControlEnv  # 从环境目录导入环境类
from envs.JSBSim.model.baseline_actor import BaselineActor  # 从模型目录导入BaselineActor类


class BaselineAgent(ABC):  # 定义基线智能体抽象类，继承自ABC
    def __init__(self, agent_id) -> None:  # 初始化方法，接收智能体ID参数
        self.model_path = get_root_dir() + '/model/baseline_model.pt'  # 获取模型文件路径
        self.actor = BaselineActor()  # 创建BaselineActor实例
        self.actor.load_state_dict(torch.load(self.model_path, weights_only=True))  # 加载预训练模型权重
        self.actor.eval()  # 设置模型为评估模式
        self.agent_id = agent_id  # 保存智能体ID
        self.state_var = [  # 定义状态变量列表
            c.delta_altitude,                   #  0. delta_h   (unit: m) # 0. 高度差 (单位: 米)
            c.delta_heading,                    #  1. delta_heading  (unit: °) # 1. 航向差 (单位: 度)
            c.delta_velocities_u,               #  2. delta_v   (unit: m/s) # 2. 速度差 (单位: 米/秒)
            c.attitude_roll_rad,                #  3. roll      (unit: rad) # 3. 滚转角 (单位: 弧度)
            c.attitude_pitch_rad,               #  4. pitch     (unit: rad) # 4. 俯仰角 (单位: 弧度)
            c.velocities_u_mps,                 #  5. v_body_x   (unit: m/s) # 5. 机体坐标系x轴速度 (单位: 米/秒)
            c.velocities_v_mps,                 #  6. v_body_y   (unit: m/s) # 6. 机体坐标系y轴速度 (单位: 米/秒)
            c.velocities_w_mps,                 #  7. v_body_z   (unit: m/s) # 7. 机体坐标系z轴速度 (单位: 米/秒)
            c.velocities_vc_mps,                #  8. vc        (unit: m/s) # 8. 真空速 (单位: 米/秒)
            c.position_h_sl_m                   #  9. altitude  (unit: m) # 9. 海拔高度 (单位: 米)
        ]
        self.reset()  # 调用重置方法

    def reset(self):  # 重置方法
        self.rnn_states = np.zeros((1, 1, 128))  # 初始化RNN状态为零矩阵

    @abstractmethod
    def set_delta_value(self, env, task):  # 定义抽象方法set_delta_value，子类必须实现
        raise NotImplementedError  # 抛出NotImplementedError异常

    def get_observation(self, env, task, delta_value):  # 获取观测值方法
        uid = list(env.agents.keys())[self.agent_id]  # 获取当前智能体的UID
        obs = env.agents[uid].get_property_values(self.state_var)  # 获取状态变量值
        norm_obs = np.zeros(12)  # 初始化归一化观测值数组
        norm_obs[0] = delta_value[0] / 1000          #  0. ego delta altitude  (unit: 1km)  # 归一化高度差
        norm_obs[1] = in_range_rad(delta_value[1])   #  1. ego delta heading   (unit rad)  # 归一化航向差
        norm_obs[2] = delta_value[2] / 340           #  2. ego delta velocities_u  (unit: mh)  # 归一化速度差
        norm_obs[3] = obs[9] / 5000                  #  3. ego_altitude (unit: km)  # 归一化高度
        norm_obs[4] = np.sin(obs[3])                 #  4. ego_roll_sin  # 滚转角正弦值
        norm_obs[5] = np.cos(obs[3])                 #  5. ego_roll_cos  # 滚转角余弦值
        norm_obs[6] = np.sin(obs[4])                 #  6. ego_pitch_sin  # 俯仰角正弦值
        norm_obs[7] = np.cos(obs[4])                 #  7. ego_pitch_cos  # 俯仰角余弦值
        norm_obs[8] = obs[5] / 340                   #  8. ego_v_x   (unit: mh)  # 归一化x轴速度
        norm_obs[9] = obs[6] / 340                   #  9. ego_v_y    (unit: mh)  # 归一化y轴速度
        norm_obs[10] = obs[7] / 340                  #  10. ego_v_z    (unit: mh)  # 归一化z轴速度
        norm_obs[11] = obs[8] / 340                  #  11. ego_vc        (unit: mh)  # 归一化真空速
        norm_obs = np.expand_dims(norm_obs, axis=0)  # dim: (1,12)  # 扩展维度以匹配模型输入
        return norm_obs  # 返回归一化观测值

    def get_action(self, env, task):  # 获取动作方法
        delta_value = self.set_delta_value(env, task)  # 获取delta值
        observation = self.get_observation(env, task, delta_value)  # 获取观测值
        _action, self.rnn_states = self.actor(observation, self.rnn_states)  # 通过模型获取动作和新的RNN状态
        action = _action.detach().cpu().numpy().squeeze()  # 将动作张量转换为NumPy数组
        return action  # 返回动作


class PursueAgent(BaselineAgent):  # 定义追击智能体类，继承自BaselineAgent
    def __init__(self, agent_id) -> None:  # 初始化方法，接收智能体ID参数
        super().__init__(agent_id)  # 调用父类初始化方法

    def set_delta_value(self, env, task):  # 实现父类的抽象方法
        # NOTE: only adapt for 1v1
        ego_uid, enm_uid = list(env.agents.keys())[self.agent_id], list(env.agents.keys())[(self.agent_id+1)%2]  # 获取己方和敌方UID
        ego_x, ego_y, ego_z = env.agents[ego_uid].get_position()  # 获取己方位置
        ego_vx, ego_vy, ego_vz = env.agents[ego_uid].get_velocity()  # 获取己方速度
        enm_x, enm_y, enm_z = env.agents[enm_uid].get_position()  # 获取敌方位置
        # delta altitude
        delta_altitude = enm_z - ego_z  # 计算高度差
        # delta heading
        ego_v = np.linalg.norm([ego_vx, ego_vy])  # 计算己方水平速度
        delta_x, delta_y = enm_x - ego_x, enm_y - ego_y  # 计算水平位置差
        R = np.linalg.norm([delta_x, delta_y])  # 计算水平距离
        proj_dist = delta_x * ego_vx + delta_y * ego_vy  # 计算投影距离
        ego_AO = np.arccos(np.clip(proj_dist / (R * ego_v + 1e-8), -1, 1))  # 计算攻击角度
        side_flag = np.sign(np.cross([ego_vx, ego_vy], [delta_x, delta_y]))  # 计算侧向标志
        delta_heading = ego_AO * side_flag  # 计算航向差
        # delta velocity
        delta_velocity = env.agents[enm_uid].get_property_value(c.velocities_u_mps) - \
                         env.agents[ego_uid].get_property_value(c.velocities_u_mps)  # 计算速度差
        return np.array([delta_altitude, delta_heading, delta_velocity])  # 返回delta值数组


class ManeuverAgent(BaselineAgent):  # 定义机动智能体类，继承自BaselineAgent
    def __init__(self, agent_id, maneuver: Literal['l', 'r', 'n']) -> None:  # 初始化方法，接收智能体ID和机动类型参数
        super().__init__(agent_id)  # 调用父类初始化方法
        self.turn_interval = 30  # 设置转弯间隔
        self.dodge_missile = False # if set true, start turn when missile is detected  # 设置是否躲避导弹标志
        if maneuver == 'l':  # 根据机动类型设置目标航向列表
            self.target_heading_list = [0]
        elif maneuver == 'r':
            self.target_heading_list = [np.pi/2, np.pi/2, np.pi/2, np.pi/2]
        elif maneuver == 'n':
            self.target_heading_list = [np.pi, np.pi, np.pi, np.pi]
        elif maneuver == 'triangle':
            self.target_heading_list = [np.pi/3, np.pi, -np.pi/3]*2
        self.target_altitude_list = [6000] * 6  # 设置目标高度列表
        self.target_velocity_list = [243]  * 6  # 设置目标速度列表

    def reset(self):  # 重置方法
        self.step = 0  # 初始化步数计数器
        self.rnn_states = np.zeros((1, 1, 128))  # 初始化RNN状态为零矩阵
        self.init_heading = None  # 初始化初始航向为None

    def set_delta_value(self, env, task):  # 实现父类的抽象方法
        step_list = np.arange(1, len(self.target_heading_list)+1) * self.turn_interval / env.time_interval  # 计算步数列表
        uid = list(env.agents.keys())[self.agent_id]  # 获取当前智能体UID
        cur_heading = env.agents[uid].get_property_value(c.attitude_heading_true_rad)  # 获取当前航向
        if self.init_heading is None:  # 如果初始航向未设置
            self.init_heading = cur_heading  # 设置初始航向
        if not self.dodge_missile or task._check_missile_warning(env, self.agent_id) is not None:  # 如果不躲避导弹或检测到导弹警告
            for i, interval in enumerate(step_list):  # 遍历步数列表
                if self.step <= interval:  # 如果当前步数小于等于间隔
                    break
            delta_heading = self.init_heading + self.target_heading_list[i] - cur_heading  # 计算航向差
            delta_altitude = self.target_altitude_list[i] - env.agents[uid].get_property_value(c.position_h_sl_m)  # 计算高度差
            delta_velocity = self.target_velocity_list[i] - env.agents[uid].get_property_value(c.velocities_u_mps)  # 计算速度差
            self.step += 1  # 增加步数计数器
        else:  # 否则
            delta_heading = self.init_heading  - cur_heading  # 计算航向差
            delta_altitude = 6000 - env.agents[uid].get_property_value(c.position_h_sl_m)  # 计算高度差
            delta_velocity = 243 - env.agents[uid].get_property_value(c.velocities_u_mps)  # 计算速度差

        return np.array([delta_altitude, delta_heading, delta_velocity])  # 返回delta值数组


def test_maneuver():  # 定义测试机动函数
    env = SingleCombatEnv(config_name='1v1/NoWeapon/test/opposite')  # 创建单机对战环境实例
    obs = env.reset()  # 重置环境并获取初始观测值
    env.render(filepath="control.txt.acmi")  # 渲染环境并保存到文件
    agent0 = ManeuverAgent(agent_id=0, maneuver='triangle')  # 创建机动智能体实例
    agent1 = PursueAgent(agent_id=1)  # 创建追击智能体实例
    reward_list = []  # 初始化奖励列表
    while True:  # 循环执行
        action0 = agent0.get_action(env, env.task)  # 获取智能体0的动作
        action1 = agent1.get_action(env, env.task)  # 获取智能体1的动作
        actions = [action0, action1]  # 组合动作
        obs, reward, done, info = env.step(actions)  # 执行动作并获取结果
        env.render(filepath="control.txt.acmi")  # 渲染环境并保存到文件
        reward_list.append(reward[0])  # 将奖励添加到列表
        if np.array(done).all():  # 如果所有智能体都完成
            print(info)  # 打印信息
            break
    # plt.plot(reward_list)
    # plt.savefig('rewards.png')


if __name__ == '__main__':  # 主程序入口
    test_maneuver()  # 调用测试机动函数