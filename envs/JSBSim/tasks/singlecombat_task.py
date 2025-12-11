"""
# @Author: ywwsnowboy@outlook.com
# @Date: 2025-10-22 19:48:01
# @LastEditors: ywwsnowboy@outlook.com
# @LastEditTime: 2025-10-24 11:13:16
# @FilePath: /CloseAirCombat/envs/JSBSim/tasks/singlecombat_task.py
# @Description: 
# @Input: 
# @Output: 
# @
# @Copyright (c) 2025 by ywwsnowboy@outlook.com, All Rights Reserved. 
"""
import torch  # PyTorch深度学习框架，用于构建神经网络模型
import numpy as np  # NumPy科学计算库，用于数组和矩阵运算
from gymnasium import spaces  # Gymnasium环境库中的空间模块，用于定义动作和观测空间
from typing import Literal  # Python类型提示模块，用于字面量类型注解
from .task_base import BaseTask  # 从当前包导入BaseTask基类
from ..core.simulatior import AircraftSimulator  # 从上级包的core模块导入AircraftSimulator飞行器模拟器
from ..core.catalog import Catalog as c  # 从上级包的core模块导入Catalog类并重命名为c，用于访问飞行器状态变量
from ..termination_conditions import ExtremeState, LowAltitude, Overload, Timeout, SafeReturn  # 从上级包导入各种终止条件类
from ..reward_functions import AltitudeReward, PostureReward, EventDrivenReward  # 从上级包导入各种奖励函数类
from ..utils.utils import get_AO_TA_R, get2d_AO_TA_R, in_range_rad, LLA2NEU, get_root_dir  # 从上级包的utils模块导入工具函数
from ..model.baseline_actor import BaselineActor  # 从上级包的model模块导入BaselineActor基线演员类


class SingleCombatTask(BaseTask):  # 单机对抗任务类，继承自BaseTask基类
    def __init__(self, config):  # 初始化方法，接收配置参数
        super().__init__(config)  # 调用父类BaseTask的初始化方法
        self.use_baseline = getattr(self.config, 'use_baseline', False)  # 获取是否使用基线代理的配置，如果没有则默认为False
        self.use_artillery = getattr(self.config, 'use_artillery', False)  # 获取是否使用火炮系统的配置，如果没有则默认为False
        if self.use_baseline:  # 如果使用基线代理
            self.baseline_agent = self.load_agent(self.config.baseline_type)  # 加载基线代理

        # 定义奖励函数列表，包含高度奖励、姿态奖励和事件驱动奖励
        self.reward_functions = [
            AltitudeReward(self.config),  # 高度奖励函数
            PostureReward(self.config),  # 姿态奖励函数
            EventDrivenReward(self.config)  # 事件驱动奖励函数
        ]

        # 定义终止条件列表，包含低高度、极端状态、过载、安全返回和超时条件
        self.termination_conditions = [
            LowAltitude(self.config),  # 低高度终止条件
            ExtremeState(self.config),  # 极端状态终止条件
            Overload(self.config),  # 过载终止条件
            SafeReturn(self.config),  # 安全返回终止条件
            Timeout(self.config),  # 超时终止条件
        ]

    @property
    def num_agents(self) -> int:  # 定义智能体数量属性，返回整数类型
        return 2 if not self.use_baseline else 1  # 如果不使用基线代理返回2个智能体，否则返回1个智能体

    def load_variables(self):  # 加载环境变量方法，定义状态、动作和渲染变量
        self.state_var = [  # 定义状态变量列表，包含飞行器的位置、姿态、速度、加速度等信息
            c.position_long_gc_deg,             # 0. 经度 (单位: °)
            c.position_lat_geod_deg,            # 1. 纬度 (单位: °)
            c.position_h_sl_m,                  # 2. 高度 (单位: m)
            c.attitude_roll_rad,                # 3. 滚转角 (单位: rad)
            c.attitude_pitch_rad,               # 4. 俯仰角 (单位: rad)
            c.attitude_heading_true_rad,        # 5. 偏航角 (单位: rad)
            c.velocities_v_north_mps,           # 6. 北向速度 (单位: m/s)
            c.velocities_v_east_mps,            # 7. 东向速度 (单位: m/s)
            c.velocities_v_down_mps,            # 8. 垂直速度 (单位: m/s)
            c.velocities_u_mps,                 # 9. 机体x轴速度 (单位: m/s)
            c.velocities_v_mps,                 # 10. 机体y轴速度 (单位: m/s)
            c.velocities_w_mps,                 # 11. 机体z轴速度 (单位: m/s)
            c.velocities_vc_mps,                # 12. 真空速 (单位: m/s)
            c.accelerations_n_pilot_x_norm,     # 13. 北向加速度 (单位: G)
            c.accelerations_n_pilot_y_norm,     # 14. 东向加速度 (单位: G)
            c.accelerations_n_pilot_z_norm,     # 15. 垂直加速度 (单位: G)
        ]
        self.action_var = [  # 定义动作变量列表，包含飞行器的控制面指令
            c.fcs_aileron_cmd_norm,             # [-1., 1.] 副翼控制指令
            c.fcs_elevator_cmd_norm,            # [-1., 1.] 升降舵控制指令
            c.fcs_rudder_cmd_norm,              # [-1., 1.] 方向舵控制指令
            c.fcs_throttle_cmd_norm,            # [0.4, 0.9] 油门控制指令
        ]
        self.render_var = [  # 定义渲染变量列表，用于可视化显示
            c.position_long_gc_deg,  # 经度
            c.position_lat_geod_deg,  # 纬度
            c.position_h_sl_m,  # 高度
            c.attitude_roll_rad,  # 滚转角
            c.attitude_pitch_rad,  # 俯仰角
            c.attitude_heading_true_rad,  # 偏航角
        ]

    def load_observation_space(self):  # 加载观测空间方法，定义智能体的观测空间
        self.observation_space = spaces.Box(low=-10, high=10., shape=(15,))  # 定义15维连续观测空间，取值范围[-10, 10]

    def load_action_space(self):  # 加载动作空间方法，定义智能体的动作空间
        # aileron, elevator, rudder, throttle  # 动作空间注释：副翼、升降舵、方向舵、油门
        self.action_space = spaces.MultiDiscrete([41, 41, 41, 30])  # 定义多离散动作空间，分别对应41个副翼动作、41个升降舵动作、41个方向舵动作、30个油门动作

    def get_obs(self, env, agent_id):  # 获取观测值方法，将仿真状态转换为观测空间格式
        """
        Convert simulation states into the format of observation_space

        ------
        Returns: (np.ndarray)
        - ego info
            - [0] ego altitude           (unit: 5km)
            - [1] ego_roll_sin
            - [2] ego_roll_cos
            - [3] ego_pitch_sin
            - [4] ego_pitch_cos
            - [5] ego v_body_x           (unit: mh)
            - [6] ego v_body_y           (unit: mh)
            - [7] ego v_body_z           (unit: mh)
            - [8] ego_vc                 (unit: mh)
        - relative enm info
            - [9] delta_v_body_x         (unit: mh)
            - [10] delta_altitude        (unit: km)
            - [11] ego_AO                (unit: rad) [0, pi]
            - [12] ego_TA                (unit: rad) [0, pi]
            - [13] relative distance     (unit: 10km)
            - [14] side_flag             1 or 0 or -1
        """
        norm_obs = np.zeros(15)  # 初始化15维观测数组
        ego_obs_list = np.array(env.agents[agent_id].get_property_values(self.state_var))  # 获取己方智能体状态变量值
        enm_obs_list = np.array(env.agents[agent_id].enemies[0].get_property_values(self.state_var))  # 获取敌方智能体状态变量值
        # (0) extract feature: [north(km), east(km), down(km), v_n(mh), v_e(mh), v_d(mh)]  # 提取特征：北向、东向、垂直位置和速度
        ego_cur_ned = LLA2NEU(*ego_obs_list[:3], env.center_lon, env.center_lat, env.center_alt)  # 将己方经纬高转换为北东地坐标
        enm_cur_ned = LLA2NEU(*enm_obs_list[:3], env.center_lon, env.center_lat, env.center_alt)  # 将敌方经纬高转换为北东地坐标
        ego_feature = np.array([*ego_cur_ned, *(ego_obs_list[6:9])])  # 构建己方特征向量：位置+速度
        enm_feature = np.array([*enm_cur_ned, *(enm_obs_list[6:9])])  # 构建敌方特征向量：位置+速度
        # (1) ego info normalization  # 己方信息标准化
        norm_obs[0] = ego_obs_list[2] / 5000            # 0. ego altitude   (unit: 5km)  # 高度标准化，单位5km
        norm_obs[1] = np.sin(ego_obs_list[3])           # 1. ego_roll_sin  # 滚转角正弦值
        norm_obs[2] = np.cos(ego_obs_list[3])           # 2. ego_roll_cos  # 滚转角余弦值
        norm_obs[3] = np.sin(ego_obs_list[4])           # 3. ego_pitch_sin  # 俯仰角正弦值
        norm_obs[4] = np.cos(ego_obs_list[4])           # 4. ego_pitch_cos  # 俯仰角余弦值
        norm_obs[5] = ego_obs_list[9] / 340             # 5. ego v_body_x   (unit: mh)  # 机体x轴速度标准化，单位马赫
        norm_obs[6] = ego_obs_list[10] / 340            # 6. ego v_body_y   (unit: mh)  # 机体y轴速度标准化，单位马赫
        norm_obs[7] = ego_obs_list[11] / 340            # 7. ego v_body_z   (unit: mh)  # 机体z轴速度标准化，单位马赫
        norm_obs[8] = ego_obs_list[12] / 340            # 8. ego vc   (unit: mh)  # 真空速标准化，单位马赫
        # (2) relative info w.r.t enm state  # 相对于敌方状态的相对信息
        ego_AO, ego_TA, R, side_flag = get2d_AO_TA_R(ego_feature, enm_feature, return_side=True)  # 计算攻击角、航向角、距离和侧向标志
        norm_obs[9] = (enm_obs_list[9] - ego_obs_list[9]) / 340  # 机体x轴速度差标准化，单位马赫
        norm_obs[10] = (enm_obs_list[2] - ego_obs_list[2]) / 1000  # 高度差标准化，单位km
        norm_obs[11] = ego_AO  # 攻击角，单位弧度
        norm_obs[12] = ego_TA  # 航向角，单位弧度
        norm_obs[13] = R / 10000  # 相对距离标准化，单位10km
        norm_obs[14] = side_flag  # 侧向标志：1(左)、0(正对)、-1(右)
        norm_obs = np.clip(norm_obs, self.observation_space.low, self.observation_space.high)  # 将观测值限制在观测空间范围内
        return norm_obs  # 返回标准化后的观测值

    def normalize_action(self, env, agent_id, action):  # 标准化动作方法，将离散动作索引转换为连续值
        """Convert discrete action index into continuous value.
        """
        if self.use_baseline and agent_id in env.enm_ids:  # 如果使用基线代理且当前智能体是敌方
            action = self.baseline_agent.get_action(env.agents[agent_id])  # 获取基线代理的动作
            return action  # 返回基线代理的动作
        else:  # 否则进行动作标准化
            norm_act = np.zeros(4)  # 初始化4维标准化动作数组
            norm_act[0] = action[0] / 20  - 1.  # 副翼动作标准化：[0,40] => [-1,1]
            norm_act[1] = action[1] / 20 - 1.  # 升降舵动作标准化：[0,40] => [-1,1]
            norm_act[2] = action[2] / 20 - 1.  # 方向舵动作标准化：[0,40] => [-1,1]
            norm_act[3] = action[3] / 58 + 0.4  # 油门动作标准化：[0,29] => [0.4,0.9]
            return norm_act  # 返回标准化后的动作

    def reset(self, env):  # 重置方法，执行任务特定的重置操作，包括奖励函数重置
        """Task-specific reset, include reward function reset.
        """
        self._agent_die_flag = {}  # 初始化智能体死亡标志字典
        if self.use_baseline:  # 如果使用基线代理
            self.baseline_agent.reset()  # 重置基线代理
        return super().reset(env)  # 调用父类的重置方法并返回结果

    def step(self, env):  # 步进方法，定义每一步的逻辑处理
        def _orientation_fn(AO):  # 方向函数，根据攻击角计算方向因子
            if AO >= 0 and AO <= 0.5236:  # [0, pi/6] 当攻击角在0到π/6之间
                return 1 - AO / 0.5236  # 返回1-AO/(π/6)
            elif AO >= -0.5236 and AO <= 0: # [-pi/6, 0] 当攻击角在-π/6到0之间
                return 1 + AO / 0.5236  # 返回1+AO/(π/6)
            return 0  # 其他情况返回0
        def _distance_fn(R):  # 距离函数，根据距离计算距离因子
            if R <=1: # [0, 1km] 当距离小于等于1km
                return 1  # 返回1
            elif R > 1 and R <= 3: # [1km, 3km] 当距离在1km到3km之间
                return (3 - R) / 2.  # 返回(3-R)/2
            else:  # 其他情况
                return 0  # 返回0
        if self.use_artillery:  # 如果使用火炮
            for agent_id in env.agents.keys():  # 遍历所有智能体
                ego_feature = np.hstack([env.agents[agent_id].get_position(),  # 获取智能体位置
                                        env.agents[agent_id].get_velocity()])  # 和速度并水平拼接
                for enm in env.agents[agent_id].enemies:  # 遍历当前智能体的所有敌人
                    if enm.is_alive:  # 如果敌人存活
                        enm_feature = np.hstack([enm.get_position(),  # 获取敌人位置
                                                enm.get_velocity()])  # 和速度并水平拼接
                        AO, _, R = get_AO_TA_R(ego_feature, enm_feature)  # 计算攻击角、航向角和距离
                        enm.bloods -= _orientation_fn(AO) * _distance_fn(R/1000)  # 根据方向因子和距离因子减少敌人血量
                        # if agent_id == 'A0100' and enm.uid == 'B0100':
                        #     print(f"AO: {AO * 180 / np.pi}, {_orientation_fn(AO)}, dis:{R/1000}, {_distance_fn(R/1000)}")

    def get_reward(self, env, agent_id, info={}):  # 获取奖励方法，计算指定智能体的奖励值
        def _orientation_fn(AO):  # 方向函数，根据攻击角计算方向奖励因子
            if AO >= 0 and AO <= 0.5236:  # [0, pi/6] 当攻击角在0到π/6之间
                return 1 - AO / 0.5236  # 返回1-AO/(π/6)
            elif AO >= -0.5236 and AO <= 0: # [-pi/6, 0] 当攻击角在-π/6到0之间
                return 1 + AO / 0.5236  # 返回1+AO/(π/6)
            return 0  # 其他情况返回0
        
        def _distance_fn(R):  # 距离函数，根据距离计算距离奖励因子
            if R <=1: # [0, 1km] 当距离小于等于1km
                return 1  # 返回1
            elif R > 1 and R <= 3: # [1km, 3km] 当距离在1km到3km之间
                return (3 - R) / 2.  # 返回(3-R)/2
            else:  # 其他情况
                return 0  # 返回0

        ego = env.agents[agent_id]  # 获取当前智能体
        enm = ego.enemies[0]  # 获取第一个敌人
        if not enm.is_alive:  # 如果敌人已经死亡
            if agent_id not in self._agent_die_flag:  # 如果智能体死亡标志未设置
                self._agent_die_flag[agent_id] = True  # 设置智能体死亡标志
                return 100, info  # 返回胜利奖励和info
            return 0, info  # 否则返回0奖励和info
        ego_feature = np.hstack([ego.get_position(),  # 获取智能体位置
                                ego.get_velocity()])  # 和速度并水平拼接
        enm_feature = np.hstack([enm.get_position(),  # 获取敌人位置
                                enm.get_velocity()])  # 和速度并水平拼接
        AO, TA, R = get_AO_TA_R(ego_feature, enm_feature)  # 计算攻击角、航向角和距离
        r = _orientation_fn(AO) * _distance_fn(R/1000)  # 计算基于方向和距离的奖励
        if not ego.is_alive:  # 如果智能体死亡
            r -= 100  # 扣除死亡惩罚
        return r, info  # 返回最终奖励值和info

    def load_agent(self, name):  # 加载代理方法，根据名称加载对应的代理实例
        if name == 'StraightFlyAgent':  # 如果名称是StraightFlyAgent
            return StraightFlyAgent()  # 返回StraightFlyAgent实例
        elif name == 'BaselineAgent':  # 如果名称是BaselineAgent
            return BaselineAgent()  # 返回BaselineAgent实例
        elif name == 'pursue':  # 如果名称是pursue（配置文件中的baseline_type）
            return PursueAgent()  # 返回PursueAgent实例
        else:  # 其他情况
            raise NotImplementedError  # 抛出未实现错误

class HierarchicalSingleCombatTask(SingleCombatTask):  # 分层单机空战任务类，继承自SingleCombatTask

    def __init__(self, config: str):  # 初始化方法，接受配置字符串参数
        super().__init__(config)  # 调用父类初始化方法
        self.lowlevel_policy = BaselineActor()  # 初始化低层策略网络
        self.lowlevel_policy.load_state_dict(torch.load(get_root_dir() + '/model/baseline_model.pt', map_location=torch.device('cpu'), weights_only=True))  # 加载预训练的低层策略模型
        self.lowlevel_policy.eval()  # 设置模型为评估模式
        self.norm_delta_altitude = np.array([0.1, 0, -0.1])  # 定义归一化的高度差数组
        self.norm_delta_heading = np.array([-np.pi / 6, -np.pi / 12, 0, np.pi / 12, np.pi / 6])  # 定义归一化的航向差数组
        self.norm_delta_velocity = np.array([0.05, 0, -0.05])  # 定义归一化的速度差数组

    def load_action_space(self):  # 加载动作空间方法，定义分层任务的动作空间
        self.action_space = spaces.MultiDiscrete([3, 5, 3])  # 定义多离散动作空间，分别对应3个高度差动作、5个航向差动作、3个速度差动作

    def normalize_action(self, env, agent_id, action):  # 标准化动作方法，将高层动作转换为低层动作
        """Convert high-level action into low-level action.
        """
        if self.use_baseline and agent_id in env.enm_ids:  # 如果使用基线代理且当前智能体是敌方
            action = self.baseline_agent.get_action(env.agents[agent_id])  # 获取基线代理的动作
            return action  # 返回基线代理的动作
        else:  # 否则进行动作转换
            # generate low-level input_obs
            raw_obs = self.get_obs(env, agent_id)  # 获取原始观测值
            input_obs = np.zeros(12)  # 初始化12维输入观测数组
            # (1) delta altitude/heading/velocity
            input_obs[0] = self.norm_delta_altitude[action[0]]  # 设置高度差
            input_obs[1] = self.norm_delta_heading[action[1]]  # 设置航向差
            input_obs[2] = self.norm_delta_velocity[action[2]]  # 设置速度差
            # (2) ego info
            input_obs[3:12] = raw_obs[:9]  # 设置自我信息
            input_obs = np.expand_dims(input_obs, axis=0)  # 扩展输入观测维度
            # output low-level action
            _action, _rnn_states = self.lowlevel_policy(input_obs, self._inner_rnn_states[agent_id])  # 通过低层策略网络获取动作和RNN状态
            action = _action.detach().cpu().numpy().squeeze(0)  # 将动作张量转换为numpy数组
            self._inner_rnn_states[agent_id] = _rnn_states.detach().cpu().numpy()  # 更新RNN状态
            # normalize low-level action
            norm_act = np.zeros(4)  # 初始化4维标准化动作数组
            norm_act[0] = action[0] / 20 - 1.  # 副翼动作标准化：[0,40] => [-1,1]
            norm_act[1] = action[1] / 20 - 1.  # 升降舵动作标准化：[0,40] => [-1,1]
            norm_act[2] = action[2] / 20 - 1.  # 方向舵动作标准化：[0,40] => [-1,1]
            norm_act[3] = action[3] / 58 + 0.4  # 油门动作标准化：[0,29] => [0.4,0.9]
            return norm_act  # 返回标准化后的动作

    def reset(self, env):  # 重置方法，执行任务特定的重置操作
        """Task-specific reset, include reward function reset.
        """
        self._inner_rnn_states = {agent_id: np.zeros((1, 1, 128)) for agent_id in env.agents.keys()}  # 初始化每个智能体的RNN状态
        return super().reset(env)  # 调用父类的重置方法并返回结果


class StraightFlyAgent:  # 直线飞行代理类

    def normalize_action(self, action):  # 标准化动作方法，将离散动作索引转换为连续值
        norm_act = np.zeros(4)  # 初始化4维标准化动作数组
        norm_act[0] = action[0] / 20 - 1.   # 0~40 => -1~1  # 副翼动作标准化：[0,40] => [-1,1]
        norm_act[1] = action[1] / 20 - 1.   # 0~40 => -1~1  # 升降舵动作标准化：[0,40] => [-1,1]
        norm_act[2] = action[2] / 20 - 1.   # 0~40 => -1~1  # 方向舵动作标准化：[0,40] => [-1,1]
        norm_act[3] = action[3] / 58 + 0.4  # 0~29 => 0.4~0.9  # 油门动作标准化：[0,29] => [0.4,0.9]
        return norm_act  # 返回标准化后的动作

    def get_action(self, sim: AircraftSimulator):  # 获取动作方法，返回固定的直线飞行动作
        action = np.array([20, 18.6, 20, 0])  # 定义直线飞行动作数组
        return self.normalize_action(action)  # 返回标准化后的动作

    def reset(self):  # 重置方法，重置代理状态
        pass  # 直线飞行代理无需重置操作


class BaselineAgent:  # 基线代理类
    def __init__(self) -> None:  # 初始化方法
        self.model_path = get_root_dir() + '/model/baseline_model.pt'  # 设置模型路径
        self.actor = BaselineActor()  # 初始化演员网络
        self.actor.load_state_dict(torch.load(self.model_path, map_location=torch.device('cpu'), weights_only=True))  # 加载预训练模型
        self.actor.eval()  # 设置模型为评估模式
        self.state_var = [  # 定义状态变量列表
            c.delta_altitude,                   #  0. delta_h   (unit: m)  # 高度差 (单位: 米)
            c.delta_heading,                    #  1. delta_heading  (unit: °)  # 航向差 (单位: 度)
            c.delta_velocities_u,               #  2. delta_v   (unit: m/s)  # 速度差 (单位: 米/秒)
            c.attitude_roll_rad,                #  3. roll      (unit: rad)  # 滚转角 (单位: 弧度)
            c.attitude_pitch_rad,               #  4. pitch     (unit: rad)  # 俯仰角 (单位: 弧度)
            c.velocities_u_mps,                 #  5. v_body_x   (unit: m/s)  # 机体坐标系x轴速度 (单位: 米/秒)
            c.velocities_v_mps,                 #  6. v_body_y   (unit: m/s)  # 机体坐标系y轴速度 (单位: 米/秒)
            c.velocities_w_mps,                 #  7. v_body_z   (unit: m/s)  # 机体坐标系z轴速度 (单位: 米/秒)
            c.velocities_vc_mps,                #  8. vc        (unit: m/s)  # 当量速度 (单位: 米/秒)
            c.position_h_sl_m                   #  9. altitude  (unit: m)  # 高度 (单位: 米)
        ]
        self.reset()  # 重置代理

    def normalize_action(self, action):  # 标准化动作方法，将离散动作索引转换为连续值
        norm_act = np.zeros(4)  # 初始化4维标准化动作数组
        norm_act[0] = action[0] / 20 - 1.   # 0~40 => -1~1  # 副翼动作标准化：[0,40] => [-1,1]
        norm_act[1] = action[1] / 20 - 1.   # 0~40 => -1~1  # 升降舵动作标准化：[0,40] => [-1,1]
        norm_act[2] = action[2] / 20 - 1.   # 0~40 => -1~1  # 方向舵动作标准化：[0,40] => [-1,1]
        norm_act[3] = action[3] / 58 + 0.4  # 0~29 => 0.4~0.9  # 油门动作标准化：[0,29] => [0.4,0.9]
        return norm_act  # 返回标准化后的动作

    def reset(self):  # 重置方法，重置代理状态
        self.rnn_states = np.zeros((1, 1, 128))  # 初始化RNN状态

    def set_delta_value(self, sim: AircraftSimulator):  # 设置差值方法，计算与目标的差值
        raise NotImplementedError  # 抛出未实现错误，由子类实现

    def get_observation(self, sim: AircraftSimulator, delta_value):  # 获取观测值方法，根据仿真环境和差值计算观测值
        obs = sim.get_property_values(self.state_var)  # 获取状态变量值
        norm_obs = np.zeros(12)  # 初始化12维标准化观测数组
        norm_obs[0] = delta_value[0] / 1000          #  0. ego delta altitude  (unit: 1km)  # 自身高度差 (单位: 千米)
        norm_obs[1] = in_range_rad(delta_value[1])   #  1. ego delta heading   (unit rad)  # 自身航向差 (单位: 弧度)
        norm_obs[2] = delta_value[2] / 340           #  2. ego delta velocities_u  (unit: mh)  # 自身速度差 (单位: 马赫)
        norm_obs[3] = obs[9] / 5000                  #  3. ego_altitude (unit: km)  # 自身高度 (单位: 千米)
        norm_obs[4] = np.sin(obs[3])                 #  4. ego_roll_sin  # 滚转角正弦值
        norm_obs[5] = np.cos(obs[3])                 #  5. ego_roll_cos  # 滚转角余弦值
        norm_obs[6] = np.sin(obs[4])                 #  6. ego_pitch_sin  # 俯仰角正弦值
        norm_obs[7] = np.cos(obs[4])                 #  7. ego_pitch_cos  # 俯仰角余弦值
        norm_obs[8] = obs[5] / 340                   #  8. ego_v_x   (unit: mh)  # x轴速度 (单位: 马赫)
        norm_obs[9] = obs[6] / 340                   #  9. ego_v_y    (unit: mh)  # y轴速度 (单位: 马赫)
        norm_obs[10] = obs[7] / 340                  #  10. ego_v_z    (unit: mh)  # z轴速度 (单位: 马赫)
        norm_obs[11] = obs[8] / 340                  #  11. ego_vc        (unit: mh)  # 当量速度 (单位: 马赫)
        norm_obs = np.expand_dims(norm_obs, axis=0)  # dim: (1,12)  # 扩展观测值维度
        return norm_obs  # 返回标准化后的观测值

    def get_action(self, sim: AircraftSimulator):  # 获取动作方法，根据仿真环境计算并返回标准化的动作
        delta_value = self.set_delta_value(sim)  # 计算并获取与目标的差值（由子类实现具体逻辑）
        observation = self.get_observation(sim, delta_value)  # 根据仿真环境和差值计算观测值
        _action, self.rnn_states = self.actor(observation, self.rnn_states)  # 通过演员网络计算动作和更新RNN状态
        action = _action.detach().cpu().numpy().squeeze()  # 将动作张量转换为numpy数组并去除多余维度
        return self.normalize_action(action)  # 对动作进行标准化处理并返回


class PursueAgent(BaselineAgent):  # 追击代理类，继承自BaselineAgent
    def __init__(self) -> None:  # 初始化方法
        super().__init__()  # 调用父类初始化方法

    def set_delta_value(self, sim: AircraftSimulator):  # 设置差值方法，计算与目标的差值
        # NOTE: only adapt for 1v1  # 注意：仅适用于1v1场景
        ego_x, ego_y, ego_z = sim.get_position()  # 获取自我位置
        ego_vx, ego_vy, ego_vz = sim.get_velocity()  # 获取自我速度
        enm_x, enm_y, enm_z = sim.enemies[0].get_position()  # 获取第一个敌人的位置
        # delta altitude  # 计算高度差
        delta_altitude = enm_z - ego_z  # 高度差 = 敌人高度 - 自我高度
        # delta heading  # 计算航向差
        ego_v = np.linalg.norm([ego_vx, ego_vy])  # 计算自我水平速度
        delta_x, delta_y = enm_x - ego_x, enm_y - ego_y  # 计算水平位置差
        R = np.linalg.norm([delta_x, delta_y])  # 计算水平距离
        proj_dist = delta_x * ego_vx + delta_y * ego_vy  # 计算投影距离
        ego_AO = np.arccos(np.clip(proj_dist / (R * ego_v + 1e-8), -1, 1))  # 计算攻击角
        side_flag = np.sign(np.cross([ego_vx, ego_vy], [delta_x, delta_y]))  # 计算侧向标志
        delta_heading = ego_AO * side_flag  # 航向差 = 攻击角 * 侧向标志
        # delta velocity  # 计算速度差
        delta_velocity = sim.enemies[0].get_property_value(c.velocities_u_mps) - \
                         sim.get_property_value(c.velocities_u_mps)  # 速度差 = 敌人速度 - 自我速度
        return np.array([delta_altitude, delta_heading, delta_velocity])  # 返回高度差、航向差和速度差数组


class ManeuverAgent(BaselineAgent):  # 机动代理类，继承自BaselineAgent
    def __init__(self, maneuver: Literal['l', 'r', 'n']) -> None:  # 初始化方法，接受机动类型参数
        super().__init__()  # 调用父类初始化方法
        self.turn_interval = 30  # 设置转弯间隔
        self.dodge_missile = True # if set true, start turn when missile is detected  # 是否在检测到导弹时开始转弯
        if maneuver == 'l':  # 如果是左转机动
            self.target_heading_list = [0]  # 设置目标航向列表
        elif maneuver == 'r':  # 如果是右转机动
            self.target_heading_list = [np.pi/2, np.pi/2, np.pi/2, np.pi/2]  # 设置目标航向列表
        elif maneuver == 'n':  # 如果是正常机动
            self.target_heading_list = [np.pi, np.pi, np.pi, np.pi]  # 设置目标航向列表
        # self.target_altitude_list = [8000, 7000, 7500, 5500, 6000, 6000]  # 目标高度列表
        # self.target_velocity_list = [340, 340, 340, 340, 243, 243]  # 目标速度列表
        self.target_altitude_list = [6096] * 4  # 设置目标高度列表
        self.target_velocity_list = [243] * 4  # 设置目标速度列表

    def reset(self):  # 重置方法，重置代理状态
        self.step = 0  # 初始化步数
        self.rnn_states = np.zeros((1, 1, 128))  # 初始化RNN状态
        self.init_heading = None  # 初始化航向

    def set_delta_value(self, sim: AircraftSimulator):  # 设置差值方法，计算与目标的差值
        step_list = np.arange(1, len(self.target_heading_list)+1) * self.turn_interval / 0.2  # 计算步数列表
        cur_heading = sim.get_property_value(c.attitude_heading_true_rad)  # 获取当前航向
        if self.init_heading is None:  # 如果初始航向未设置
            self.init_heading = cur_heading  # 设置初始航向
        if not self.dodge_missile or len(sim.under_missiles) != 0:  # 如果不 dodge_missile 或检测到导弹
            for i, interval in enumerate(step_list):  # 遍历步数列表
                if self.step <= interval:  # 如果当前步数小于等于间隔
                    break  # 跳出循环
            delta_heading = self.init_heading + self.target_heading_list[i] - cur_heading  # 计算航向差
            delta_altitude = self.target_altitude_list[i] - sim.get_property_value(c.position_h_sl_m)  # 计算高度差
            delta_velocity = self.target_velocity_list[i] - sim.get_property_value(c.velocities_u_mps)  # 计算速度差
            self.step += 1  # 步数加1
        else:  # 否则
            delta_heading = self.init_heading  - cur_heading  # 计算航向差
            delta_altitude = 6096 - sim.get_property_value(c.position_h_sl_m)  # 计算高度差
            delta_velocity = 243 - sim.get_property_value(c.velocities_u_mps)  # 计算速度差

        return np.array([delta_altitude, delta_heading, delta_velocity])  # 返回高度差、航向差和速度差数组


class DodgeMissileAgent:  # 躲避导弹代理类
    def __init__(self) -> None:  # 初始化方法，设置模型路径、演员网络和状态变量
        self.model_path = get_root_dir() + '/model/dodge_missile_model.pt'  # 设置躲避导弹模型路径
        self.actor = BaselineActor(input_dim=21, use_mlp_actlayer=True)  # 初始化演员网络，输入维度为21，使用MLP动作层
        self.actor.load_state_dict(torch.load(self.model_path, map_location=torch.device('cpu'), weights_only=True))  # 加载预训练的躲避导弹模型
        self.state_var = [  # 定义状态变量列表，用于获取飞机状态信息
            c.position_long_gc_deg,             # 0. 经度 (单位: °)
            c.position_lat_geod_deg,            # 1. 纬度 (单位: °)
            c.position_h_sl_m,                  # 2. 高度 (单位: m)
            c.attitude_roll_rad,                # 3. 滚转角 (单位: rad)
            c.attitude_pitch_rad,               # 4. 俯仰角 (单位: rad)
            c.attitude_heading_true_rad,        # 5. 偏航角 (单位: rad)
            c.velocities_v_north_mps,           # 6. 北向速度 (单位: m/s)
            c.velocities_v_east_mps,            # 7. 东向速度 (单位: m/s)
            c.velocities_v_down_mps,            # 8. 垂直向下速度 (单位: m/s)
            c.velocities_u_mps,                 # 9. 机体坐标系x轴速度 (单位: m/s)
            c.velocities_v_mps,                 # 10. 机体坐标系y轴速度 (单位: m/s)
            c.velocities_w_mps,                 # 11. 机体坐标系z轴速度 (单位: m/s)
            c.velocities_vc_mps,                # 12. 当量速度 (单位: m/s)
        ]
        self.reset()  # 重置代理状态

    def get_observation(self, sim: AircraftSimulator):  # 获取观测值方法，计算并返回标准化的观测值
        norm_obs = np.zeros(21)  # 初始化21维标准化观测数组
        ego_obs_list = np.array(sim.get_property_values(self.state_var))  # 获取自我飞机的状态变量值
        enm_obs_list = np.array(sim.enemies[0].get_property_values(self.state_var))  # 获取第一个敌机的状态变量值
        # (0) 提取特征: [north(km), east(km), down(km), v_n(mh), v_e(mh), v_d(mh)]
        ego_cur_ned = LLA2NEU(*ego_obs_list[:3], 120.0, 60.0, 0.0)  # 将自我飞机的经纬高坐标转换为北东地坐标系
        enm_cur_ned = LLA2NEU(*enm_obs_list[:3], 120.0, 60.0, 0.0)  # 将敌机的经纬高坐标转换为北东地坐标系
        ego_feature = np.array([*ego_cur_ned, *(ego_obs_list[6:9])])  # 构建自我飞机特征向量：[北向位置, 东向位置, 垂直位置, 北向速度, 东向速度, 垂直速度]
        enm_feature = np.array([*enm_cur_ned, *(enm_obs_list[6:9])])  # 构建敌机特征向量：[北向位置, 东向位置, 垂直位置, 北向速度, 东向速度, 垂直速度]
        # (1) 自我信息标准化
        norm_obs[0] = ego_obs_list[2] / 5000            # 0. 自我高度 (单位: 5km)
        norm_obs[1] = np.sin(ego_obs_list[3])           # 1. 滚转角正弦值
        norm_obs[2] = np.cos(ego_obs_list[3])           # 2. 滚转角余弦值
        norm_obs[3] = np.sin(ego_obs_list[4])           # 3. 俯仰角正弦值
        norm_obs[4] = np.cos(ego_obs_list[4])           # 4. 俯仰角余弦值
        norm_obs[5] = ego_obs_list[9] / 340             # 5. 机体坐标系x轴速度 (单位: 马赫)
        norm_obs[6] = ego_obs_list[10] / 340            # 6. 机体坐标系y轴速度 (单位: 马赫)
        norm_obs[7] = ego_obs_list[11] / 340            # 7. 机体坐标系z轴速度 (单位: 马赫)
        norm_obs[8] = ego_obs_list[12] / 340            # 8. 当量速度 (单位: 马赫)
        # (2) 相对于敌机的信息
        ego_AO, ego_TA, R, side_flag = get2d_AO_TA_R(ego_feature, enm_feature, return_side=True)  # 计算自我飞机相对于敌机的攻击角、航向角、距离和侧向标志
        norm_obs[9] = (enm_obs_list[9] - ego_obs_list[9]) / 340  # 9. 敌我速度差 (单位: 马赫)
        norm_obs[10] = (enm_obs_list[2] - ego_obs_list[2]) / 1000  # 10. 敌我高度差 (单位: 千米)
        norm_obs[11] = ego_AO  # 11. 攻击角
        norm_obs[12] = ego_TA  # 12. 航向角
        norm_obs[13] = R / 10000  # 13. 距离 (单位: 10km)
        norm_obs[14] = side_flag  # 14. 侧向标志
        # (3) 相对于导弹的信息
        if len(sim.under_missiles) != 0 and sim.under_missiles[0].is_alive:  # 如果存在导弹且导弹存活
            missile_sim = sim.under_missiles[0]  # 获取第一个导弹仿真对象
        else:
            missile_sim = None  # 否则设置导弹仿真对象为None
        if missile_sim is not None:  # 如果导弹存在
            missile_feature = np.concatenate((missile_sim.get_position(), missile_sim.get_velocity()))  # 获取导弹位置和速度特征
            ego_AO, ego_TA, R, side_flag = get2d_AO_TA_R(ego_feature, missile_feature, return_side=True)  # 计算自我飞机相对于导弹的攻击角、航向角、距离和侧向标志
            norm_obs[15] = (np.linalg.norm(missile_sim.get_velocity()) - ego_obs_list[9]) / 340  # 15. 导弹与自我飞机速度差 (单位: 马赫)
            norm_obs[16] = (missile_feature[2] - ego_obs_list[2]) / 1000  # 16. 导弹与自我飞机高度差 (单位: 千米)
            norm_obs[17] = ego_AO  # 17. 自我飞机相对于导弹的攻击角
            norm_obs[18] = ego_TA  # 18. 自我飞机相对于导弹的航向角
            norm_obs[19] = R / 10000  # 19. 自我飞机与导弹的距离 (单位: 10km)
            norm_obs[20] = side_flag  # 20. 侧向标志
        norm_obs = np.expand_dims(norm_obs, axis=0)  # 扩展观测值维度为(1, 21)
        return norm_obs  # 返回标准化后的观测值

    def get_action(self, sim: AircraftSimulator):  # 获取动作方法，根据观测值计算并返回动作
        obs = self.get_observation(sim)  # 获取观测值
        _action, self.rnn_states = self.actor(obs, self.rnn_states)  # 通过演员网络计算动作和更新RNN状态
        action = _action.squeeze().detach().cpu().numpy().squeeze()  # 处理动作张量，转换为numpy数组
        return action  # 返回动作

    def reset(self):  # 重置方法，重置RNN状态
        self.rnn_states = np.zeros((1, 1, 128))  # 初始化RNN状态为零矩阵，维度为(1, 1, 128)