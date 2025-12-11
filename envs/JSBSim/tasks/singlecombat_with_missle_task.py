"""
# @Author: ywwsnowboy@outlook.com
# @Date: 2025-10-20 18:51:49
# @LastEditors: ywwsnowboy@outlook.com
# @LastEditTime: 2025-10-21 10:39:15
# @FilePath: /CloseAirCombat/envs/JSBSim/tasks/singlecombat_with_missle_task.py
# @Description: 
# @Input: 
# @Output: 
# @
# @Copyright (c) 2025 by ywwsnowboy@outlook.com, All Rights Reserved. 
"""
import numpy as np  # 导入numpy库，用于数值计算
from gymnasium import spaces  # 导入gymnasium库的spaces模块，用于定义动作和观测空间
from collections import deque  # 导入deque双端队列，用于高效地添加和删除元素

from .singlecombat_task import SingleCombatTask, HierarchicalSingleCombatTask  # 从同级目录导入基础战斗任务类
from ..reward_functions import AltitudeReward, PostureReward, MissilePostureReward, EventDrivenReward, ShootPenaltyReward  # 从上级目录导入奖励函数
from ..core.simulatior import MissileSimulator  # 从上级目录导入导弹模拟器
from ..utils.utils import LLA2NEU, get_AO_TA_R  # 从上级目录导入工具函数


class SingleCombatDodgeMissileTask(SingleCombatTask):  # 单战斗躲避导弹任务类，继承自SingleCombatTask
    """This task aims at training agent to dodge missile attacking
    """
    def __init__(self, config):  # 初始化方法，接收配置参数
        super().__init__(config)  # 调用父类初始化方法

        self.max_attack_angle = getattr(self.config, 'max_attack_angle', 180)  # 获取最大攻击角度配置，默认180度
        self.max_attack_distance = getattr(self.config, 'max_attack_distance', np.inf)  # 获取最大攻击距离配置，默认无穷大
        self.min_attack_interval = getattr(self.config, 'min_attack_interval', 125)  # 获取最小攻击间隔配置，默认125步
        self.reward_functions = [  # 定义奖励函数列表
            PostureReward(self.config),  # 姿态奖励函数
            MissilePostureReward(self.config),  # 导弹姿态奖励函数
            AltitudeReward(self.config),  # 高度奖励函数
            EventDrivenReward(self.config)  # 事件驱动奖励函数
        ]

    def load_observation_space(self):  # 加载观测空间方法
        self.observation_space = spaces.Box(low=-10, high=10., shape=(21,))  # 定义21维的观测空间，值域[-10, 10]

    def get_obs(self, env, agent_id):  # 获取观测值方法，接收环境和代理ID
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
        - relative missile info
            - [15] delta_v_body_x
            - [16] delta altitude
            - [17] ego_AO
            - [18] ego_TA
            - [19] relative distance
            - [20] side flag
        """
        norm_obs = np.zeros(21)  # 初始化21维零数组作为标准化观测值
        ego_obs_list = np.array(env.agents[agent_id].get_property_values(self.state_var))  # 获取自我代理状态值列表
        enm_obs_list = np.array(env.agents[agent_id].enemies[0].get_property_values(self.state_var))  # 获取敌方代理状态值列表
        # (0) extract feature: [north(km), east(km), down(km), v_n(mh), v_e(mh), v_d(mh)]
        ego_cur_ned = LLA2NEU(*ego_obs_list[:3], env.center_lon, env.center_lat, env.center_alt)  # 将自我经纬高坐标转换为北东地坐标
        enm_cur_ned = LLA2NEU(*enm_obs_list[:3], env.center_lon, env.center_lat, env.center_alt)  # 将敌方经纬高坐标转换为北东地坐标
        ego_feature = np.array([*ego_cur_ned, *ego_obs_list[6:9]])  # 构建自我特征向量[北东地坐标，速度]
        enm_feature = np.array([*enm_cur_ned, *enm_obs_list[6:9]])  # 构建敌方特征向量[北东地坐标，速度]
        # (1) ego info normalization
        norm_obs[0] = ego_obs_list[2] / 5000  # 标准化自我高度(单位: 5km)
        norm_obs[1] = np.sin(ego_obs_list[3])  # 自我滚转角正弦值
        norm_obs[2] = np.cos(ego_obs_list[3])  # 自我滚转角余弦值
        norm_obs[3] = np.sin(ego_obs_list[4])  # 自我俯仰角正弦值
        norm_obs[4] = np.cos(ego_obs_list[4])  # 自我俯仰角余弦值
        norm_obs[5] = ego_obs_list[9] / 340  # 自我机体坐标系x轴速度(单位: 马赫)
        norm_obs[6] = ego_obs_list[10] / 340  # 自我机体坐标系y轴速度(单位: 马赫)
        norm_obs[7] = ego_obs_list[11] / 340  # 自我机体坐标系z轴速度(单位: 马赫)
        norm_obs[8] = ego_obs_list[12] / 340  # 自我真空速(单位: 马赫)
        # (2) relative enm info
        ego_AO, ego_TA, R, side_flag = get_AO_TA_R(ego_feature, enm_feature, return_side=True)  # 计算自我攻击角、目标攻击角、相对距离和侧向标志
        norm_obs[9] = (enm_obs_list[9] - ego_obs_list[9]) / 340  # 标准化敌我速度差(单位: 马赫)
        norm_obs[10] = (enm_obs_list[2] - ego_obs_list[2]) / 1000  # 标准化敌我高度差(单位: km)
        norm_obs[11] = ego_AO  # 自我攻击角(单位: 弧度)
        norm_obs[12] = ego_TA  # 目标攻击角(单位: 弧度)
        norm_obs[13] = R / 10000  # 标准化相对距离(单位: 10km)
        norm_obs[14] = side_flag  # 侧向标志(1或0或-1)
        # (3) relative missile info
        missile_sim = env.agents[agent_id].check_missile_warning()  # 检查是否有导弹警告
        if missile_sim is not None:  # 如果存在导弹威胁
            missile_feature = np.concatenate((missile_sim.get_position(), missile_sim.get_velocity()))  # 获取导弹位置和速度特征
            ego_AO, ego_TA, R, side_flag = get_AO_TA_R(ego_feature, missile_feature, return_side=True)  # 计算对导弹的攻击角、目标攻击角、相对距离和侧向标志
            norm_obs[15] = (np.linalg.norm(missile_sim.get_velocity()) - ego_obs_list[9]) / 340  # 标准化导弹与自我速度差(单位: 马赫)
            norm_obs[16] = (missile_feature[2] - ego_obs_list[2]) / 1000  # 标准化导弹与自我高度差(单位: km)
            norm_obs[17] = ego_AO  # 对导弹的攻击角(单位: 弧度)
            norm_obs[18] = ego_TA  # 导弹的目标攻击角(单位: 弧度)
            norm_obs[19] = R / 10000  # 标准化与导弹的相对距离(单位: 10km)
            norm_obs[20] = side_flag  # 导弹的侧向标志(1或0或-1)
        return norm_obs  # 返回标准化观测值

    def reset(self, env):  # 重置方法，接收环境参数
        """Reset fighter blood & missile status
        """
        self._last_shoot_time = {agent_id: -self.min_attack_interval for agent_id in env.agents.keys()}  # 初始化上次射击时间为负的最小攻击间隔
        self.remaining_missiles = {agent_id: agent.num_missiles for agent_id, agent in env.agents.items()}  # 初始化剩余导弹数量
        self.lock_duration = {agent_id: deque(maxlen=int(1 / env.time_interval)) for agent_id in env.agents.keys()}  # 初始化锁定持续时间队列
        return super().reset(env)  # 调用父类重置方法

    def step(self, env):  # 步进方法，接收环境参数
        SingleCombatTask.step(self, env)  # 调用父类步进方法
        for agent_id, agent in env.agents.items():  # 遍历所有代理
            # [Rule-based missile launch]
            target = agent.enemies[0].get_position() - agent.get_position()  # 计算目标向量(敌方位置-自我位置)
            heading = agent.get_velocity()  # 获取代理速度向量
            distance = np.linalg.norm(target)  # 计算与敌方的欧几里得距离
            attack_angle = np.rad2deg(np.arccos(np.clip(np.sum(target * heading) / (distance * np.linalg.norm(heading) + 1e-8), -1, 1)))  # 计算攻击角度(度)
            self.lock_duration[agent_id].append(attack_angle < self.max_attack_angle)  # 将是否在最大攻击角度内添加到锁定持续时间队列
            shoot_interval = env.current_step - self._last_shoot_time[agent_id]  # 计算射击间隔

            shoot_flag = agent.is_alive and np.sum(self.lock_duration[agent_id]) >= self.lock_duration[agent_id].maxlen \
                and distance <= self.max_attack_distance and self.remaining_missiles[agent_id] > 0 and shoot_interval >= self.min_attack_interval  # 计算是否满足射击条件
            if shoot_flag:  # 如果满足射击条件
                new_missile_uid = agent_id + str(self.remaining_missiles[agent_id])  # 生成新导弹唯一ID
                env.add_temp_simulator(
                    MissileSimulator.create(parent=agent, target=agent.enemies[0], uid=new_missile_uid))  # 创建并添加导弹模拟器
                self.remaining_missiles[agent_id] -= 1  # 剩余导弹数量减1
                self._last_shoot_time[agent_id] = env.current_step  # 更新上次射击时间


class HierarchicalSingleCombatDodgeMissileTask(HierarchicalSingleCombatTask, SingleCombatDodgeMissileTask):  # 层次化单战斗躲避导弹任务类，继承自HierarchicalSingleCombatTask和SingleCombatDodgeMissileTask

    def __init__(self, config: str):  # 初始化方法，接收配置参数
        HierarchicalSingleCombatTask.__init__(self, config)  # 调用HierarchicalSingleCombatTask初始化方法

        self.reward_functions = [  # 定义奖励函数列表
            PostureReward(self.config),  # 姿态奖励函数
            MissilePostureReward(self.config),  # 导弹姿态奖励函数
            AltitudeReward(self.config),  # 高度奖励函数
            EventDrivenReward(self.config)  # 事件驱动奖励函数
        ]

    def load_observation_space(self):  # 加载观测空间方法
        return SingleCombatDodgeMissileTask.load_observation_space(self)  # 调用父类方法加载观测空间

    def load_action_space(self):  # 加载动作空间方法
        return HierarchicalSingleCombatTask.load_action_space(self)  # 调用父类方法加载动作空间

    def get_obs(self, env, agent_id):  # 获取观测值方法
        return SingleCombatDodgeMissileTask.get_obs(self, env, agent_id)  # 调用父类方法获取观测值

    def normalize_action(self, env, agent_id, action):  # 标准化动作方法
        return HierarchicalSingleCombatTask.normalize_action(self, env, agent_id, action)  # 调用父类方法标准化动作

    def reset(self, env):  # 重置方法
        self._inner_rnn_states = {agent_id: np.zeros((1, 1, 128)) for agent_id in env.agents.keys()}  # 初始化内部RNN状态
        return SingleCombatDodgeMissileTask.reset(self, env)  # 调用父类重置方法

    def step(self, env):  # 步进方法
        return SingleCombatDodgeMissileTask.step(self, env)  # 调用父类步进方法


class SingleCombatShootMissileTask(SingleCombatDodgeMissileTask):  # 单战斗射击导弹任务类，继承自SingleCombatDodgeMissileTask
    def __init__(self, config):  # 初始化方法，接收配置参数
        super().__init__(config)  # 调用父类初始化方法

        self.reward_functions = [  # 定义奖励函数列表
            PostureReward(self.config),  # 姿态奖励函数
            AltitudeReward(self.config),  # 高度奖励函数
            EventDrivenReward(self.config),  # 事件驱动奖励函数
            ShootPenaltyReward(self.config)  # 射击惩罚奖励函数
        ]

    def load_observation_space(self):  # 加载观测空间方法
        self.observation_space = spaces.Box(low=-10, high=10., shape=(21,))  # 定义21维的观测空间，值域[-10, 10]

    def load_action_space(self):  # 加载动作空间方法
        # aileron, elevator, rudder, throttle, shoot control
        self.action_space = spaces.Tuple([spaces.MultiDiscrete([41, 41, 41, 30]), spaces.Discrete(2)])  # 定义动作空间：多离散动作(副翼、升降舵、方向舵、油门)和离散动作(射击控制)
    
    def get_obs(self, env, agent_id):  # 获取观测值方法
        return super().get_obs(env, agent_id)  # 调用父类方法获取观测值
    
    def normalize_action(self, env, agent_id, action):  # 标准化动作方法
        self._shoot_action[agent_id] = action[-1]  # 保存射击动作
        return super().normalize_action(env, agent_id, action[:-1].astype(np.int32))  # 调用父类方法标准化除射击外的动作
    
    def reset(self, env):  # 重置方法
        self._shoot_action = {agent_id: 0 for agent_id in env.agents.keys()}  # 初始化射击动作为0
        self.remaining_missiles = {agent_id: agent.num_missiles for agent_id, agent in env.agents.items()}  # 初始化剩余导弹数量
        super().reset(env)  # 调用父类重置方法
    
    def step(self, env):  # 步进方法
        SingleCombatTask.step(self, env)  # 调用父类步进方法
        for agent_id, agent in env.agents.items():  # 遍历所有代理
            # [RL-based missile launch with limited condition]
            shoot_flag = agent.is_alive and self._shoot_action[agent_id] and self.remaining_missiles[agent_id] > 0  # 计算是否满足射击条件
            if shoot_flag:  # 如果满足射击条件
                new_missile_uid = agent_id + str(self.remaining_missiles[agent_id])  # 生成新导弹唯一ID
                env.add_temp_simulator(
                    MissileSimulator.create(parent=agent, target=agent.enemies[0], uid=new_missile_uid))  # 创建并添加导弹模拟器
                self.remaining_missiles[agent_id] -= 1  # 剩余导弹数量减1


class HierarchicalSingleCombatShootTask(HierarchicalSingleCombatTask, SingleCombatShootMissileTask):  # 层次化单战斗射击任务类，继承自HierarchicalSingleCombatTask和SingleCombatShootMissileTask
    def __init__(self, config: str):  # 初始化方法，接收配置参数
        HierarchicalSingleCombatTask.__init__(self, config)  # 调用HierarchicalSingleCombatTask初始化方法
        self.reward_functions = [  # 定义奖励函数列表
            PostureReward(self.config),  # 姿态奖励函数
            AltitudeReward(self.config),  # 高度奖励函数
            EventDrivenReward(self.config),  # 事件驱动奖励函数
            ShootPenaltyReward(self.config)  # 射击惩罚奖励函数
        ]

    def load_observation_space(self):  # 加载观测空间方法
        return SingleCombatShootMissileTask.load_observation_space(self)  # 调用父类方法加载观测空间

    def load_action_space(self):  # 加载动作空间方法
        # altitude control + heading control + velocity control + shoot control
        self.action_space = spaces.Tuple([spaces.MultiDiscrete([3, 5, 3]), spaces.Discrete(2)])  # 定义动作空间：多离散动作(高度控制、航向控制、速度控制)和离散动作(射击控制)

    def get_obs(self, env, agent_id):  # 获取观测值方法
        return SingleCombatShootMissileTask.get_obs(self, env, agent_id)  # 调用父类方法获取观测值

    def normalize_action(self, env, agent_id, action):  # 标准化动作方法
        """Convert high-level action into low-level action.
        """
        self._shoot_action[agent_id] = action[-1]  # 保存射击动作
        return HierarchicalSingleCombatTask.normalize_action(self, env, agent_id, action[:-1].astype(np.int32))  # 调用父类方法标准化除射击外的动作

    def reset(self, env):  # 重置方法
        self._inner_rnn_states = {agent_id: np.zeros((1, 1, 128)) for agent_id in env.agents.keys()}  # 初始化内部RNN状态
        SingleCombatShootMissileTask.reset(self, env)  # 调用父类重置方法

    def step(self, env):  # 步进方法
        SingleCombatShootMissileTask.step(self, env)  # 调用父类步进方法
