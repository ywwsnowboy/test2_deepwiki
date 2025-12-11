"""
# @Author: ywwsnowboy@outlook.com
# @Date: 2025-10-20 18:51:49
# @LastEditors: ywwsnowboy@outlook.com
# @LastEditTime: 2025-10-21 10:06:24
# @FilePath: /CloseAirCombat/envs/JSBSim/tasks/multiplecombat_task.py
# @Description: 
# @Input: 
# @Output: 
# @
# @Copyright (c) 2025 by ywwsnowboy@outlook.com, All Rights Reserved. 
"""
import numpy as np  # 导入numpy库，用于数值计算
from gymnasium import spaces  # 导入gymnasium的spaces模块，用于定义动作和观测空间
from typing import Tuple  # 导入Tuple类型，用于类型注解
import torch  # 导入PyTorch库，用于加载预训练的神经网络模型

from ..tasks import SingleCombatTask  # 从上级目录的tasks模块导入SingleCombatTask基类
from ..core.catalog import Catalog as c  # 从上级目录的core.catalog模块导入Catalog类并重命名为c
from ..core.simulatior import MissileSimulator  # 从上级目录的core.simulatior模块导入MissileSimulator类
from ..reward_functions import AltitudeReward, PostureReward, EventDrivenReward, MissilePostureReward  # 从上级目录的reward_functions模块导入奖励函数类
from ..termination_conditions import ExtremeState, LowAltitude, Overload, Timeout, SafeReturn  # 从上级目录的termination_conditions模块导入终止条件类
from ..utils.utils import get_AO_TA_R, LLA2NEU, get_root_dir  # 从上级目录的utils.utils模块导入工具函数
from ..model.baseline_actor import BaselineActor  # 从上级目录的model.baseline_actor模块导入BaselineActor类


class MultipleCombatTask(SingleCombatTask):  # 定义MultipleCombatTask类，继承自SingleCombatTask
    def __init__(self, config):  # 初始化方法，接收配置参数
        super().__init__(config)  # 调用父类的初始化方法

        # 定义奖励函数列表
        self.reward_functions = [
            AltitudeReward(self.config),  # 高度奖励函数
            PostureReward(self.config),  # 姿态奖励函数
            EventDrivenReward(self.config)  # 事件驱动奖励函数
        ]

        # 定义终止条件列表
        self.termination_conditions = [
            SafeReturn(self.config),  # 安全返回终止条件
            ExtremeState(self.config),  # 极端状态终止条件
            Overload(self.config),  # 超载终止条件
            LowAltitude(self.config),  # 低高度终止条件
            Timeout(self.config),  # 超时终止条件
        ]

    @property
    def num_agents(self) -> int:  # 定义num_agents属性，返回智能体数量
        return 4  # 返回固定值4，表示有4个智能体

    def load_variables(self):  # 加载变量方法
        # 定义状态变量列表
        self.state_var = [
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
        # 定义动作变量列表
        self.action_var = [
            c.fcs_aileron_cmd_norm,             # [-1., 1.] 副翼控制指令
            c.fcs_elevator_cmd_norm,            # [-1., 1.] 升降舵控制指令
            c.fcs_rudder_cmd_norm,              # [-1., 1.] 方向舵控制指令
            c.fcs_throttle_cmd_norm,            # [0.4, 0.9] 油门控制指令
        ]
        # 定义渲染变量列表
        self.render_var = [
            c.position_long_gc_deg,  # 经度
            c.position_lat_geod_deg,  # 纬度
            c.position_h_sl_m,  # 高度
            c.attitude_roll_rad,  # 滚转角
            c.attitude_pitch_rad,  # 俯仰角
            c.attitude_heading_true_rad,  # 偏航角
        ]

    def load_observation_space(self):  # 加载观测空间方法
        self.obs_length = 9 + (self.num_agents - 1) * 6  # 计算观测向量长度：自身信息(9) + 其他智能体信息(3*6)
        # 定义观测空间为Box类型，范围[-10, 10]，形状为(obs_length,)
        self.observation_space = spaces.Box(low=-10, high=10., shape=(self.obs_length,))
        # 定义共享观测空间为Box类型，范围[-10, 10]，形状为(num_agents * obs_length,)
        self.share_observation_space = spaces.Box(low=-10, high=10., shape=(self.num_agents * self.obs_length,))

    def load_action_space(self):  # 加载动作空间方法
        # aileron, elevator, rudder, throttle  # 动作说明：副翼、升降舵、方向舵、油门
        # 定义动作空间为MultiDiscrete类型，分别有41、41、41、30个离散值
        self.action_space = spaces.MultiDiscrete([41, 41, 41, 30])

    def get_obs(self, env, agent_id):  # 获取观测值方法
        norm_obs = np.zeros(self.obs_length)  # 初始化归一化观测向量
        # (1) ego info normalization  # (1) 自身信息归一化
        # 获取智能体的状态变量值
        ego_state = np.array(env.agents[agent_id].get_property_values(self.state_var))
        # 将经纬高坐标转换为东北天坐标系
        ego_cur_ned = LLA2NEU(*ego_state[:3], env.center_lon, env.center_lat, env.center_alt)
        # 构建自身特征向量：位置(NED) + 速度(NED)
        ego_feature = np.array([*ego_cur_ned, *(ego_state[6:9])])
        # 归一化高度 (单位: 5km)
        norm_obs[0] = ego_state[2] / 5000            # 0. ego altitude   (unit: 5km)
        # 归一化滚转角正弦值
        norm_obs[1] = np.sin(ego_state[3])           # 1. ego_roll_sin
        # 归一化滚转角余弦值
        norm_obs[2] = np.cos(ego_state[3])           # 2. ego_roll_cos
        # 归一化俯仰角正弦值
        norm_obs[3] = np.sin(ego_state[4])           # 3. ego_pitch_sin
        # 归一化俯仰角余弦值
        norm_obs[4] = np.cos(ego_state[4])           # 4. ego_pitch_cos
        # 归一化机体x轴速度 (单位: 马赫)
        norm_obs[5] = ego_state[9] / 340             # 5. ego v_body_x   (unit: mh)
        # 归一化机体y轴速度 (单位: 马赫)
        norm_obs[6] = ego_state[10] / 340            # 6. ego v_body_y   (unit: mh)
        # 归一化机体z轴速度 (单位: 马赫)
        norm_obs[7] = ego_state[11] / 340            # 7. ego v_body_z   (unit: mh)
        # 归一化真空速 (单位: 马赫)
        norm_obs[8] = ego_state[12] / 340            # 8. ego vc   (unit: mh)(unit: 5G)
        # (2) relative inof w.r.t partner+enemies state  # (2) 相对于队友和敌机的信息
        offset = 8  # 偏移量初始化为8
        # 遍历队友和敌机
        for sim in env.agents[agent_id].partners + env.agents[agent_id].enemies:
            # 获取状态变量值
            state = np.array(sim.get_property_values(self.state_var))
            # 将经纬高坐标转换为东北天坐标系
            cur_ned = LLA2NEU(*state[:3], env.center_lon, env.center_lat, env.center_alt)
            # 构建特征向量：位置(NED) + 速度(NED)
            feature = np.array([*cur_ned, *(state[6:9])])
            # 计算攻击角(AO)、逃离角(TA)、距离(R)和侧向标志
            AO, TA, R, side_flag = get_AO_TA_R(ego_feature, feature, return_side=True)
            # 归一化速度差 (单位: 马赫)
            norm_obs[offset+1] = (state[9] - ego_state[9]) / 340
            # 归一化高度差 (单位: km)
            norm_obs[offset+2] = (state[2] - ego_state[2]) / 1000
            # 攻击角
            norm_obs[offset+3] = AO
            # 逃离角
            norm_obs[offset+4] = TA
            # 归一化距离 (单位: 10km)
            norm_obs[offset+5] = R / 10000
            # 侧向标志
            norm_obs[offset+6] = side_flag
            # 更新偏移量
            offset += 6
        # 将观测值限制在观测空间范围内
        norm_obs = np.clip(norm_obs, self.observation_space.low, self.observation_space.high)
        return norm_obs  # 返回归一化观测值

    def normalize_action(self, env, agent_id, action):  # 动作归一化方法
        """Convert discrete action index into continuous value.  # 将离散动作索引转换为连续值
        """
        norm_act = np.zeros(4)  # 初始化归一化动作向量
        # 将副翼动作索引转换为连续值 [-1, 1]
        norm_act[0] = action[0] * 2. / (self.action_space.nvec[0] - 1.) - 1.
        # 将升降舵动作索引转换为连续值 [-1, 1]
        norm_act[1] = action[1] * 2. / (self.action_space.nvec[1] - 1.) - 1.
        # 将方向舵动作索引转换为连续值 [-1, 1]
        norm_act[2] = action[2] * 2. / (self.action_space.nvec[2] - 1.) - 1.
        # 将油门动作索引转换为连续值 [0.4, 0.9]
        norm_act[3] = action[3] * 0.5 / (self.action_space.nvec[3] - 1.) + 0.4
        return norm_act  # 返回归一化动作值

    def get_reward(self, env, agent_id, info: dict = ...) -> Tuple[float, dict]:  # 获取奖励方法
        if env.agents[agent_id].is_alive: # 如果智能体存活
            return super().get_reward(env, agent_id, info=info) # 调用父类的get_reward方法
        else:
            return 0.0, info # 如果智能体不存活，返回0奖励


class HierarchicalMultipleCombatTask(MultipleCombatTask):  # 定义HierarchicalMultipleCombatTask类，继承自MultipleCombatTask
    
    def __init__(self, config: str):  # 初始化方法，接收配置参数
        super().__init__(config)  # 调用父类的初始化方法
        self.lowlevel_policy = BaselineActor()  # 初始化底层策略网络
        self.lowlevel_policy.load_state_dict(torch.load(get_root_dir() + '/model/baseline_model.pt', map_location=torch.device('cpu'))) # 加载预训练的底层策略模型
        self.lowlevel_policy.eval()  # 设置模型为评估模式
        self.norm_delta_altitude = np.array([0.1, 0, -0.1]) # 定义归一化的高度变化量
        self.norm_delta_heading = np.array([-np.pi / 6, -np.pi / 12, 0, np.pi / 12, np.pi / 6]) # 定义归一化的航向变化量
        self.norm_delta_velocity = np.array([0.05, 0, -0.05]) # 定义归一化的速度变化量

    def load_action_space(self):  # 加载动作空间方法
        # 定义动作空间为MultiDiscrete类型，分别有3、5、3个离散值
        self.action_space = spaces.MultiDiscrete([3, 5, 3])

    def normalize_action(self, env, agent_id, action):  # 动作归一化方法
        """Convert high-level action into low-level action.  # 将高层动作转换为底层动作
        """
        # generate low-level input_obs  # 生成底层输入观测
        raw_obs = self.get_obs(env, agent_id)  # 获取原始观测值
        input_obs = np.zeros(12)  # 初始化输入观测向量
        # (1) delta altitude/heading/velocity  # (1) 高度/航向/速度变化量
        # 设置高度变化量
        input_obs[0] = self.norm_delta_altitude[action[0]]
        # 设置航向变化量
        input_obs[1] = self.norm_delta_heading[action[1]]
        # 设置速度变化量
        input_obs[2] = self.norm_delta_velocity[action[2]]
        # (2) ego info  # (2) 自身信息
        # 复制原始观测值的前9个元素
        input_obs[3:12] = raw_obs[:9]
        # 扩展维度以适应网络输入
        input_obs = np.expand_dims(input_obs, axis=0)
        # output low-level action  # 输出底层动作
        # 使用底层策略网络生成动作
        _action, _rnn_states = self.lowlevel_policy(input_obs, self._inner_rnn_states[agent_id])
        # 提取动作值
        action = _action.detach().cpu().numpy().squeeze(0)
        # 更新RNN状态
        self._inner_rnn_states[agent_id] = _rnn_states.detach().cpu().numpy()
        # normalize low-level action  # 归一化底层动作
        norm_act = np.zeros(4)  # 初始化归一化动作向量
        # 将副翼动作归一化到[-1, 1]
        norm_act[0] = action[0] / 20 - 1.
        # 将升降舵动作归一化到[-1, 1]
        norm_act[1] = action[1] / 20 - 1.
        # 将方向舵动作归一化到[-1, 1]
        norm_act[2] = action[2] / 20 - 1.
        # 将油门动作归一化到[0.4, 0.9]
        norm_act[3] = action[3] / 58 + 0.4
        return norm_act  # 返回归一化动作值

    def reset(self, env):  # 重置方法
        """Task-specific reset, include reward function reset.  # 特定任务的重置，包括奖励函数重置
        """
        # 初始化每个智能体的内部RNN状态
        self._inner_rnn_states = {agent_id: np.zeros((1, 1, 128)) for agent_id in env.agents.keys()}
        # 调用父类的reset方法
        return super().reset(env)



class HierarchicalMultipleCombatShootTask(HierarchicalMultipleCombatTask):  # 定义HierarchicalMultipleCombatShootTask类，继承自HierarchicalMultipleCombatTask
    def __init__(self, config: str):  # 初始化方法，接收配置参数
        super().__init__(config)  # 调用父类的初始化方法
        # 获取最大攻击角度配置，如果没有则默认为180度
        self.max_attack_angle = getattr(self.config, 'max_attack_angle', 180)
        # 获取最大攻击距离配置，如果没有则默认为无穷大
        self.max_attack_distance = getattr(self.config, 'max_attack_distance', np.inf)
        # 获取最小攻击间隔配置，如果没有则默认为125步
        self.min_attack_interval = getattr(self.config, 'min_attack_interval', 125)
        # 定义奖励函数列表
        self.reward_functions = [
            PostureReward(self.config),  # 姿态奖励函数
            MissilePostureReward(self.config),  # 导弹姿态奖励函数
            AltitudeReward(self.config),  # 高度奖励函数
            EventDrivenReward(self.config)  # 事件驱动奖励函数
        ]
    
    def load_observation_space(self):  # 加载观测空间方法
        # 计算观测向量长度：自身信息(9) + 所有智能体信息(4*6)
        self.obs_length = 9 + self.num_agents  * 6
        # 定义观测空间为Box类型，范围[-10, 10]，形状为(obs_length,)
        self.observation_space = spaces.Box(low=-10, high=10., shape=(self.obs_length,))
        # 定义共享观测空间为Box类型，范围[-10, 10]，形状为(num_agents * obs_length,)
        self.share_observation_space = spaces.Box(low=-10, high=10., shape=(self.num_agents * self.obs_length,))
    
    def load_action_space(self):  # 加载动作空间方法
        # 定义动作空间为MultiDiscrete类型，分别有3、5、3、2个离散值
        self.action_space = spaces.MultiDiscrete([3, 5, 3, 2])


    def get_obs(self, env, agent_id):  # 获取观测值方法
        norm_obs = np.zeros(self.obs_length)  # 初始化归一化观测向量
        # (1) ego info normalization  # (1) 自身信息归一化
        # 获取智能体的状态变量值
        ego_state = np.array(env.agents[agent_id].get_property_values(self.state_var))
        # 将经纬高坐标转换为东北天坐标系
        ego_cur_ned = LLA2NEU(*ego_state[:3], env.center_lon, env.center_lat, env.center_alt)
        # 构建自身特征向量：位置(NED) + 速度(NED)
        ego_feature = np.array([*ego_cur_ned, *(ego_state[6:9])])
        # 归一化高度 (单位: 5km)
        norm_obs[0] = ego_state[2] / 5000            # 0. ego altitude   (unit: 5km)
        # 归一化滚转角正弦值
        norm_obs[1] = np.sin(ego_state[3])           # 1. ego_roll_sin
        # 归一化滚转角余弦值
        norm_obs[2] = np.cos(ego_state[3])           # 2. ego_roll_cos
        # 归一化俯仰角正弦值
        norm_obs[3] = np.sin(ego_state[4])           # 3. ego_pitch_sin
        # 归一化俯仰角余弦值
        norm_obs[4] = np.cos(ego_state[4])           # 4. ego_pitch_cos
        # 归一化机体x轴速度 (单位: 马赫)
        norm_obs[5] = ego_state[9] / 340             # 5. ego v_body_x   (unit: mh)
        # 归一化机体y轴速度 (单位: 马赫)
        norm_obs[6] = ego_state[10] / 340            # 6. ego v_body_y   (unit: mh)
        # 归一化机体z轴速度 (单位: 马赫)
        norm_obs[7] = ego_state[11] / 340            # 7. ego v_body_z   (unit: mh)
        # 归一化真空速 (单位: 马赫)
        norm_obs[8] = ego_state[12] / 340            # 8. ego vc   (unit: mh)(unit: 5G)
        # (2) relative inof w.r.t partner+enemies state  # (2) 相对于队友和敌机的信息
        offset = 8  # 偏移量初始化为8
        # 遍历队友和敌机
        for sim in env.agents[agent_id].partners + env.agents[agent_id].enemies:
            # 获取状态变量值
            state = np.array(sim.get_property_values(self.state_var))
            # 将经纬高坐标转换为东北天坐标系
            cur_ned = LLA2NEU(*state[:3], env.center_lon, env.center_lat, env.center_alt)
            # 构建特征向量：位置(NED) + 速度(NED)
            feature = np.array([*cur_ned, *(state[6:9])])
            # 计算攻击角(AO)、逃离角(TA)、距离(R)和侧向标志
            AO, TA, R, side_flag = get_AO_TA_R(ego_feature, feature, return_side=True)
            # 归一化速度差 (单位: 马赫)
            norm_obs[offset+1] = (state[9] - ego_state[9]) / 340
            # 归一化高度差 (单位: km)
            norm_obs[offset+2] = (state[2] - ego_state[2]) / 1000
            # 攻击角
            norm_obs[offset+3] = AO
            # 逃离角
            norm_obs[offset+4] = TA
            # 归一化距离 (单位: 10km)
            norm_obs[offset+5] = R / 10000
            # 侧向标志
            norm_obs[offset+6] = side_flag
            # 更新偏移量
            offset += 6
        # 将观测值限制在观测空间范围内
        norm_obs = np.clip(norm_obs, self.observation_space.low, self.observation_space.high)
        # (3) missile info TODO: multiple missile and parnter's missile?  # (3) 导弹信息 TODO: 多导弹和队友导弹?
        # 检查是否有导弹警告
        missile_sim = env.agents[agent_id].check_missile_warning() #
        # 如果有导弹
        if missile_sim is not None:
            # 获取导弹位置和速度
            missile_feature = np.concatenate((missile_sim.get_position(), missile_sim.get_velocity()))
            # 计算导弹相对于自身的攻击角(AO)、逃离角(TA)、距离(R)和侧向标志
            ego_AO, ego_TA, R, side_flag = get_AO_TA_R(ego_feature, missile_feature, return_side=True)
            # 归一化导弹速度差 (单位: 马赫)
            norm_obs[offset + 1] = (np.linalg.norm(missile_sim.get_velocity()) - ego_state[9]) / 340
            # 归一化导弹高度差 (单位: km)
            norm_obs[offset + 2] = (missile_feature[2] - ego_state[2]) / 1000
            # 导弹攻击角
            norm_obs[offset + 3] = ego_AO
            # 导弹逃离角
            norm_obs[offset + 4] = ego_TA
            # 归一化导弹距离 (单位: 10km)
            norm_obs[offset + 5] = R / 10000
            # 导弹侧向标志
            norm_obs[offset + 6] = side_flag
        return norm_obs  # 返回归一化观测值

    def reset(self, env):  # 重置方法
        """Reset fighter blood & missile status  # 重置战斗机血量和导弹状态
        """
        # 初始化每个智能体的上次发射时间
        self._last_shoot_time = {agent_id: -self.min_attack_interval for agent_id in env.agents.keys()}
        # 初始化每个智能体的剩余导弹数量
        self._remaining_missiles = {agent_id: agent.num_missiles for agent_id, agent in env.agents.items()}
        # 初始化每个智能体的射击动作标志
        self._shoot_action = {agent_id: False for agent_id in env.agents.keys()}
        # 调用父类的reset方法
        return super().reset(env)

    def normalize_action(self, env, agent_id, action):  # 动作归一化方法
        # 设置射击动作标志
        self._shoot_action[agent_id] = action[3] > 0
        # 调用父类的normalize_action方法，只传入前3个动作
        return super().normalize_action(env, agent_id, action[:3])

    def step(self, env):  # 步进方法
        # 调用父类的step方法
        SingleCombatTask.step(self, env)
        # 遍历所有智能体
        for agent_id, agent in env.agents.items():
            # [RL-based missile launch with limited condition]  # [基于RL的有限条件导弹发射]
            # Determine whether can launch missile at the nearest enemy aircraft  # 判断是否可以向最近的敌机发射导弹
            # 计算到所有敌机的位置向量
            target_list = list(map(lambda x: x.get_position() - agent.get_position(), agent.enemies))
            # 计算到所有敌机的距离
            target_distance = list(map(np.linalg.norm, target_list))
            # 找到最近敌机的索引
            target_index = np.argmin(target_distance)
            # 获取到最近敌机的位置向量
            target = target_list[target_index]
            # 获取自身速度向量
            heading = agent.get_velocity()
            # 获取到最近敌机的距离
            distance = target_distance[target_index]
            # 计算攻击角度
            attack_angle = np.rad2deg(np.arccos(np.clip(np.sum(target * heading) / (distance * np.linalg.norm(heading) + 1e-8), -1, 1)))
            # 计算自上次发射以来的步数间隔
            shoot_interval = env.current_step - self._last_shoot_time[agent_id]

            # 判断是否满足发射条件：智能体存活、射击动作触发、有剩余导弹、攻击角度小于等于最大攻击角度、距离小于等于最大攻击距离、射击间隔大于等于最小攻击间隔
            shoot_flag = agent.is_alive and self._shoot_action[agent_id] and self._remaining_missiles[agent_id] > 0 \
                and attack_angle <= self.max_attack_angle and distance <= self.max_attack_distance and shoot_interval >= self.min_attack_interval
            # 如果满足发射条件
            if shoot_flag:
                # 生成新的导弹UID
                new_missile_uid = agent_id + str(self._remaining_missiles[agent_id])
                # 添加临时导弹模拟器
                env.add_temp_simulator(
                    MissileSimulator.create(parent=agent, target=agent.enemies[target_index], uid=new_missile_uid))
                # 减少剩余导弹数量
                self._remaining_missiles[agent_id] -= 1
                # 更新上次发射时间
                self._last_shoot_time[agent_id] = env.current_step
