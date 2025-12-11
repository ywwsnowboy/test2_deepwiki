"""
# @Author: ywwsnowboy@outlook.com
# @Date: 2025-10-20 18:51:49
# @LastEditors: ywwsnowboy@outlook.com
# @LastEditTime: 2025-10-21 10:03:30
# @FilePath: /CloseAirCombat/envs/JSBSim/tasks/heading_task.py
# @Description: 
# @Input: 
# @Output: 
# @
# @Copyright (c) 2025 by ywwsnowboy@outlook.com, All Rights Reserved. 
"""
import numpy as np  # 导入numpy库，用于数值计算
from gymnasium import spaces  # 从gymnasium库导入spaces模块，用于定义动作和观察空间
from .task_base import BaseTask  # 从当前包的task_base模块导入BaseTask基类
from ..core.catalog import Catalog as c  # 从上级包的core.catalog模块导入Catalog类并重命名为c
from ..reward_functions import AltitudeReward, HeadingReward  # 从上级包的reward_functions模块导入AltitudeReward和HeadingReward奖励函数
from ..termination_conditions import ExtremeState, LowAltitude, Overload, Timeout, UnreachHeading  # 从上级包的termination_conditions模块导入各种终止条件


class HeadingTask(BaseTask):  # 定义HeadingTask类，继承自BaseTask基类
    '''
    Control target heading with discrete action space
    '''
    def __init__(self, config):  # 初始化方法，接收配置参数
        super().__init__(config)  # 调用父类的初始化方法

        self.reward_functions = [  # 定义奖励函数列表
            HeadingReward(self.config),  # 添加航向奖励函数
            AltitudeReward(self.config),  # 添加高度奖励函数
        ]
        self.termination_conditions = [  # 定义终止条件列表
            UnreachHeading(self.config),  # 添加无法到达航向终止条件
            ExtremeState(self.config),  # 添加极端状态终止条件
            Overload(self.config),  # 添加过载终止条件
            LowAltitude(self.config),  # 添加低高度终止条件
            Timeout(self.config),  # 添加超时终止条件
        ]

    @property
    def num_agents(self):  # 定义智能体数量属性
        return 1  # 返回智能体数量为1

    def load_variables(self):  # 加载变量方法
        self.state_var = [  # 定义状态变量列表
            c.delta_altitude,                   # 0. delta_h   (unit: m)  # 高度差，单位：米
            c.delta_heading,                    # 1. delta_heading  (unit: °)  # 航向差，单位：度
            c.delta_velocities_u,               # 2. delta_v   (unit: m/s)  # 速度差，单位：米/秒
            c.position_h_sl_m,                  # 3. altitude  (unit: m)  # 海拔高度，单位：米
            c.attitude_roll_rad,                # 4. roll      (unit: rad)  # 滚转角，单位：弧度
            c.attitude_pitch_rad,               # 5. pitch     (unit: rad)  # 俯仰角，单位：弧度
            c.velocities_u_mps,                 # 6. v_body_x   (unit: m/s)  # 机体坐标系x轴速度，单位：米/秒
            c.velocities_v_mps,                 # 7. v_body_y   (unit: m/s)  # 机体坐标系y轴速度，单位：米/秒
            c.velocities_w_mps,                 # 8. v_body_z   (unit: m/s)  # 机体坐标系z轴速度，单位：米/秒
            c.velocities_vc_mps,                # 9. vc        (unit: m/s)  # 当量速度，单位：米/秒
        ]
        self.action_var = [  # 定义动作变量列表
            c.fcs_aileron_cmd_norm,             # [-1., 1.]  # 副翼控制指令，范围：[-1, 1]
            c.fcs_elevator_cmd_norm,            # [-1., 1.]  # 升降舵控制指令，范围：[-1, 1]
            c.fcs_rudder_cmd_norm,              # [-1., 1.]  # 方向舵控制指令，范围：[-1, 1]
            c.fcs_throttle_cmd_norm,            # [0.4, 0.9]  # 油门控制指令，范围：[0.4, 0.9]
        ]
        self.render_var = [  # 定义渲染变量列表
            c.position_long_gc_deg,  # 经度，单位：度
            c.position_lat_geod_deg,  # 纬度，单位：度
            c.position_h_sl_m,  # 海拔高度，单位：米
            c.attitude_roll_rad,  # 滚转角，单位：弧度
            c.attitude_pitch_rad,  # 俯仰角，单位：弧度
            c.attitude_heading_true_rad,  # 真实航向角，单位：弧度
        ]

    def load_observation_space(self):  # 加载观察空间方法
        self.observation_space = spaces.Box(low=-10, high=10., shape=(12,))  # 定义观察空间为12维的连续空间，值域范围为[-10, 10]

    def load_action_space(self):  # 加载动作空间方法
        # aileron, elevator, rudder, throttle  # 副翼、升降舵、方向舵、油门
        self.action_space = spaces.MultiDiscrete([41, 41, 41, 30])  # 定义多离散动作空间，分别有41、41、41、30个离散值

    def get_obs(self, env, agent_id):  # 获取观察值方法
        """
        Convert simulation states into the format of observation_space.

        observation(dim 12):
            0. ego delta altitude      (unit: km)
            1. ego delta heading       (unit rad)
            2. ego delta velocities_u  (unit: mh)
            3. ego_altitude            (unit: 5km)
            4. ego_roll_sin
            5. ego_roll_cos
            6. ego_pitch_sin
            7. ego_pitch_cos
            8. ego v_body_x            (unit: mh)
            9. ego v_body_y            (unit: mh)
            10. ego v_body_z           (unit: mh)
            11. ego_vc                 (unit: mh)
        """
        obs = np.array(env.agents[agent_id].get_property_values(self.state_var))  # 获取智能体的状态变量值并转换为numpy数组
        norm_obs = np.zeros(12)  # 初始化12维的归一化观察值数组
        norm_obs[0] = obs[0] / 1000         # 0. ego delta altitude (unit: 1km)  # 高度差归一化，单位转换为千米
        norm_obs[1] = obs[1] / 180 * np.pi  # 1. ego delta heading  (unit rad)  # 航向差归一化，单位转换为弧度
        norm_obs[2] = obs[2] / 340          # 2. ego delta velocities_u (unit: mh)  # 速度差归一化，单位转换为马赫数
        norm_obs[3] = obs[3] / 5000         # 3. ego_altitude   (unit: 5km)  # 高度归一化，单位转换为5千米
        norm_obs[4] = np.sin(obs[4])        # 4. ego_roll_sin  # 滚转角的正弦值
        norm_obs[5] = np.cos(obs[4])        # 5. ego_roll_cos  # 滚转角的余弦值
        norm_obs[6] = np.sin(obs[5])        # 6. ego_pitch_sin  # 俯仰角的正弦值
        norm_obs[7] = np.cos(obs[5])        # 7. ego_pitch_cos  # 俯仰角的余弦值
        norm_obs[8] = obs[6] / 340          # 8. ego_v_north    (unit: mh)  # 北向速度归一化，单位转换为马赫数
        norm_obs[9] = obs[7] / 340          # 9. ego_v_east     (unit: mh)  # 东向速度归一化，单位转换为马赫数
        norm_obs[10] = obs[8] / 340         # 10. ego_v_down    (unit: mh)  # 垂直向下速度归一化，单位转换为马赫数
        norm_obs[11] = obs[9] / 340         # 11. ego_vc        (unit: mh)  # 当量速度归一化，单位转换为马赫数
        norm_obs = np.clip(norm_obs, self.observation_space.low, self.observation_space.high)  # 将归一化观察值限制在观察空间范围内
        return norm_obs  # 返回归一化观察值

    def normalize_action(self, env, agent_id, action):  # 归一化动作方法
        """Convert discrete action index into continuous value.
        """
        norm_act = np.zeros(4)  # 初始化4维的归一化动作数组
        norm_act[0] = action[0] * 2. / (self.action_space.nvec[0] - 1.) - 1.  # 将副翼离散动作索引转换为连续值，范围[-1, 1]
        norm_act[1] = action[1] * 2. / (self.action_space.nvec[1] - 1.) - 1.  # 将升降舵离散动作索引转换为连续值，范围[-1, 1]
        norm_act[2] = action[2] * 2. / (self.action_space.nvec[2] - 1.) - 1.  # 将方向舵离散动作索引转换为连续值，范围[-1, 1]
        norm_act[3] = action[3] * 0.5 / (self.action_space.nvec[3] - 1.) + 0.4  # 将油门离散动作索引转换为连续值，范围[0.4, 0.9]
        return norm_act  # 返回归一化动作值
