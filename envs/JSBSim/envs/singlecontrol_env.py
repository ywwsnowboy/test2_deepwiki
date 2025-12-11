"""
# @Author: ywwsnowboy@outlook.com
# @Date: 2025-10-20 18:51:49
# @LastEditors: ywwsnowboy@outlook.com
# @LastEditTime: 2025-10-21 09:50:09
# @FilePath: /CloseAirCombat/envs/JSBSim/envs/singlecontrol_env.py
# @Description: 
# @Input: 
# @Output: 
# @
# @Copyright (c) 2025 by ywwsnowboy@outlook.com, All Rights Reserved. 
"""
from .env_base import BaseEnv  # 从当前包的env_base模块导入BaseEnv基类
from ..tasks.heading_task import HeadingTask  # 从上级包的tasks.heading_task模块导入HeadingTask类


class SingleControlEnv(BaseEnv):  # 定义SingleControlEnv类，继承自BaseEnv基类，实现单代理飞控环境
    """
    SingleControlEnv is an fly-control env for single agent with no enemy fighters.
    """  # 类文档字符串，说明这是一个没有敌机的单代理飞控环境
    def __init__(self, config_name: str):  # 初始化方法，接收配置文件名作为参数
        super().__init__(config_name)  # 调用父类BaseEnv的初始化方法，传入配置文件名
        # Env-Specific initialization here!  # 环境特定的初始化代码
        assert len(self.agents.keys()) == 1, f"{self.__class__.__name__} only supports 1 aircraft!"  # 断言环境中代理数量必须为1，确保是单机环境
        self.init_states = None  # 初始化状态变量为None，用于存储初始状态

    def load_task(self):  # 定义加载任务的方法
        taskname = getattr(self.config, 'task', None)  # 从配置对象中获取任务名称属性，如果不存在则返回None
        if taskname == 'heading':  # 如果任务名称为heading
            self.task = HeadingTask(self.config)  # 创建HeadingTask实例并赋值给self.task
        else:  # 如果任务名称不是heading
            raise NotImplementedError(f'Unknown taskname: {taskname}')  # 抛出NotImplementedError异常，提示未知的任务名称

    def reset(self):  # 定义重置环境的方法
        self.current_step = 0  # 将当前步数重置为0
        self.reset_simulators()  # 调用reset_simulators方法重置模拟器
        self.heading_turn_counts = 0  # 将航向转换计数器重置为0
        self.task.reset(self)  # 调用任务的reset方法重置任务状态
        obs = self.get_obs()  # 获取当前环境的观测值
        return self._pack(obs)  # 返回打包后的观测值

    def reset_simulators(self):  # 定义重置模拟器的方法
        if self.init_states is None:  # 如果初始状态为空
            self.init_states = [sim.init_state.copy() for sim in self.agents.values()]  # 复制所有代理的初始状态并存储到init_states列表中
        init_heading = self.np_random.uniform(0., 180.)  # 随机生成初始航向角，范围为0到180度
        init_altitude = self.np_random.uniform(14000., 30000.)  # 随机生成初始高度，范围为14000到30000英尺
        init_velocities_u = self.np_random.uniform(400., 1200.)  # 随机生成初始速度，范围为400到1200英尺/秒
        for init_state in self.init_states:  # 遍历所有初始状态
            init_state.update({  # 更新初始状态字典
                'ic_psi_true_deg': init_heading,  # 设置初始偏航角（真航向）为随机生成的航向角
                'ic_h_sl_ft': init_altitude,  # 设置初始海平面高度为随机生成的高度
                'ic_u_fps': init_velocities_u,  # 设置初始速度为随机生成的速度
                'target_heading_deg': init_heading,  # 设置目标航向为初始航向
                'target_altitude_ft': init_altitude,  # 设置目标高度为初始高度
                'target_velocities_u_mps': init_velocities_u * 0.3048,  # 设置目标速度为初始速度（转换为米/秒，1英尺/秒=0.3048米/秒）
            })
        for idx, sim in enumerate(self.agents.values()):  # 遍历所有代理
            sim.reload(self.init_states[idx])  # 使用更新后的初始状态重新加载每个代理的模拟器
        self._tempsims.clear()  # 清空临时模拟器字典
