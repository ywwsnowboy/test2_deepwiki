"""
# @Author: ywwsnowboy@outlook.com
# @Date: 2025-10-20 18:51:49
# @LastEditors: ywwsnowboy@outlook.com
# @LastEditTime: 2025-10-21 09:49:11
# @FilePath: /CloseAirCombat/envs/JSBSim/envs/singlecombat_env.py
# @Description: 
# @Input: 
# @Output: 
# @
# @Copyright (c) 2025 by ywwsnowboy@outlook.com, All Rights Reserved. 
"""
import numpy as np  # 导入numpy库，用于数值计算和数组操作
from .env_base import BaseEnv  # 从当前包的env_base模块导入BaseEnv基类
from ..tasks import SingleCombatTask, SingleCombatDodgeMissileTask, HierarchicalSingleCombatDodgeMissileTask, \
    HierarchicalSingleCombatShootTask, SingleCombatShootMissileTask, HierarchicalSingleCombatTask  # 从上级包的tasks模块导入所有单机对抗任务类


class SingleCombatEnv(BaseEnv):  # 定义SingleCombatEnv类，继承自BaseEnv基类，实现一对一对抗环境
    """
    SingleCombatEnv is an one-to-one competitive environment.
    """  # 类文档字符串，说明这是一个一对一竞技环境
    def __init__(self, config_name: str):  # 初始化方法，接收配置文件名作为参数
        super().__init__(config_name)  # 调用父类BaseEnv的初始化方法，传入配置文件名
        # Env-Specific initialization here!  # 环境特定的初始化代码
        assert len(self.agents.keys()) == 2, f"{self.__class__.__name__} only supports 1v1 scenarios!"  # 断言环境中代理数量必须为2，确保是一对一场景
        self.init_states = None  # 初始化状态变量为None，用于存储初始状态

    def load_task(self):  # 定义加载任务的方法
        taskname = getattr(self.config, 'task', None)  # 从配置对象中获取任务名称属性，如果不存在则返回None
        if taskname == 'singlecombat':  # 如果任务名称为singlecombat
            self.task = SingleCombatTask(self.config)  # 创建SingleCombatTask实例并赋值给self.task
        elif taskname == 'hierarchical_singlecombat':  # 如果任务名称为hierarchical_singlecombat
            self.task = HierarchicalSingleCombatTask(self.config)  # 创建HierarchicalSingleCombatTask实例并赋值给self.task
        elif taskname == 'singlecombat_dodge_missile':  # 如果任务名称为singlecombat_dodge_missile
            self.task = SingleCombatDodgeMissileTask(self.config)  # 创建SingleCombatDodgeMissileTask实例并赋值给self.task
        elif taskname == 'singlecombat_shoot':  # 如果任务名称为singlecombat_shoot
            self.task = SingleCombatShootMissileTask(self.config)  # 创建SingleCombatShootMissileTask实例并赋值给self.task
        elif taskname == 'hierarchical_singlecombat_dodge_missile':  # 如果任务名称为hierarchical_singlecombat_dodge_missile
            self.task = HierarchicalSingleCombatDodgeMissileTask(self.config)  # 创建HierarchicalSingleCombatDodgeMissileTask实例并赋值给self.task
        elif taskname == 'hierarchical_singlecombat_shoot':  # 如果任务名称为hierarchical_singlecombat_shoot
            self.task = HierarchicalSingleCombatShootTask(self.config)  # 创建HierarchicalSingleCombatShootTask实例并赋值给self.task
        else:  # 如果任务名称不匹配以上任何一种
            raise NotImplementedError(f"Unknown taskname: {taskname}")  # 抛出NotImplementedError异常，提示未知的任务名称

    def reset(self) -> np.ndarray:  # 定义重置环境的方法，返回重置后的观测值
        self.current_step = 0  # 将当前步数重置为0
        self.reset_simulators()  # 调用reset_simulators方法重置模拟器
        self.task.reset(self)  # 调用任务的reset方法重置任务状态
        obs = self.get_obs()  # 获取当前环境的观测值
        return self._pack(obs)  # 返回打包后的观测值

    def reset_simulators(self):  # 定义重置模拟器的方法
        # switch side  # 切换双方位置的注释
        if self.init_states is None:  # 如果初始状态为空
            self.init_states = [sim.init_state.copy() for sim in self.agents.values()]  # 复制所有代理的初始状态并存储到init_states列表中
        # self.init_states[0].update({  # 注释掉的代码示例，用于更新第一个代理的初始状态
        #     'ic_psi_true_deg': (self.np_random.uniform(270, 540))%360,  # 注释掉的代码，设置偏航角初始值
        #     'ic_h_sl_ft': self.np_random.uniform(17000, 23000),  # 注释掉的代码，设置高度初始值
        # })
        init_states = self.init_states.copy()  # 复制初始状态列表
        self.np_random.shuffle(init_states)  # 随机打乱初始状态列表顺序，实现双方位置切换
        for idx, sim in enumerate(self.agents.values()):  # 遍历所有代理
            sim.reload(init_states[idx])  # 使用打乱后的初始状态重新加载每个代理的模拟器
        self._tempsims.clear()  # 清空临时模拟器字典
