"""
# @Author: ywwsnowboy@outlook.com
# @Date: 2025-10-20 18:51:49
# @LastEditors: ywwsnowboy@outlook.com
# @LastEditTime: 2025-10-21 09:41:27
# @FilePath: /CloseAirCombat/envs/JSBSim/envs/multiplecombat_env.py
# @Description: 
# @Input: 
# @Output: 
# @
# @Copyright (c) 2025 by ywwsnowboy@outlook.com, All Rights Reserved. 
"""
import numpy as np  # 导入numpy库，用于数值计算
from typing import Tuple, Dict, Any  # 从typing模块导入类型注解，用于类型提示
from .env_base import BaseEnv  # 从当前目录的env_base模块导入BaseEnv基类
from ..tasks.multiplecombat_task import HierarchicalMultipleCombatShootTask, HierarchicalMultipleCombatTask, MultipleCombatTask  # 从上级目录的tasks.multiplecombat_task模块导入多个任务类


class MultipleCombatEnv(BaseEnv):  # 定义MultipleCombatEnv类，继承自BaseEnv，实现多玩家对战环境
    """
    MultipleCombatEnv is an multi-player competitive environment.
    """  # 类的文档字符串，说明该类是一个多玩家竞技环境
    def __init__(self, config_name: str):  # 初始化方法，接收配置文件名作为参数
        super().__init__(config_name)  # 调用父类BaseEnv的初始化方法
        # Env-Specific initialization here!  # 环境特定的初始化代码
        self._create_records = False  # 初始化记录创建标志为False

    @property
    def share_observation_space(self):  # 定义share_observation_space属性，返回共享观测空间
        return self.task.share_observation_space  # 返回任务的共享观测空间

    def load_task(self):  # 定义load_task方法，用于加载任务
        taskname = getattr(self.config, 'task', None)  # 从配置中获取任务名称，如果没有则返回None
        if taskname == 'multiplecombat':  # 如果任务名称为multiplecombat
            self.task = MultipleCombatTask(self.config)  # 创建MultipleCombatTask实例
        elif taskname == 'hierarchical_multiplecombat':  # 如果任务名称为hierarchical_multiplecombat
            self.task = HierarchicalMultipleCombatTask(self.config)  # 创建HierarchicalMultipleCombatTask实例
        elif taskname == 'hierarchical_multiplecombat_shoot':  # 如果任务名称为hierarchical_multiplecombat_shoot
            self.task = HierarchicalMultipleCombatShootTask(self.config)  # 创建HierarchicalMultipleCombatShootTask实例
        else:  # 其他情况
            raise NotImplementedError(f"Unknown taskname: {taskname}")  # 抛出NotImplementedError异常，提示未知的任务名称

    def reset(self) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:  # 定义reset方法，用于重置环境状态，返回初始观测和共享观测
        """Resets the state of the environment and returns an initial observation.

        Returns:
            obs (dict): {agent_id: initial observation}
            share_obs (dict): {agent_id: initial state}
        """  # 方法的文档字符串，说明该方法重置环境状态并返回初始观测和共享观测
        self.current_step = 0  # 将当前步数重置为0
        self.reset_simulators()  # 调用reset_simulators方法重置模拟器
        self.task.reset(self)  # 重置任务
        obs = self.get_obs()  # 获取观测
        share_obs = self.get_state()  # 获取共享状态
        return self._pack(obs), self._pack(share_obs)  # 返回打包后的观测和共享观测

    def reset_simulators(self):  # 定义reset_simulators方法，用于重置模拟器
        # Assign new initial condition here!  # 在这里分配新的初始条件
        for sim in self._jsbsims.values():  # 遍历所有JSBSim模拟器
            sim.reload()  # 重新加载模拟器
        self._tempsims.clear()  # 清空临时模拟器字典

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, dict]:  # 定义step方法，执行一个时间步的环境动态，返回(观测, 共享观测, 奖励, 完成状态, 信息)
        """Run one timestep of the environment's dynamics. When end of
        episode is reached, you are responsible for calling `reset()`
        to reset this environment's observation. Accepts an action and
        returns a tuple (observation, reward_visualize, done, info).

        Args:
            action (dict): the agents' actions, each key corresponds to an agent_id

        Returns:
            (tuple):
                obs: agents' observation of the current environment
                share_obs: agents' share observation of the current environment
                rewards: amount of rewards returned after previous actions
                dones: whether the episode has ended, in which case further step() calls are undefined
                info: auxiliary information
        """  # 方法的文档字符串，说明该方法执行一个时间步的环境动态
        self.current_step += 1  # 当前步数加1
        info = {"current_step": self.current_step}  # 创建信息字典，包含当前步数

        # apply actions  # 应用动作
        action = self._unpack(action)  # 解包动作
        for agent_id in self.agents.keys():  # 遍历所有代理
            a_action = self.task.normalize_action(self, agent_id, action[agent_id])  # 标准化动作
            self.agents[agent_id].set_property_values(self.task.action_var, a_action)  # 设置代理的属性值
        # run simulation  # 运行仿真
        for _ in range(self.agent_interaction_steps):  # 根据代理交互步数循环运行仿真
            for sim in self._jsbsims.values():  # 遍历所有JSBSim模拟器
                sim.run()  # 运行模拟器
            for sim in self._tempsims.values():  # 遍历所有临时模拟器
                sim.run()  # 运行临时模拟器
        self.task.step(self)  # 执行任务的step方法
        obs = self.get_obs()  # 获取观测
        share_obs = self.get_state()  # 获取共享状态

        rewards = {}  # 初始化奖励字典
        for agent_id in self.agents.keys():  # 遍历所有代理
            reward, info = self.task.get_reward(self, agent_id, info)  # 获取代理的奖励
            rewards[agent_id] = [reward]  # 将奖励保存到字典中
        ego_reward = np.mean([rewards[ego_id] for ego_id in self.ego_ids])  # 计算本方代理的平均奖励
        enm_reward = np.mean([rewards[enm_id] for enm_id in self.enm_ids])  # 计算敌方代理的平均奖励
        for ego_id in self.ego_ids:  # 遍历所有本方代理
            rewards[ego_id] = [ego_reward]  # 将本方平均奖励分配给每个本方代理
        for enm_id in self.enm_ids:  # 遍历所有敌方代理
            rewards[enm_id] = [enm_reward]  # 将敌方平均奖励分配给每个敌方代理

        dones = {}  # 初始化完成状态字典
        for agent_id in self.agents.keys():  # 遍历所有代理
            done, info = self.task.get_termination(self, agent_id, info)  # 获取代理的终止状态
            dones[agent_id] = [done]  # 将终止状态保存到字典中

        return self._pack(obs), self._pack(share_obs), self._pack(rewards), self._pack(dones), info  # 返回打包后的观测、共享观测、奖励、完成状态和信息
