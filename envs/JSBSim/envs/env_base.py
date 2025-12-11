"""
# @Author: ywwsnowboy@outlook.com
# @Date: 2025-10-20 18:51:49
# @LastEditors: m0_66238629@noreply.gitcode.com
# @LastEditTime: 2025-12-10 11:25:24
# @FilePath: /AirCombat/envs/JSBSim/envs/env_base.py
# @Description: 
# @Input: 
# @Output: 
# @
# @Copyright (c) 2025 by ywwsnowboy@outlook.com, All Rights Reserved. 
"""
import time  # 导入时间模块，用于时间相关的操作
import gymnasium  # 导入gymnasium库，用于创建强化学习环境
from gymnasium.utils import seeding  # 从gymnasium工具中导入seeding，用于随机数种子设置
import numpy as np  # 导入numpy库，用于数值计算
from typing import Dict, Any, Tuple  # 从typing模块导入类型注解，用于类型提示
from ..core.simulatior import AircraftSimulator, BaseSimulator  # 从上级目录的core.simulatior模块导入AircraftSimulator和BaseSimulator类
from ..tasks.task_base import BaseTask  # 从上级目录的tasks.task_base模块导入BaseTask类
from ..utils.utils import parse_config  # 从上级目录的utils.utils模块导入parse_config函数


class BaseEnv(gymnasium.Env):  # 定义BaseEnv类，该类继承自gymnasium.Env，作为强化学习环境的基类
    """
    一个包装 JSBSim 飞行动力学模块 (FDM) 的类，用于将飞机仿真作为符合 OpenAI Gym Env 接口的强化学习环境。
    A class wrapping the JSBSim flight dynamics module (FDM) for simulating
    aircraft as an RL environment conforming to the OpenAI Gym Env interface.

    BaseEnv 使用 Task 进行实例化，Task 实现特定的飞机控制任务，具有自己特定的观测/动作空间、变量和智能体奖励计算。
    An BaseEnv is instantiated with a Task that implements a specific aircraft control task with its
    own specific observation/action space and variables and agent_reward calculation.
    """ # 类的文档字符串，说明该类是包装JSBSim飞行动力学模块的强化学习环境
    metadata = {"render.modes": ["human", "txt"]}  # 定义环境的元数据，支持的渲染模式为human和txt

    def __init__(self, config_name: str):  # 初始化方法，接收配置文件名作为参数
        # basic args  # 基本参数设置
        self.config = parse_config(config_name)  # 解析配置文件并保存到self.config属性中
        self.max_steps = getattr(self.config, 'max_steps', 100)  # type: int  # 从配置中获取最大步数，默认为100
        self.sim_freq = getattr(self.config, 'sim_freq', 60)  # type: int  # 从配置中获取仿真频率，默认为60Hz
        self.agent_interaction_steps = getattr(self.config, 'agent_interaction_steps', 12)  # type: int  # 从配置中获取代理交互步数，默认为12
        self.center_lon, self.center_lat, self.center_alt = getattr(self.config, 'battle_field_center', (120.0, 60.0, 0.0))  # 从配置中获取战场中心的经纬度和高度，默认为(120.0, 60.0, 0.0)
        self._create_records = False  # 初始化记录创建标志为False
        self.load()  # 调用load方法加载任务和模拟器

    @property
    def num_agents(self) -> int:  # 定义num_agents属性，返回代理数量
        return self.task.num_agents  # 返回任务中的代理数量

    @property
    def observation_space(self) -> gymnasium.Space:  # 定义observation_space属性，返回观测空间
        return self.task.observation_space  # 返回任务的观测空间

    @property
    def action_space(self) -> gymnasium.Space:  # 定义action_space属性，返回动作空间
        return self.task.action_space  # 返回任务的动作空间

    @property
    def agents(self) -> Dict[str, AircraftSimulator]:  # 定义agents属性，返回代理字典
        return self._jsbsims  # 返回JSBSim模拟器字典

    @property
    def time_interval(self) -> int:  # 定义time_interval属性，返回时间间隔
        return self.agent_interaction_steps / self.sim_freq  # 计算并返回时间间隔（代理交互步数/仿真频率）

    def load(self):  # 定义load方法，用于加载任务和模拟器
        self.load_task()  # 调用load_task方法加载任务
        self.load_simulator()  # 调用load_simulator方法加载模拟器
        self.seed()  # 调用seed方法设置随机种子

    def load_task(self):  # 定义load_task方法，用于加载任务
        self.task = BaseTask(self.config)  # 根据配置创建BaseTask实例并保存到self.task属性中

    def load_simulator(self):  # 定义load_simulator方法，用于加载模拟器
        self._jsbsims = {}     # type: Dict[str, AircraftSimulator]  # 初始化JSBSim模拟器字典为空字典
        for uid, config in self.config.aircraft_configs.items():  # 遍历配置中的飞机配置项
            self._jsbsims[uid] = AircraftSimulator(  # 为每个配置项创建AircraftSimulator实例
                uid=uid,  # 传递唯一标识符
                color=config.get("color", "Red"),  # 从配置中获取颜色，默认为红色
                model=config.get("model", "f16"),  # 从配置中获取模型，默认为f16
                init_state=config.get("init_state"),  # 从配置中获取初始状态
                origin=getattr(self.config, 'battle_field_center', (120.0, 60.0, 0.0)),  # 从配置中获取原点坐标，默认为(120.0, 60.0, 0.0)
                sim_freq=self.sim_freq,  # 传递仿真频率
                num_missiles=config.get("missile", 0))  # 从配置中获取导弹数量，默认为0
        # Different teams have different uid[0]  # 不同队伍有不同的uid[0]
        _default_team_uid = list(self._jsbsims.keys())[0][0]  # 获取默认队伍的uid前缀
        self.ego_ids = [uid for uid in self._jsbsims.keys() if uid[0] == _default_team_uid]  # 筛选出本方代理的uid列表
        self.enm_ids = [uid for uid in self._jsbsims.keys() if uid[0] != _default_team_uid]  # 筛选出敌方代理的uid列表

        # Link jsbsims  # 链接jsbsims
        for key, sim in self._jsbsims.items():  # 遍历所有模拟器
            for k, s in self._jsbsims.items():  # 再次遍历所有模拟器
                if k == key:  # 如果是同一个模拟器
                    pass  # 跳过
                elif k[0] == key[0]:  # 如果是同一队伍的模拟器
                    sim.partners.append(s)  # 将其添加到合作伙伴列表中
                else:  # 如果是不同队伍的模拟器
                    sim.enemies.append(s)  # 将其添加到敌人列表中

        self._tempsims = {}    # type: Dict[str, BaseSimulator]  # 初始化临时模拟器字典为空字典

    def add_temp_simulator(self, sim: BaseSimulator):  # 定义add_temp_simulator方法，用于添加临时模拟器
        self._tempsims[sim.uid] = sim  # 将临时模拟器添加到临时模拟器字典中

    def reset(self) -> np.ndarray:  # 定义reset方法，用于重置环境状态，返回初始观测
        """Resets the state of the environment and returns an initial observation.

        Returns:
            obs (np.ndarray): initial observation
        """  # 方法的文档字符串，说明该方法重置环境状态并返回初始观测
        # reset sim  # 重置模拟器
        self.current_step = 0  # 将当前步数重置为0
        for sim in self._jsbsims.values():  # 遍历所有JSBSim模拟器
            sim.reload()  # 重新加载模拟器
        self._tempsims.clear()  # 清空临时模拟器字典
        # reset task  # 重置任务
        self.task.reset(self)  # 重置任务
        obs = self.get_obs()  # 获取观测
        return self._pack(obs)  # 返回打包后的观测

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, dict]:  # 定义step方法，执行一个时间步的环境动态，返回(观测, 奖励, 完成状态, 信息)
        """Run one timestep of the environment's dynamics. When end of
        episode is reached, you are responsible for calling `reset()`
        to reset this environment's observation. Accepts an action and
        returns a tuple (observation, reward_visualize, done, info).

        Args:
            action (np.ndarray): the agents' actions, allow opponent's action input

        Returns:
            (tuple):
                obs: agents' observation of the current environment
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

        dones = {}  # 初始化完成状态字典
        for agent_id in self.agents.keys():  # 遍历所有代理
            done, info = self.task.get_termination(self, agent_id, info)  # 获取代理的终止状态
            dones[agent_id] = [done]  # 将终止状态保存到字典中

        rewards = {}  # 初始化奖励字典
        for agent_id in self.agents.keys():  # 遍历所有代理
            reward, info = self.task.get_reward(self, agent_id, info)  # 获取代理的奖励
            rewards[agent_id] = [reward]  # 将奖励保存到字典中

        return self._pack(obs), self._pack(rewards), self._pack(dones), info  # 返回打包后的观测、奖励、完成状态和信息

    def get_obs(self):  # 定义get_obs方法，返回所有代理的观测
        """Returns all agent observations in a list.

        NOTE: Agents should have access only to their local observations
        during decentralised execution.
        """  # 方法的文档字符串，说明该方法返回所有代理的观测
        return dict([(agent_id, self.task.get_obs(self, agent_id)) for agent_id in self.agents.keys()])  # 返回包含所有代理观测的字典

    def get_state(self):  # 定义get_state方法，返回全局状态
        """Returns the global state.

        NOTE: This functon should not be used during decentralised execution.
        """  # 方法的文档字符串，说明该方法返回全局状态
        state = np.hstack([self.task.get_obs(self, agent_id) for agent_id in self.agents.keys()])  # 水平拼接所有代理的观测得到全局状态
        return dict([(agent_id, state.copy()) for agent_id in self.agents.keys()])  # 返回包含所有代理全局状态的字典

    def close(self):  # 定义close方法，清理环境对象
        """Cleans up this environment's objects

        NOTE: Environments automatically close() when garbage collected or when the
        program exits.
        """  # 方法的文档字符串，说明该方法清理环境对象
        for sim in self._jsbsims.values():  # 遍历所有JSBSim模拟器
            sim.close()  # 关闭模拟器
        for sim in self._tempsims.values():  # 遍历所有临时模拟器
            sim.close()  # 关闭临时模拟器
        self._jsbsims.clear()  # 清空JSBSim模拟器字典
        self._tempsims.clear()  # 清空临时模拟器字典

    def render(self, mode="txt", filepath='./JSBSimRecording.txt.acmi', tacview=None):  # 定义render方法，渲染环境
        """Renders the environment.

        The set of supported modes varies per environment. (And some

        environments do not support rendering at all.) By convention,

        if mode is:

        - human: print on the terminal
        - txt: output to txt.acmi files
        - real_time: realtime render with tacview by socket comm

        Note:

            Make sure that your class's metadata 'render.modes' key includes
              the list of supported modes. It's recommended to call super()
              in implementations to use the functionality of this method.
        :param mode: str, the mode to render with
        """  # 方法的文档字符串，说明该方法渲染环境
        if mode == "txt":  # 如果渲染模式为txt
            if not self._create_records:  # 如果还没有创建记录文件
                with open(filepath, mode='w', encoding='utf-8-sig') as f:  # 以写入模式打开文件
                    f.write("FileType=text/acmi/tacview\n")  # 写入文件类型
                    f.write("FileVersion=2.1\n")  # 写入文件版本
                    f.write("0,ReferenceTime=2020-04-01T00:00:00Z\n")  # 写入参考时间
                self._create_records = True  # 设置记录创建标志为True
            with open(filepath, mode='a', encoding='utf-8-sig') as f:  # 以追加模式打开文件
                timestamp = self.current_step * self.time_interval  # 计算时间戳
                f.write(f"#{timestamp:.2f}\n")  # 写入时间戳
                for sim in self._jsbsims.values():  # 遍历所有JSBSim模拟器
                    log_msg = sim.log()  # 获取模拟器日志消息
                    if log_msg is not None:  # 如果日志消息不为空
                        f.write(log_msg + "\n")  # 写入日志消息
                for sim in self._tempsims.values():  # 遍历所有临时模拟器
                    log_msg = sim.log()  # 获取临时模拟器日志消息
                    if log_msg is not None:  # 如果日志消息不为空
                        f.write(log_msg + "\n")  # 写入日志消息
        elif mode == "real_time":  # 如果渲染模式为real_time
            timestamp = self.current_step * self.time_interval  # 计算时间戳
            data = [f"#{timestamp:.2f}\n"]  # 初始化数据列表，包含时间戳
            for sim in self._jsbsims.values():  # 遍历所有JSBSim模拟器
                log_msg = sim.log()  # 获取模拟器日志消息
                if log_msg is not None:  # 如果日志消息不为空
                    data.append(log_msg + "\n")  # 将日志消息添加到数据列表中
        
            for sim in self._tempsims.values():  # 遍历所有临时模拟器
                log_msg = sim.log()  # 获取临时模拟器日志消息
                if log_msg is not None:  # 如果日志消息不为空
                    data.append(log_msg + "\n")  # 将日志消息添加到数据列表中

            data_str = "".join(data)  # 将数据列表连接成字符串
            # send data to tacview  # 发送数据到tacview
            try:
                if tacview is not None:
                    tacview.send_data_to_client(data_str)  # 通过tacview发送数据到客户端
                else:
                    import warnings
                    warnings.warn("Tacview client not provided, skipping real-time render.")
            except Exception as e:
                import warnings
                warnings.warn(f"Tacview send failed: {e}, falling back to txt mode")
                self.render(mode='txt', filepath=filepath)
                

        else:  # 其他情况
            raise NotImplementedError  # 抛出NotImplementedError异常

    def seed(self, seed=None):  # 定义seed方法，设置环境的随机数种子
        """
        设置此环境随机数生成器的种子。
        Sets the seed for this env's random number generator(s).
        注意：
            某些环境使用多个伪随机数生成器。
            我们需要捕获所有使用的这些种子，以确保多个生成器之间不存在意外的相关性。
        Note:
            Some environments use multiple pseudorandom number generators.
            We want to capture all such seeds used in order to ensure that
            there aren't accidental correlations between multiple generators.
        返回值：
            list<bigint>：返回此环境随机数生成器使用的种子列表。列表中的第一个值应该是“主”种子，
              即复现者应该传递给 'seed' 的值。通常，主种子等于提供的 'seed'，
              但例如如果 seed=None，则情况并非如此。
        Returns:
            list<bigint>: Returns the list of seeds used in this env's random
              number generators. The first value in the list should be the
              "main" seed, or the value which a reproducer should pass to
              'seed'. Often, the main seed equals the provided 'seed', but
              this won't be true if seed=None, for example.
        """  # 方法的文档字符串，说明该方法设置环境的随机数种子
        self.np_random, seed = seeding.np_random(seed)  # 使用seeding.np_random设置numpy随机数生成器的种子
        return [seed]  # 返回种子列表

    def _pack(self, data: Dict[str, Any]) -> np.ndarray:  # 定义_pack方法，将分离的键值字典打包成分组的numpy数组
        """Pack seperated key-value dict into grouped np.ndarray"""  # 方法的文档字符串，说明该方法将分离的键值字典打包成分组的numpy数组
        ego_data = np.array([data[uid] for uid in self.ego_ids])  # 将本方代理的数据转换为numpy数组
        enm_data = np.array([data[uid] for uid in self.enm_ids])  # 将敌方代理的数据转换为numpy数组
        if enm_data.shape[0] > 0:  # 如果敌方数据不为空
            data = np.concatenate((ego_data, enm_data))  # type: np.ndarray  # 将本方和敌方数据连接
        else:  # 否则
            data = ego_data  # type: np.ndarray  # 只使用本方数据
        try:  # 尝试
            assert np.isnan(data).sum() == 0  # 断言数据中没有NaN值
        except AssertionError:  # 捕获断言异常
            import pdb  # 导入pdb调试模块
            pdb.set_trace()  # 设置断点
        # only return data that belongs to RL agents  # 只返回属于强化学习代理的数据
        return data[:self.num_agents, ...]  # 返回前num_agents个数据

    def _unpack(self, data: np.ndarray) -> Dict[str, Any]:  # 定义_unpack方法，将分组的numpy数组解包成分离的键值字典
        """Unpack grouped np.ndarray into seperated key-value dict"""  # 方法的文档字符串，说明该方法将分组的numpy数组解包成分离的键值字典
        assert isinstance(data, (np.ndarray, list, tuple)) and len(data) == self.num_agents  # 断言数据是numpy数组、列表或元组且长度等于代理数量
        # unpack data in the same order to packing process  # 按照打包过程的相同顺序解包数据
        unpack_data = dict(zip((self.ego_ids + self.enm_ids)[:self.num_agents], data))  # 将数据与代理ID配对创建字典
        # fill in None for other not-RL agents  # 为其他非强化学习代理填充None
        for agent_id in (self.ego_ids + self.enm_ids)[self.num_agents:]:  # 遍历非强化学习代理
            unpack_data[agent_id] = None  # 将其值设为None
        return unpack_data  # 返回解包后的数据字典
