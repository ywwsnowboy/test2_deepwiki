"""
# @Author: ywwsnowboy@outlook.com
# @Date: 2025-11-30 08:35:45
# @LastEditors: m0_66238629@noreply.gitcode.com
# @LastEditTime: 2025-12-10 14:50:33
# @FilePath: /AirCombat/envs/env_wrappers.py
# @Description: 
# @Input: 
# @Output: 
# @
# @Copyright (c) 2025 by ywwsnowboy@outlook.com, All Rights Reserved. 
"""
"""
A simplified version from OpenAI Baselines code to work with gym.env parallelization.
"""  # 模块文档字符串，说明这是一个简化版的OpenAI Baselines代码，用于gym环境的并行化
import os  # 导入操作系统接口模块
import contextlib  # 导入上下文管理器模块
import numpy as np  # 导入NumPy数值计算库
from abc import ABC, abstractmethod  # 从abc模块导入抽象基类和抽象方法装饰器
from multiprocessing import Pipe, Process  # 从multiprocessing模块导入管道和进程类
from multiprocessing.connection import Connection  # 从multiprocessing.connection导入连接类


class CloudpickleWrapper(object):  # 定义CloudpickleWrapper类，用于序列化内容
    """
    使用 cloudpickle 序列化内容（否则 multiprocessing 会尝试使用 pickle）。
    Uses cloudpickle to serialize contents (otherwise multiprocessing tries to use pickle)
    """  # 类文档字符串，说明该类使用cloudpickle序列化内容，否则多进程会尝试使用pickle

    def __init__(self, x):  # 初始化方法，接收一个参数x
        self.x = x  # 将传入的参数赋值给实例变量x

    def __getstate__(self):  # 定义获取状态的方法
        import cloudpickle  # 导入cloudpickle模块
        return cloudpickle.dumps(self.x)  # 使用cloudpickle序列化x并返回

    def __setstate__(self, ob):  # 定义设置状态的方法，接收序列化后的对象ob
        import pickle  # 导入pickle模块
        self.x = pickle.loads(ob)  # 使用pickle反序列化ob并赋值给x


@contextlib.contextmanager  # 使用contextlib.contextmanager装饰器定义上下文管理器
def clear_mpi_env_vars():  # 定义清除MPI环境变量的上下文管理器函数
    """
    from mpi4py import MPI 默认会调用 MPI_Init。如果子进程拥有 MPI 环境变量，MPI 会认为该子进程像父进程一样也是一个 MPI 进程，
    从而导致诸如挂起（hang）等糟糕的事情发生。这个上下文管理器是一种权宜之计（hacky way），
    用于在启动多进程 Processes 等时候临时清除那些环境变量。
    from mpi4py import MPI will call MPI_Init by default.  If the child process has MPI environment variables, 
    MPI will think that the child process is an MPI process just like the parent and do bad things such as hang.
    This context manager is a hacky way to clear those environment variables temporarily such as 
    when we are starting multiprocessing Processes.
    """  # 函数文档字符串，解释为什么要清除MPI环境变量以及该上下文管理器的作用
    removed_environment = {}  # 创建空字典用于存储被移除的环境变量
    for k, v in list(os.environ.items()):  # 遍历所有环境变量
        for prefix in ['OMPI_', 'PMI_']:  # 遍历MPI相关的前缀
            if k.startswith(prefix):  # 如果环境变量名以MPI前缀开头
                removed_environment[k] = v  # 将该环境变量存储到removed_environment字典中
                del os.environ[k]  # 从系统环境变量中删除该变量
    try:
        yield  # 执行上下文管理器中的代码块
    finally: # 无论异常是否发生都执行下面的代码
        os.environ.update(removed_environment)  # 恢复之前删除的环境变量


class VecEnv(ABC):  # 定义VecEnv抽象基类，继承自ABC
    """
    An abstract asynchronous, vectorized environment.
    Used to batch data from multiple copies of an environment, so that
    each observation becomes an batch of observations, and expected action is a batch of actions to
    be applied per-environment.
    """  # 类文档字符串，说明这是一个异步向量化环境的抽象类
    closed = False  # 定义类变量closed，初始值为False，表示环境是否已关闭

    def __init__(self, num_envs, observation_space, action_space):  # 初始化方法，接收环境数量、观测空间和动作空间
        self.num_envs = num_envs  # 设置环境数量
        self.observation_space = observation_space  # 设置观测空间
        self.action_space = action_space  # 设置动作空间

    @abstractmethod  # 抽象方法装饰器
    def reset(self):  # 定义抽象方法reset
        """
        Reset all the environments and return an array of observations, or a dict of observation arrays.

        If step_async is still doing work, that work will be cancelled and step_wait() should not be called
        until step_async() is invoked again.
        """  # 方法文档字符串，说明reset方法的作用和注意事项
        pass  # 抽象方法占位符

    @abstractmethod  # 抽象方法装饰器
    def step_async(self, actions):  # 定义抽象方法step_async，接收动作参数
        """
        Tell all the environments to start taking a step with the given actions.
        Call step_wait() to get the results of the step.

        You should not call this if a step_async run is already pending.
        """  # 方法文档字符串，说明step_async方法的作用和注意事项
        pass  # 抽象方法占位符

    @abstractmethod  # 抽象方法装饰器
    def step_wait(self):  # 定义抽象方法step_wait
        """
        Wait for the step taken with step_async().

        Returns (obs, rews, dones, infos):
         - obs: an array of observations, or a dict of
                arrays of observations.
         - rews: an array of rewards
         - dones: an array of "episode done" booleans
         - infos: a sequence of info objects
        """  # 方法文档字符串，说明step_wait方法的返回值
        pass  # 抽象方法占位符

    def close_extras(self):  # 定义close_extras方法，用于清理额外资源
        """
        Clean up the extra resources, beyond what's in this base class.
        Only runs when not self.closed.
        """  # 方法文档字符串，说明该方法的作用
        pass  # 默认实现为空

    def close(self):  # 定义close方法，用于关闭环境
        if self.closed:  # 如果环境已经关闭
            return  # 直接返回
        self.close_extras()  # 调用close_extras方法清理额外资源
        self.closed = True  # 将closed标志设置为True

    def step(self, actions):  # 定义step方法，接收动作参数
        """
        Step the environments synchronously.

        This is available for backwards compatibility.
        """  # 方法文档字符串，说明该方法是为了向后兼容
        self.step_async(actions)  # 异步执行动作
        return self.step_wait()  # 等待并返回执行结果


class DummyVecEnv(VecEnv):  # 定义DummyVecEnv类，继承自VecEnv
    """
    VecEnv 顺序运行多个环境，也就是说，step 和 reset 命令一次发送到一个环境。在调试和 num_env == 1 时很有用（在后一种情况下，避免了通信开销）

    VecEnv that does runs multiple environments sequentially, that is, the step and reset commands are send to one environment at a time.
    Useful when debugging and when num_env == 1 (in the latter case, avoids communication overhead)
    """  # 类文档字符串，说明DummyVecEnv的特点和用途
    def __init__(self, env_fns):  # 初始化方法，接收环境创建函数列表
        self.envs = [fn() for fn in env_fns]  # 通过环境创建函数列表创建环境实例列表
        env = self.envs[0]  # 获取第一个环境实例
        super().__init__(len(self.envs), env.observation_space, env.action_space)  # 调用父类初始化方法

        self.actions = None  # 初始化动作缓存为None
        self.num_agents = getattr(self.envs[0], "num_agents", 1)  # 获取环境中的智能体数量，默认为1

    def step_async(self, actions):  # 实现step_async方法
        self.actions = actions  # 将传入的动作保存到实例变量中

    def step_wait(self):  # 实现step_wait方法
        results = [env.step(a) for (a, env) in zip(self.actions, self.envs)]  # 对每个环境执行相应的动作
        obss, rewards, dones, infos = map(list, zip(*results))  # 解包执行结果
        for (i, done) in enumerate(dones):  # 遍历完成标志列表
            if 'bool' in done.__class__.__name__:  # 如果完成标志是布尔类型
                if done:  # 如果环境已完成
                    obss[i] = self.envs[i].reset()  # 重置对应环境并更新观测值
            elif isinstance(done, (list, tuple, np.ndarray)):  # 如果完成标志是列表、元组或numpy数组
                if np.all(done):  # 如果所有环境都已完成
                    obss[i] = self.envs[i].reset()  # 重置对应环境并更新观测值
            elif isinstance(done, dict):  # 如果完成标志是字典
                if np.all(list(done.values())):  # 如果所有值都为True
                    obss[i] = self.envs[i].reset()  # 重置对应环境并更新观测值
            else:  # 其他类型
                raise NotImplementedError("Unexpected type of done!")  # 抛出未实现错误
        self.actions = None  # 清空动作缓存
        return self._flatten(obss), self._flatten(rewards), self._flatten(dones), np.array(infos)  # 返回扁平化后的结果

    def reset(self):  # 实现reset方法
        obss = [env.reset() for env in self.envs]  # 重置所有环境
        return self._flatten(obss)  # 返回扁平化后的观测值

    def close(self):  # 实现close方法
        for env in self.envs:  # 遍历所有环境
            env.close()  # 关闭每个环境

    def render(self, mode, filepath, tacview=None):  # 实现render方法，接收渲染模式、文件路径和tacview参数
        if mode == 'txt':  # 如果渲染模式为txt
            self.envs[0].render(mode, filepath, tacview)  # 调用第一个环境的render方法

    @classmethod  # 类方法装饰器
    def _flatten(cls, v):  # 定义私有类方法_flatten，用于扁平化数据
        assert isinstance(v, (list, tuple))  # 断言输入是列表或元组
        assert len(v) > 0  # 断言输入长度大于0

        if isinstance(v[0], dict):  # 如果第一个元素是字典
            return {k: np.stack([v_[k] for v_ in v]) for k in v[0].keys()}  # 对字典中的每个键值进行堆叠
        else:  # 否则
            return np.stack(v)  # 直接堆叠数组


def worker(child_conn: Connection, parent_conn: Connection, env_fn_wrappers):  # 定义worker函数，用于在子进程中维护环境实例
    """在子进程中维护一个环境实例，
    通过 multiprocessing.Pipe 与父进程通信。

    参数:
        child_conn (Connection): 用于当前子进程发送/接收数据。
        parent_conn (Connection): 用于主进程发送/接收数据。[需要在子进程中关闭！]
        env_fn_wrappers (method): 创建 gym.Env 实例的函数。
    """  # 函数文档字符串，说明worker函数的作用和参数
    def step_env(env, action):  # 定义内部函数step_env，用于执行环境步骤
        obs, reward, done, info = env.step(action)  # 执行环境步骤
        if 'bool' in done.__class__.__name__:  # 如果完成标志是布尔类型
            if done:  # 如果环境已完成
                obs = env.reset()  # 重置环境
        elif isinstance(done, (list, tuple, np.ndarray)):  # 如果完成标志是列表、元组或numpy数组
            if np.all(done):  # 如果所有环境都已完成
                obs = env.reset()  # 重置环境
        elif isinstance(done, dict):  # 如果完成标志是字典
            if np.all(list(done.values())):  # 如果所有值都为True
                obs = env.reset()  # 重置环境
        else:  # 其他类型
            raise NotImplementedError("Unexpected type of done!")  # 抛出未实现错误
        return obs, reward, done, info  # 返回执行结果

    parent_conn.close()  # 关闭父进程连接
    envs = [env_fn_wrapper() for env_fn_wrapper in env_fn_wrappers.x]  # 通过环境创建函数包装器创建环境实例列表
    try:
        while True:  # 无限循环
            cmd, data = child_conn.recv()  # 接收命令和数据
            if cmd == 'step':  # 如果命令是step
                child_conn.send([step_env(env, action) for env, action in zip(envs, data)])  # 执行步骤并发送结果
            elif cmd == 'reset':  # 如果命令是reset
                child_conn.send([env.reset() for env in envs])  # 重置所有环境并发送结果
            elif cmd == 'close':  # 如果命令是close
                child_conn.close()  # 关闭连接
                break  # 退出循环
            elif cmd == 'get_spaces':  # 如果命令是get_spaces
                child_conn.send(CloudpickleWrapper((envs[0].observation_space, envs[0].action_space)))  # 发送观测空间和动作空间
            elif cmd == 'get_num_agents':  # 如果命令是get_num_agents
                child_conn.send(CloudpickleWrapper((getattr(envs[0], "num_agents", 1))))  # 发送智能体数量
            else:  # 其他命令
                raise NotImplementedError  # 抛出未实现错误
    except KeyboardInterrupt:  # 捕获键盘中断异常
        print('SubprocVecEnv worker: got KeyboardInterrupt')  # 打印中断信息
    finally:  # 最终处理
        for env in envs:  # 遍历所有环境
            env.close()  # 关闭每个环境


class SubprocVecEnv(VecEnv):  # 定义SubprocVecEnv类，继承自VecEnv
    """
    该类在子进程中并行运行多个环境，并通过管道（pipes）与它们通信。建议在 num_envs > 1 且 step() 成为瓶颈时使用。
    """  # 类文档字符串，说明SubprocVecEnv的特点和推荐使用场景
    def __init__(self, env_fns, context='spawn', in_series=1):  # 初始化方法，接收环境创建函数列表、上下文和串行数量
        """
        参数:
            env_fns: 可调用对象的迭代器 - 创建要在子进程中运行的环境的函数。需要能够被 cloud-pickle 序列化。
            context (str, optional): 默认为 'spawn'。
            in_series (int, optional): 单个进程中串行运行的环境数量。默认为 1。
                (例如：当 len(env_fns) == 12 且 in_series == 3 时，它将运行 4 个进程，每个进程串行运行 3 个环境)
        """  # 初始化方法文档字符串，说明参数含义
        self.waiting = False  # 初始化等待标志为 False
        self.closed = False  # 初始化关闭标志为 False
        self.in_series = in_series  # 设置串行环境数量
        nenvs = len(env_fns)  # 获取环境总数
        assert nenvs % in_series == 0, "Number of envs must be divisible by number of envs to run in series"  # 断言环境总数能被串行数整除
        self.nremotes = nenvs // in_series  # 计算远程连接数量
        env_fns = np.array_split(env_fns, self.nremotes)  # 将环境创建函数列表分割成多个子列表
        # create Pipe connections to send/recv data from subprocesses,  # 注释说明创建管道连接用于子进程间通信
        self.parent_conns, self.child_conns = zip(*[Pipe() for _ in range(self.nremotes)])  # 创建管道连接对
        self.ps = [Process(target=worker, args=(child_conn, parent_conn, CloudpickleWrapper(env_fn)))  # 创建进程列表
                   for (child_conn, parent_conn, env_fn) in zip(self.child_conns, self.parent_conns, env_fns)]  # 为每个环境子列表创建一个进程
        for p in self.ps:  # 遍历所有进程
            p.daemon = True  # 设置为守护进程
            with clear_mpi_env_vars():  # 使用清除MPI环境变量的上下文管理器
                p.start()  # 启动进程
        for child_conn in self.child_conns:  # 遍历工作端远程连接
            child_conn.close()  # 关闭工作端连接

        self.parent_conns[0].send(('get_spaces', None))  # 向第一个远程连接发送获取空间信息的命令
        observation_space, action_space = self.parent_conns[0].recv().x  # 接收观测空间和动作空间信息
        super().__init__(nenvs, observation_space, action_space)  # 调用父类初始化方法

        self.parent_conns[0].send(('get_num_agents', None))  # 向第一个远程连接发送获取智能体数量的命令
        self.num_agents = self.parent_conns[0].recv().x  # 接收智能体数量信息

    def step_async(self, actions):  # 实现step_async方法
        self._assert_not_closed()  # 断言环境未关闭
        actions = np.array_split(actions, self.nremotes)  # 将动作数组分割成多个子数组
        for parent_conn, action in zip(self.parent_conns, actions):  # 遍历远程连接和动作子数组
            parent_conn.send(('step', action))  # 发送步骤命令和动作数据
        self.waiting = True  # 设置等待标志为True

    def step_wait(self):  # 实现step_wait方法
        self._assert_not_closed()  # 断言环境未关闭
        results = [parent_conn.recv() for parent_conn in self.parent_conns]  # 从所有远程连接接收结果
        results = self._flatten_series(results)  # [[tuple] * in_series] * nremotes => [tuple] * nenvs  # 扁平化串行结果
        self.waiting = False  # 设置等待标志为False
        obss, rewards, dones, infos = zip(*results)  # 解包结果
        return self._flatten(obss), self._flatten(rewards), self._flatten(dones), np.array(infos)  # 返回扁平化后的结果

    def reset(self):  # 实现reset方法
        self._assert_not_closed()  # 断言环境未关闭
        for parent_conn in self.parent_conns:  # 遍历所有远程连接
            parent_conn.send(('reset', None))  # 发送重置命令
        obss = [parent_conn.recv() for parent_conn in self.parent_conns]  # 从所有远程连接接收重置后的观测值
        obss = self._flatten_series(obss)  # 扁平化串行结果
        return self._flatten(obss)  # 返回扁平化后的观测值

    def close_extras(self):  # 实现close_extras方法
        if self.waiting:  # 如果正在等待
            for parent_conn in self.parent_conns:  # 遍历所有远程连接
                parent_conn.recv()  # 接收数据以清除等待状态
        for parent_conn in self.parent_conns:  # 遍历所有远程连接
            parent_conn.send(('close', None))  # 发送关闭命令
        for p in self.ps:  # 遍历所有进程
            p.join()  # 等待进程结束

    def _assert_not_closed(self):  # 定义私有方法_assert_not_closed，用于断言环境未关闭
        assert not self.closed, "Trying to operate on a SubprocVecEnv after calling close()"  # 断言环境未关闭

    @classmethod  # 类方法装饰器
    def _flatten(cls, v):  # 定义私有类方法_flatten，用于扁平化数据
        assert isinstance(v, (list, tuple))  # 断言输入是列表或元组
        assert len(v) > 0  # 断言输入长度大于0

        if isinstance(v[0], dict):  # 如果第一个元素是字典
            return {k: np.stack([v_[k] for v_ in v]) for k in v[0].keys()}  # 对字典中的每个键值进行堆叠
        else:  # 否则
            return np.stack(v)  # 直接堆叠数组

    @classmethod  # 类方法装饰器
    def _flatten_series(cls, v):  # 定义私有类方法_flatten_series，用于扁平化串行数据
        assert isinstance(v, (list, tuple))  # 断言输入是列表或元组
        assert len(v) > 0  # 断言输入长度大于0
        assert all([len(v_) > 0 for v_ in v])  # 断言所有子列表长度大于0

        return [v__ for v_ in v for v__ in v_]  # 扁平化嵌套列表


class ShareVecEnv(VecEnv):  # 定义ShareVecEnv类，继承自VecEnv
    """
    Multi-agent version of VevEnv, that is, support `share_observation_space` interface.
    """  # 类文档字符串，说明ShareVecEnv是多智能体版本的VecEnv，支持共享观测空间接口
    def __init__(self, num_envs, observation_space, share_observation_space, action_space):  # 初始化方法，接收环境数量、观测空间、共享观测空间和动作空间
        super().__init__(num_envs, observation_space, action_space)  # 调用父类初始化方法
        self.share_observation_space = share_observation_space  # 设置共享观测空间


class ShareDummyVecEnv(DummyVecEnv, ShareVecEnv):  # 定义ShareDummyVecEnv类，继承自DummyVecEnv和ShareVecEnv
    """
    Multi-agent version of DummyVecEnv, that is, support `share_observation_space` interface.

    DummyVecEnv is a VecEnv that does runs multiple environments sequentially, that is,
    the step and reset commands are send to one environment at a time.
    Useful when debugging and when num_env == 1 (in the latter case,
    avoids communication overhead)
    """  # 类文档字符串，说明ShareDummyVecEnv是多智能体版本的DummyVecEnv
    def __init__(self, env_fns):  # 初始化方法，接收环境创建函数列表
        self.envs = [fn() for fn in env_fns]  # 通过环境创建函数列表创建环境实例列表
        env = self.envs[0]  # 获取第一个环境实例
        ShareVecEnv.__init__(self, len(self.envs), env.observation_space, env.share_observation_space, env.action_space)  # 调用ShareVecEnv初始化方法
        self.actions = None  # 初始化动作缓存为None
        self.num_agents = getattr(self.envs[0], "num_agents", 1)  # 获取环境中的智能体数量，默认为1

    def step_wait(self):  # 实现step_wait方法
        results = [env.step(a) for (a, env) in zip(self.actions, self.envs)]  # 对每个环境执行相应的动作
        obs, share_obs, rews, dones, infos = map(list, zip(*results))  # 解包执行结果，包括共享观测值
        for (i, done) in enumerate(dones):  # 遍历完成标志列表
            if 'bool' in done.__class__.__name__:  # 如果完成标志是布尔类型
                if done:  # 如果环境已完成
                    obs[i], share_obs[i] = self.envs[i].reset()  # 重置对应环境并更新观测值和共享观测值
            elif isinstance(done, (list, tuple, np.ndarray)):  # 如果完成标志是列表、元组或numpy数组
                if np.all(done):  # 如果所有环境都已完成
                    obs[i], share_obs[i] = self.envs[i].reset()  # 重置对应环境并更新观测值和共享观测值
            elif isinstance(done, dict):  # 如果完成标志是字典
                if np.all(list(done.values())):  # 如果所有值都为True
                    obs[i], share_obs[i] = self.envs[i].reset()  # 重置对应环境并更新观测值和共享观测值
            else:  # 其他类型
                raise NotImplementedError("Unexpected type of done!")  # 抛出未实现错误
        self.actions = None  # 清空动作缓存
        return self._flatten(obs), self._flatten(share_obs), self._flatten(rews), self._flatten(dones), np.array(infos)  # 返回扁平化后的结果

    def reset(self):  # 实现reset方法
        results = [env.reset() for env in self.envs]  # 重置所有环境
        obs, share_obs = map(np.array, zip(*results))  # 解包重置结果，包括共享观测值
        return obs, share_obs  # 返回观测值和共享观测值


def shareworker(remote: Connection, parent_remote: Connection, env_fn_wrappers):  # 定义shareworker函数，用于在子进程中维护多智能体环境实例
    """Maintain an environment instance in subprocess,
    communicate with parent-process via multiprocessing.Pipe.

    Args:
        remote (Connection): used for current subprocess to send/receive data.
        parent_remote (Connection): used for mainprocess to send/receive data. [Need to be closed in subprocess!]
        env_fn_wrappers (method): functions to create gym.Env instance.
    """  # 函数文档字符串，说明shareworker函数的作用和参数
    def step_env(env, action):  # 定义内部函数step_env，用于执行环境步骤
        obs, share_obs, reward, done, info = env.step(action)  # 执行环境步骤，获取共享观测值
        if 'bool' in done.__class__.__name__:  # 如果完成标志是布尔类型
            if done:  # 如果环境已完成
                obs, share_obs = env.reset()  # 重置环境并获取新的观测值和共享观测值
        elif isinstance(done, (list, tuple, np.ndarray)):  # 如果完成标志是列表、元组或numpy数组
            if np.all(done):  # 如果所有环境都已完成
                obs, share_obs = env.reset()  # 重置环境并获取新的观测值和共享观测值
        elif isinstance(done, dict):  # 如果完成标志是字典
            if np.all(list(done.values())):  # 如果所有值都为True
                obs, share_obs = env.reset()  # 重置环境并获取新的观测值和共享观测值
        else:  # 其他类型
            raise NotImplementedError("Unexpected type of done!")  # 抛出未实现错误
        return obs, share_obs, reward, done, info  # 返回执行结果，包括共享观测值

    parent_remote.close()  # 关闭父进程连接
    envs = [env_fn_wrapper() for env_fn_wrapper in env_fn_wrappers.x]  # 通过环境创建函数包装器创建环境实例列表
    try:
        while True:  # 无限循环
            cmd, data = remote.recv()  # 接收命令和数据
            if cmd == 'step':  # 如果命令是step
                remote.send([step_env(env, action) for env, action in zip(envs, data)])  # 执行步骤并发送结果
            elif cmd == 'reset':  # 如果命令是reset
                remote.send([env.reset() for env in envs])  # 重置所有环境并发送结果
            elif cmd == 'close':  # 如果命令是close
                remote.close()  # 关闭连接
                break  # 退出循环
            elif cmd == 'get_spaces':  # 如果命令是get_spaces
                remote.send(CloudpickleWrapper((envs[0].observation_space, envs[0].share_observation_space, envs[0].action_space)))  # 发送观测空间、共享观测空间和动作空间
            elif cmd == 'get_num_agents':  # 如果命令是get_num_agents
                remote.send(CloudpickleWrapper((getattr(envs[0], "num_agents", 1))))  # 发送智能体数量
            else:  # 其他命令
                raise NotImplementedError  # 抛出未实现错误
    except KeyboardInterrupt:  # 捕获键盘中断异常
        print('SubprocVecEnv worker: got KeyboardInterrupt')  # 打印中断信息
    finally:  # 最终处理
        for env in envs:  # 遍历所有环境
            env.close()  # 关闭每个环境


class ShareSubprocVecEnv(SubprocVecEnv, ShareVecEnv):  # 定义ShareSubprocVecEnv类，继承自SubprocVecEnv和ShareVecEnv
    def __init__(self, env_fns, context='spawn', in_series=1):  # 初始化方法，接收环境创建函数列表、上下文和串行数量
        self.waiting = False  # 初始化等待标志为False
        self.closed = False  # 初始化关闭标志为False
        self.in_series = in_series  # 设置串行环境数量
        nenvs = len(env_fns)  # 获取环境总数
        assert nenvs % in_series == 0, "Number of envs must be divisible by number of envs to run in series"  # 断言环境总数能被串行数整除
        self.nremotes = nenvs // in_series  # 计算远程连接数量
        env_fns = np.array_split(env_fns, self.nremotes)  # 将环境创建函数列表分割成多个子列表
        # create Pipe connections to send/recv data from subprocesses,  # 注释说明创建管道连接用于子进程间通信
        self.remotes, self.work_remotes = zip(*[Pipe() for _ in range(self.nremotes)])  # 创建管道连接对
        self.ps = [Process(target=shareworker, args=(work_remote, remote, CloudpickleWrapper(env_fn)))  # 创建进程列表
                   for (work_remote, remote, env_fn) in zip(self.work_remotes, self.remotes, env_fns)]  # 为每个环境子列表创建一个进程
        for p in self.ps:  # 遍历所有进程
            p.daemon = True  # 设置为守护进程
            with clear_mpi_env_vars():  # 使用清除MPI环境变量的上下文管理器
                p.start()  # 启动进程
        for remote in self.work_remotes:  # 遍历工作端远程连接
            remote.close()  # 关闭工作端连接

        self.remotes[0].send(('get_spaces', None))  # 向第一个远程连接发送获取空间信息的命令
        observation_space, share_observation_space, action_space = self.remotes[0].recv().x  # 接收观测空间、共享观测空间和动作空间信息
        ShareVecEnv.__init__(self, nenvs, observation_space, share_observation_space, action_space)  # 调用ShareVecEnv初始化方法

        self.remotes[0].send(('get_num_agents', None))  # 向第一个远程连接发送获取智能体数量的命令
        self.num_agents = self.remotes[0].recv().x  # 接收智能体数量信息

    def step_wait(self):  # 实现step_wait方法
        self._assert_not_closed()  # 断言环境未关闭
        results = [remote.recv() for remote in self.remotes]  # 从所有远程连接接收结果
        results = self._flatten_series(results)  # [[tuple] * in_series] * nremotes => [tuple] * nenvs  # 扁平化串行结果
        self.waiting = False  # 设置等待标志为False
        obs, share_obs, rewards, dones, infos = zip(*results)  # 解包结果，包括共享观测值
        return self._flatten(obs), self._flatten(share_obs), self._flatten(rewards), self._flatten(dones), np.array(infos)  # 返回扁平化后的结果

    def reset(self):  # 实现reset方法
        self._assert_not_closed()  # 断言环境未关闭
        for remote in self.remotes:  # 遍历所有远程连接
            remote.send(('reset', None))  # 发送重置命令
        results = [remote.recv() for remote in self.remotes]  # 从所有远程连接接收重置后的观测值
        results = self._flatten_series(results)  # 扁平化串行结果
        obs, share_obs = zip(*results)  # 解包结果，包括共享观测值
        return self._flatten(obs), self._flatten(share_obs)  # 返回扁平化后的观测值和共享观测值
