import torch  # 导入PyTorch库，用于张量计算和神经网络操作
import numpy as np  # 导入NumPy库，用于数值计算和数组操作
from typing import Union, List  # 导入Union和List类型，用于类型注解
from abc import ABC, abstractmethod  # 导入ABC和abstractmethod，用于定义抽象基类
from .utils import get_shape_from_space  # 从utils模块导入get_shape_from_space函数，用于获取观测和动作空间的形状


class Buffer(ABC):  # 定义Buffer抽象基类，继承自ABC

    def __init__(self):  # 初始化方法
        pass  # 空实现

    @abstractmethod  # 抽象方法装饰器
    def insert(self, **kwargs):  # 定义抽象方法insert，用于插入数据
        pass  # 空实现

    @abstractmethod  # 抽象方法装饰器
    def after_update(self):  # 定义抽象方法after_update，用于更新后的操作
        pass  # 空实现

    @abstractmethod  # 抽象方法装饰器
    def clear(self):  # 定义抽象方法clear，用于清空缓冲区
        pass  # 空实现


class ReplayBuffer(Buffer):  # 定义ReplayBuffer类，继承自Buffer抽象基类

    @staticmethod  # 静态方法装饰器
    def _flatten(T: int, N: int, x: np.ndarray):  # 定义静态方法_flatten，用于将多维数组展平
        return x.reshape(T * N, *x.shape[2:])  # 将数组重塑为(T*N, ...)形状并返回

    @staticmethod  # 静态方法装饰器
    def _cast(x: np.ndarray):  # 定义静态方法_cast，用于转换数组维度顺序
        return x.transpose(1, 2, 0, *range(3, x.ndim)).reshape(-1, *x.shape[3:])  # 转置数组维度并重塑后返回

    def __init__(self, args, num_agents, obs_space, act_space):  # 初始化方法，接收参数配置、智能体数量、观测空间和动作空间
        # buffer config  # 缓冲区配置参数
        self.buffer_size = args.buffer_size  # 设置缓冲区大小
        self.n_rollout_threads = args.n_rollout_threads  # 设置rollout线程数
        self.num_agents = num_agents  # 设置智能体数量
        self.gamma = args.gamma  # 设置折扣因子
        self.use_proper_time_limits = args.use_proper_time_limits  # 设置是否使用适当的时间限制
        self.use_gae = args.use_gae  # 设置是否使用广义优势估计(GAE)
        self.gae_lambda = args.gae_lambda  # 设置GAE的lambda参数
        # rnn config  # RNN配置参数
        self.recurrent_hidden_size = args.recurrent_hidden_size  # 设置RNN隐藏层大小
        self.recurrent_hidden_layers = args.recurrent_hidden_layers  # 设置RNN隐藏层数量

        obs_shape = get_shape_from_space(obs_space)  # 获取观测空间的形状
        act_shape = get_shape_from_space(act_space)  # 获取动作空间的形状

        # (o_0, a_0, r_0, d_1, o_1, ... , d_T, o_T)  # 数据存储格式说明
        self.obs = np.zeros((self.buffer_size + 1, self.n_rollout_threads, self.num_agents, *obs_shape), dtype=np.float32)  # 初始化观测数据存储数组
        self.actions = np.zeros((self.buffer_size, self.n_rollout_threads, self.num_agents, *act_shape), dtype=np.float32)  # 初始化动作数据存储数组
        self.rewards = np.zeros((self.buffer_size, self.n_rollout_threads, self.num_agents, 1), dtype=np.float32)  # 初始化奖励数据存储数组
        # NOTE: masks[t] = 1 - dones[t-1], which represents whether obs[t] is a terminal state  # 掩码说明：mask[t] = 1 - done[t-1]，表示obs[t]是否为终止状态
        self.masks = np.ones((self.buffer_size + 1, self.n_rollout_threads, self.num_agents, 1), dtype=np.float32)  # 初始化掩码数据存储数组
        # NOTE: bad_masks[t] = 'bad_transition' in info[t-1], which indicates whether obs[t] a true terminal state or time limit end state  # 坏掩码说明：bad_masks[t] = info[t-1]中的'bad_transition'，表示obs[t]是真正终止状态还是时间限制结束状态
        self.bad_masks = np.ones((self.buffer_size + 1, self.n_rollout_threads, self.num_agents, 1), dtype=np.float32)  # 初始化坏掩码数据存储数组

        # pi(a)  # 动作概率说明
        self.action_log_probs = np.zeros((self.buffer_size, self.n_rollout_threads, self.num_agents, 1), dtype=np.float32)  # 初始化动作对数概率存储数组
        # V(o), R(o) while advantage = returns - value_preds  # 价值函数和回报说明，优势函数 = 回报 - 价值预测
        self.value_preds = np.zeros((self.buffer_size + 1, self.n_rollout_threads, self.num_agents, 1), dtype=np.float32)  # 初始化价值预测存储数组
        self.returns = np.zeros((self.buffer_size + 1, self.n_rollout_threads, self.num_agents, 1), dtype=np.float32)  # 初始化回报存储数组
        # rnn  # RNN状态说明
        self.rnn_states_actor = np.zeros((self.buffer_size + 1, self.n_rollout_threads, self.num_agents,
                                          self.recurrent_hidden_layers, self.recurrent_hidden_size), dtype=np.float32)  # 初始化演员网络RNN状态存储数组
        self.rnn_states_critic = np.zeros_like(self.rnn_states_actor)  # 初始化评论家网络RNN状态存储数组，形状与演员网络相同

        self.step = 0  # 初始化当前步数为0

    @property  # 属性装饰器
    def advantages(self) -> np.ndarray:  # 定义优势函数属性，返回类型为np.ndarray
        advantages = self.returns[:-1] - self.value_preds[:-1]  # type: np.ndarray  # 计算优势函数值：回报-价值预测
        return (advantages - advantages.mean()) / (advantages.std() + 1e-5)  # 对优势函数进行标准化处理并返回

    def insert(self,
               obs: np.ndarray,  # 观测数据
               actions: np.ndarray,  # 动作数据
               rewards: np.ndarray,  # 奖励数据
               masks: np.ndarray,  # 掩码数据
               action_log_probs: np.ndarray,  # 动作对数概率
               value_preds: np.ndarray,  # 价值预测
               rnn_states_actor: np.ndarray,  # 演员网络RNN状态
               rnn_states_critic: np.ndarray,  # 评论家网络RNN状态
               bad_masks: Union[np.ndarray, None] = None,  # 坏掩码数据，可选
               **kwargs):  # 其他关键字参数
        """Insert numpy data.
        Args:
            obs:                o_{t+1}  # 观测数据，表示t+1时刻的观测
            actions:            a_{t}  # 动作数据，表示t时刻的动作
            rewards:            r_{t}  # 奖励数据，表示t时刻的奖励
            masks:              mask[t+1] = 1 - done_{t}  # 掩码数据，mask[t+1] = 1 - done[t]
            action_log_probs:   log_prob(a_{t})  # 动作对数概率，表示t时刻动作的对数概率
            value_preds:        value(o_{t})  # 价值预测，表示t时刻观测的价值
            rnn_states_actor:   ha_{t+1}  # 演员网络RNN状态，表示t+1时刻的演员网络隐藏状态
            rnn_states_critic:  hc_{t+1}  # 评论家网络RNN状态，表示t+1时刻的评论家网络隐藏状态
        """
        self.obs[self.step + 1] = obs.copy()  # 将观测数据复制到obs数组的第step+1位置
        self.actions[self.step] = actions.copy()  # 将动作数据复制到actions数组的第step位置
        self.rewards[self.step] = rewards.copy()  # 将奖励数据复制到rewards数组的第step位置
        self.masks[self.step + 1] = masks.copy()  # 将掩码数据复制到masks数组的第step+1位置
        self.action_log_probs[self.step] = action_log_probs.copy()  # 将动作对数概率复制到action_log_probs数组的第step位置
        self.value_preds[self.step] = value_preds.copy()  # 将价值预测复制到value_preds数组的第step位置
        self.rnn_states_actor[self.step + 1] = rnn_states_actor.copy()  # 将演员网络RNN状态复制到rnn_states_actor数组的第step+1位置
        self.rnn_states_critic[self.step + 1] = rnn_states_critic.copy()  # 将评论家网络RNN状态复制到rnn_states_critic数组的第step+1位置
        if bad_masks is not None:  # 如果提供了坏掩码数据
            self.bad_masks[self.step + 1] = bad_masks.copy()  # 将坏掩码数据复制到bad_masks数组的第step+1位置

        self.step = (self.step + 1) % self.buffer_size  # 更新步数，使用模运算确保不超过缓冲区大小

    def after_update(self):  # 定义更新后操作方法
        """Copy last timestep data to first index. Called after update to model."""  # 文档字符串：将最后时间步的数据复制到第一个索引，模型更新后调用
        self.obs[0] = self.obs[-1].copy()  # 将最后一个观测数据复制到第一个位置
        self.masks[0] = self.masks[-1].copy()  # 将最后一个掩码数据复制到第一个位置
        self.bad_masks[0] = self.bad_masks[-1].copy()  # 将最后一个坏掩码数据复制到第一个位置
        self.rnn_states_actor[0] = self.rnn_states_actor[-1].copy()  # 将最后一个演员网络RNN状态复制到第一个位置
        self.rnn_states_critic[0] = self.rnn_states_critic[-1].copy()  # 将最后一个评论家网络RNN状态复制到第一个位置

    def clear(self):  # 定义清空缓冲区方法
        self.step = 0  # 将步数重置为0
        self.obs = np.zeros_like(self.obs, dtype=np.float32)  # 将观测数据数组重置为零数组
        self.actions = np.zeros_like(self.actions, dtype=np.float32)  # 将动作数据数组重置为零数组
        self.rewards = np.zeros_like(self.rewards, dtype=np.float32)  # 将奖励数据数组重置为零数组
        self.masks = np.ones_like(self.masks, dtype=np.float32)  # 将掩码数据数组重置为全1数组
        self.bad_masks = np.ones_like(self.bad_masks, dtype=np.float32)  # 将坏掩码数据数组重置为全1数组
        self.action_log_probs = np.zeros_like(self.action_log_probs, dtype=np.float32)  # 将动作对数概率数组重置为零数组
        self.value_preds = np.zeros_like(self.value_preds, dtype=np.float32)  # 将价值预测数组重置为零数组
        self.returns = np.zeros_like(self.returns, dtype=np.float32)  # 将回报数组重置为零数组
        self.rnn_states_actor = np.zeros_like(self.rnn_states_critic)  # 将演员网络RNN状态数组重置为零数组
        self.rnn_states_critic = np.zeros_like(self.rnn_states_actor)  # 将评论家网络RNN状态数组重置为零数组

    def compute_returns(self, next_value: np.ndarray):  # 定义计算回报方法，接收下一个价值作为参数
        """
        Compute returns either as discounted sum of rewards, or using GAE.

        Args:
            next_value(np.ndarray): value predictions for the step after the last episode step.  # 下一个价值：最后一个episode步骤之后步骤的价值预测
        """
        if self.use_proper_time_limits:  # 如果使用适当的时间限制
            if self.use_gae:  # 如果使用广义优势估计(GAE)
                self.value_preds[-1] = next_value  # 将下一个价值赋值给价值预测数组的最后一个元素
                gae = 0  # 初始化GAE值为0
                for step in reversed(range(self.rewards.shape[0])):  # 反向遍历奖励数组的所有步骤
                    td_delta = self.rewards[step] + self.gamma * self.value_preds[step + 1] * self.masks[step + 1] - self.value_preds[step]  # 计算TD误差
                    gae = td_delta + self.gamma * self.gae_lambda * self.masks[step + 1] * gae  # 更新GAE值
                    gae = gae * self.bad_masks[step + 1]  # 应用坏掩码调整GAE值
                    self.returns[step] = gae + self.value_preds[step]  # 计算并存储回报值
            else:  # 如果不使用GAE
                self.returns[-1] = next_value  # 将下一个价值赋值给回报数组的最后一个元素
                for step in reversed(range(self.rewards.shape[0])):  # 反向遍历奖励数组的所有步骤
                    self.returns[step] = (self.returns[step + 1] * self.gamma * self.masks[step + 1] + self.rewards[step]) \
                        * self.bad_masks[step + 1] + (1 - self.bad_masks[step + 1]) * self.value_preds[step]  # 计算并存储回报值
        else:  # 如果不使用适当的时间限制
            if self.use_gae:  # 如果使用广义优势估计(GAE)
                self.value_preds[-1] = next_value  # 将下一个价值赋值给价值预测数组的最后一个元素
                gae = 0  # 初始化GAE值为0
                for step in reversed(range(self.rewards.shape[0])):  # 反向遍历奖励数组的所有步骤
                    td_delta = self.rewards[step] + self.gamma * self.value_preds[step + 1] * self.masks[step + 1] - self.value_preds[step]  # 计算TD误差
                    gae = td_delta + self.gamma * self.gae_lambda * self.masks[step + 1] * gae  # 更新GAE值
                    self.returns[step] = gae + self.value_preds[step]  # 计算并存储回报值
            else:  # 如果不使用GAE
                self.returns[-1] = next_value  # 将下一个价值赋值给回报数组的最后一个元素
                for step in reversed(range(self.rewards.shape[0])):  # 反向遍历奖励数组的所有步骤
                    self.returns[step] = self.returns[step + 1] * self.gamma * self.masks[step + 1] + self.rewards[step]  # 计算并存储回报值

    @staticmethod  # 静态方法装饰器
    def recurrent_generator(buffer: Union[Buffer, List[Buffer]], num_mini_batch: int, data_chunk_length: int):  # 定义静态方法recurrent_generator，用于生成RNN训练数据
        """
        A recurrent generator that yields training data for chunked RNN training arranged in mini batches.
        This generator shuffles the data by sequences.

        Args:
            buffers (Buffer or List[Buffer])  # 缓冲区：单个Buffer或Buffer列表
            num_mini_batch (int): number of minibatches to split the batch into.  # 小批次数量：将批次分割成的小批次数量
            data_chunk_length (int): length of sequence chunks with which to train RNN.  # 数据块长度：用于训练RNN的序列块长度

        Returns:
            (obs_batch, actions_batch, masks_batch, old_action_log_probs_batch, advantages_batch, \
                returns_batch, value_preds_batch, rnn_states_actor_batch, rnn_states_critic_batch)  # 返回观测批次、动作批次、掩码批次、旧动作对数概率批次、优势批次、回报批次、价值预测批次、演员网络RNN状态批次、评论家网络RNN状态批次
        """
        buffer = [buffer] if isinstance(buffer, ReplayBuffer) else buffer  # type: List[ReplayBuffer]  # 如果buffer是单个ReplayBuffer实例，则将其包装成列表
        n_rollout_threads = buffer[0].n_rollout_threads  # 获取rollout线程数
        buffer_size = buffer[0].buffer_size  # 获取缓冲区大小
        num_agents = buffer[0].num_agents  # 获取智能体数量
        assert all([b.n_rollout_threads == n_rollout_threads for b in buffer]) \
            and all([b.buffer_size == buffer_size for b in buffer]) \
            and all([b.num_agents == num_agents for b in buffer]) \
            and all([isinstance(b, ReplayBuffer) for b in buffer]), \
            "Input buffers must has the same type and shape"  # 断言所有缓冲区具有相同的类型和形状
        buffer_size = buffer_size * len(buffer)  # 计算总的缓冲区大小

        assert n_rollout_threads * buffer_size >= data_chunk_length, (
            "PPO requires the number of processes ({}) * buffer size ({}) * num_agents ({})"
            "to be greater than or equal to the number of "
            "data chunk length ({}).".format(n_rollout_threads, buffer_size, num_agents, data_chunk_length))  # 断言进程数*缓冲区大小*智能体数量>=数据块长度

        # Transpose and reshape parallel data into sequential data  # 转置和重塑并行数据为序列数据
        obs = np.vstack([ReplayBuffer._cast(buf.obs[:-1]) for buf in buffer])  # 将所有缓冲区的观测数据转置并垂直堆叠
        actions = np.vstack([ReplayBuffer._cast(buf.actions) for buf in buffer])  # 将所有缓冲区的动作数据转置并垂直堆叠
        masks = np.vstack([ReplayBuffer._cast(buf.masks[:-1]) for buf in buffer])  # 将所有缓冲区的掩码数据转置并垂直堆叠
        old_action_log_probs = np.vstack([ReplayBuffer._cast(buf.action_log_probs) for buf in buffer])  # 将所有缓冲区的旧动作对数概率转置并垂直堆叠
        advantages = np.vstack([ReplayBuffer._cast(buf.advantages) for buf in buffer])  # 将所有缓冲区的优势数据转置并垂直堆叠
        returns = np.vstack([ReplayBuffer._cast(buf.returns[:-1]) for buf in buffer])  # 将所有缓冲区的回报数据转置并垂直堆叠
        value_preds = np.vstack([ReplayBuffer._cast(buf.value_preds[:-1]) for buf in buffer])  # 将所有缓冲区的价值预测数据转置并垂直堆叠
        rnn_states_actor = np.vstack([ReplayBuffer._cast(buf.rnn_states_actor[:-1]) for buf in buffer])  # 将所有缓冲区的演员网络RNN状态转置并垂直堆叠
        rnn_states_critic = np.vstack([ReplayBuffer._cast(buf.rnn_states_critic[:-1]) for buf in buffer])  # 将所有缓冲区的评论家网络RNN状态转置并垂直堆叠

        # Get mini-batch size and shuffle chunk data  # 获取小批次大小并打乱数据块
        data_chunks = n_rollout_threads * buffer_size // data_chunk_length  # 计算数据块数量
        mini_batch_size = data_chunks // num_mini_batch  # 计算小批次大小
        rand = torch.randperm(data_chunks).numpy()  # 生成随机排列的索引
        sampler = [rand[i * mini_batch_size:(i + 1) * mini_batch_size] for i in range(num_mini_batch)]  # 创建采样器，将数据块分配到各个小批次

        for indices in sampler:  # 遍历每个采样器中的索引
            obs_batch = []  # 初始化观测批次列表
            actions_batch = []  # 初始化动作批次列表
            masks_batch = []  # 初始化掩码批次列表
            old_action_log_probs_batch = []  # 初始化旧动作对数概率批次列表
            advantages_batch = []  # 初始化优势批次列表
            returns_batch = []  # 初始化回报批次列表
            value_preds_batch = []  # 初始化价值预测批次列表
            rnn_states_actor_batch = []  # 初始化演员网络RNN状态批次列表
            rnn_states_critic_batch = []  # 初始化评论家网络RNN状态批次列表

            for index in indices:  # 遍历当前批次中的索引

                ind = index * data_chunk_length  # 计算数据块的起始索引
                # size [T+1, N, Dim] => [T, N, Dim] => [N, T, Dim] => [N * T, Dim] => [L, Dim]  # 尺寸变换说明
                obs_batch.append(obs[ind:ind + data_chunk_length])  # 将观测数据块添加到观测批次列表
                actions_batch.append(actions[ind:ind + data_chunk_length])  # 将动作数据块添加到动作批次列表
                masks_batch.append(masks[ind:ind + data_chunk_length])  # 将掩码数据块添加到掩码批次列表
                old_action_log_probs_batch.append(old_action_log_probs[ind:ind + data_chunk_length])  # 将旧动作对数概率数据块添加到批次列表
                advantages_batch.append(advantages[ind:ind + data_chunk_length])  # 将优势数据块添加到优势批次列表
                returns_batch.append(returns[ind:ind + data_chunk_length])  # 将回报数据块添加到回报批次列表
                value_preds_batch.append(value_preds[ind:ind + data_chunk_length])  # 将价值预测数据块添加到价值预测批次列表
                # size [T+1, N, Dim] => [T, N, Dim] => [N, T, Dim] => [N * T, Dim] => [1, Dim]  # 尺寸变换说明
                rnn_states_actor_batch.append(rnn_states_actor[ind])  # 将演员网络RNN状态添加到批次列表
                rnn_states_critic_batch.append(rnn_states_critic[ind])  # 将评论家网络RNN状态添加到批次列表

            L, N = data_chunk_length, mini_batch_size  # 获取数据块长度和小批次大小

            # These are all from_numpys of size (L, N, Dim)  # 这些都是尺寸为(L, N, Dim)的numpy数组
            obs_batch = np.stack(obs_batch, axis=1)  # 将观测批次沿axis=1堆叠
            actions_batch = np.stack(actions_batch, axis=1)  # 将动作批次沿axis=1堆叠
            masks_batch = np.stack(masks_batch, axis=1)  # 将掩码批次沿axis=1堆叠
            old_action_log_probs_batch = np.stack(old_action_log_probs_batch, axis=1)  # 将旧动作对数概率批次沿axis=1堆叠
            advantages_batch = np.stack(advantages_batch, axis=1)  # 将优势批次沿axis=1堆叠
            returns_batch = np.stack(returns_batch, axis=1)  # 将回报批次沿axis=1堆叠
            value_preds_batch = np.stack(value_preds_batch, axis=1)  # 将价值预测批次沿axis=1堆叠

            # States is just a (N, -1) from_numpy  # 状态只是一个(N, -1)的numpy数组
            rnn_states_actor_batch = np.stack(rnn_states_actor_batch).reshape(N, *buffer[0].rnn_states_actor.shape[3:])  # 将演员网络RNN状态批次堆叠并重塑
            rnn_states_critic_batch = np.stack(rnn_states_critic_batch).reshape(N, *buffer[0].rnn_states_critic.shape[3:])  # 将评论家网络RNN状态批次堆叠并重塑

            # Flatten the (L, N, ...) from_numpys to (L * N, ...)  # 将(L, N, ...)的numpy数组展平为(L * N, ...)
            obs_batch = ReplayBuffer._flatten(L, N, obs_batch)  # 展平观测批次
            actions_batch = ReplayBuffer._flatten(L, N, actions_batch)  # 展平动作批次
            masks_batch = ReplayBuffer._flatten(L, N, masks_batch)  # 展平掩码批次
            old_action_log_probs_batch = ReplayBuffer._flatten(L, N, old_action_log_probs_batch)  # 展平旧动作对数概率批次
            advantages_batch = ReplayBuffer._flatten(L, N, advantages_batch)  # 展平优势批次
            returns_batch = ReplayBuffer._flatten(L, N, returns_batch)  # 展平回报批次
            value_preds_batch = ReplayBuffer._flatten(L, N, value_preds_batch)  # 展平价值预测批次

            yield obs_batch, actions_batch, masks_batch, old_action_log_probs_batch, advantages_batch, \
                returns_batch, value_preds_batch, rnn_states_actor_batch, rnn_states_critic_batch  # 产出一个批次的训练数据


class SharedReplayBuffer(ReplayBuffer):  # 定义SharedReplayBuffer类，继承自ReplayBuffer类

    def __init__(self, args, num_agents, obs_space, share_obs_space, act_space):  # 初始化方法，接收参数配置、智能体数量、观测空间、共享观测空间和动作空间
        # env config  # 环境配置参数
        self.num_agents = num_agents  # 设置智能体数量
        self.n_rollout_threads = args.n_rollout_threads  # 设置rollout线程数
        # buffer config  # 缓冲区配置参数
        self.gamma = args.gamma  # 设置折扣因子
        self.buffer_size = args.buffer_size  # 设置缓冲区大小
        self.use_proper_time_limits = args.use_proper_time_limits  # 设置是否使用适当的时间限制
        self.use_gae = args.use_gae  # 设置是否使用广义优势估计(GAE)
        self.gae_lambda = args.gae_lambda  # 设置GAE的lambda参数
        # rnn config  # RNN配置参数
        self.recurrent_hidden_size = args.recurrent_hidden_size  # 设置RNN隐藏层大小
        self.recurrent_hidden_layers = args.recurrent_hidden_layers  # 设置RNN隐藏层数量

        obs_shape = get_shape_from_space(obs_space)  # 获取观测空间的形状
        share_obs_shape = get_shape_from_space(share_obs_space)  # 获取共享观测空间的形状
        act_shape = get_shape_from_space(act_space)  # 获取动作空间的形状

        # (o_0, s_0, a_0, r_0, d_0, ..., o_T, s_T)  # 数据存储格式说明
        self.obs = np.zeros((self.buffer_size + 1, self.n_rollout_threads, self.num_agents, *obs_shape), dtype=np.float32)  # 初始化观测数据存储数组
        self.share_obs = np.zeros((self.buffer_size + 1, self.n_rollout_threads, self.num_agents, *share_obs_shape), dtype=np.float32)  # 初始化共享观测数据存储数组
        self.actions = np.zeros((self.buffer_size, self.n_rollout_threads, self.num_agents, *act_shape), dtype=np.float32)  # 初始化动作数据存储数组
        self.rewards = np.zeros((self.buffer_size, self.n_rollout_threads, self.num_agents, 1), dtype=np.float32)  # 初始化奖励数据存储数组
        # NOTE: masks[t] = 1 - dones[t-1], which represents whether obs[t] is a terminal state .... same for all agents  # 掩码说明：mask[t] = 1 - done[t-1]，表示obs[t]是否为终止状态，所有智能体相同
        self.masks = np.ones((self.buffer_size + 1, self.n_rollout_threads, self.num_agents, 1), dtype=np.float32)  # 初始化掩码数据存储数组
        self.bad_masks = np.ones_like(self.masks)  # 初始化坏掩码数据存储数组，形状与掩码相同
        # NOTE: active_masks[t, :, i] represents whether agent[i] is alive in obs[t] .... differ in different agents  # 活跃掩码说明：active_masks[t, :, i]表示智能体[i]在obs[t]中是否存活，不同智能体不同
        self.active_masks = np.ones_like(self.masks)  # 初始化活跃掩码数据存储数组，形状与掩码相同
        # pi(a)  # 动作概率说明
        self.action_log_probs = np.zeros((self.buffer_size, self.n_rollout_threads, self.num_agents, *act_shape), dtype=np.float32)  # 初始化动作对数概率存储数组
        # V(o), R(o) while advantage = returns - value_preds  # 价值函数和回报说明，优势函数 = 回报 - 价值预测
        self.value_preds = np.zeros((self.buffer_size + 1, self.n_rollout_threads, self.num_agents, 1), dtype=np.float32)  # 初始化价值预测存储数组
        self.returns = np.zeros((self.buffer_size + 1, self.n_rollout_threads, self.num_agents, 1), dtype=np.float32)  # 初始化回报存储数组
        # rnn  # RNN状态说明
        self.rnn_states_actor = np.zeros((self.buffer_size + 1, self.n_rollout_threads, self.num_agents,
                                          self.recurrent_hidden_layers, self.recurrent_hidden_size), dtype=np.float32)  # 初始化演员网络RNN状态存储数组
        self.rnn_states_critic = np.zeros_like(self.rnn_states_actor)  # 初始化评论家网络RNN状态存储数组，形状与演员网络相同

        self.step = 0  # 初始化当前步数为0

    def insert(self,
               obs: np.ndarray,  # 观测数据
               share_obs: np.ndarray,  # 共享观测数据
               actions: np.ndarray,  # 动作数据
               rewards: np.ndarray,  # 奖励数据
               masks: np.ndarray,  # 掩码数据
               action_log_probs: np.ndarray,  # 动作对数概率
               value_preds: np.ndarray,  # 价值预测
               rnn_states_actor: np.ndarray,  # 演员网络RNN状态
               rnn_states_critic: np.ndarray,  # 评论家网络RNN状态
               bad_masks: Union[np.ndarray, None] = None,  # 坏掩码数据，可选
               active_masks: Union[np.ndarray, None] = None,  # 活跃掩码数据，可选
               available_actions: Union[np.ndarray, None] = None):  # 可用动作数据，可选
        """Insert numpy data.
        Args:
            obs:                o_{t+1}  # 观测数据，表示t+1时刻的观测
            share_obs:          s_{t+1}  # 共享观测数据，表示t+1时刻的共享观测
            actions:            a_{t}  # 动作数据，表示t时刻的动作
            rewards:            r_{t}  # 奖励数据，表示t时刻的奖励
            masks:              1 - done_{t}  # 掩码数据，1 - done[t]
            action_log_probs:   log_prob(a_{t})  # 动作对数概率，表示t时刻动作的对数概率
            value_preds:        value(o_{t})  # 价值预测，表示t时刻观测的价值
            rnn_states_actor:   ha_{t+1}  # 演员网络RNN状态，表示t+1时刻的演员网络隐藏状态
            rnn_states_critic:  hc_{t+1}  # 评论家网络RNN状态，表示t+1时刻的评论家网络隐藏状态
            active_masks:       1 - agent_done_{t}  # 活跃掩码数据，1 - agent_done[t]
        """
        self.share_obs[self.step + 1] = share_obs.copy()  # 将共享观测数据复制到share_obs数组的第step+1位置
        if active_masks is not None:  # 如果提供了活跃掩码数据
            self.active_masks[self.step + 1] = active_masks.copy()  # 将活跃掩码数据复制到active_masks数组的第step+1位置
        if available_actions is not None:  # 如果提供了可用动作数据
            pass  # 暂时没有处理可用动作数据
        return super().insert(obs, actions, rewards, masks, action_log_probs, value_preds, rnn_states_actor, rnn_states_critic)  # 调用父类的insert方法插入其他数据

    def after_update(self):  # 定义更新后操作方法
        self.active_masks[0] = self.active_masks[-1].copy()  # 将最后一个活跃掩码数据复制到第一个位置
        self.share_obs[0] = self.share_obs[-1].copy()  # 将最后一个共享观测数据复制到第一个位置
        return super().after_update()  # 调用父类的after_update方法

    def recurrent_generator(self, advantages: np.ndarray, num_mini_batch: int, data_chunk_length: int):  # 定义RNN数据生成器方法，接收优势函数、小批次数量和数据块长度
        """
        A recurrent generator that yields training data for chunked RNN training arranged in mini batches.
        This generator shuffles the data by sequences.

        Args:
            advantages (np.ndarray): advantage estimates.  # 优势函数估计值
            num_mini_batch (int): number of minibatches to split the batch into.  # 小批次数量：将批次分割成的小批次数量
            data_chunk_length (int): length of sequence chunks with which to train RNN.  # 数据块长度：用于训练RNN的序列块长度

        Returns:
            (obs_batch, share_obs_batch, actions_batch, masks_batch, active_masks_batch, \
                old_action_log_probs_batch, advantages_batch, returns_batch, value_preds_batch, \
                rnn_states_actor_batch, rnn_states_critic_batch)  # 返回观测批次、共享观测批次、动作批次、掩码批次、活跃掩码批次、旧动作对数概率批次、优势批次、回报批次、价值预测批次、演员网络RNN状态批次、评论家网络RNN状态批次
        """
        assert self.n_rollout_threads * self.buffer_size >= data_chunk_length, (
            "PPO requires the number of processes ({}) * buffer size ({}) "
            "to be greater than or equal to the number of data chunk length ({}).".format(
                self.n_rollout_threads, self.buffer_size, data_chunk_length))  # 断言进程数*缓冲区大小>=数据块长度

        # Transpose and reshape parallel data into sequential data  # 转置和重塑并行数据为序列数据
        obs = self._cast(self.obs[:-1])  # 将观测数据转置
        share_obs = self._cast(self.share_obs[:-1])  # 将共享观测数据转置
        actions = self._cast(self.actions)  # 将动作数据转置
        masks = self._cast(self.masks[:-1])  # 将掩码数据转置
        active_masks = self._cast(self.active_masks[:-1])  # 将活跃掩码数据转置
        old_action_log_probs = self._cast(self.action_log_probs)  # 将旧动作对数概率转置
        advantages = self._cast(advantages)  # 将优势函数转置
        returns = self._cast(self.returns[:-1])  # 将回报数据转置
        value_preds = self._cast(self.value_preds[:-1])  # 将价值预测数据转置
        rnn_states_actor = self._cast(self.rnn_states_actor[:-1])  # 将演员网络RNN状态转置
        rnn_states_critic = self._cast(self.rnn_states_critic[:-1])  # 将评论家网络RNN状态转置

        # Get mini-batch size and shuffle chunk data  # 获取小批次大小并打乱数据块
        data_chunks = self.n_rollout_threads * self.buffer_size // data_chunk_length  # 计算数据块数量
        mini_batch_size = data_chunks // num_mini_batch  # 计算小批次大小
        rand = torch.randperm(data_chunks).numpy()  # 生成随机排列的索引
        sampler = [rand[i * mini_batch_size:(i + 1) * mini_batch_size] for i in range(num_mini_batch)]  # 创建采样器，将数据块分配到各个小批次

        for indices in sampler:  # 遍历每个采样器中的索引
            obs_batch = []  # 初始化观测批次列表
            share_obs_batch = []  # 初始化共享观测批次列表
            actions_batch = []  # 初始化动作批次列表
            masks_batch = []  # 初始化掩码批次列表
            active_masks_batch = []  # 初始化活跃掩码批次列表
            old_action_log_probs_batch = []  # 初始化旧动作对数概率批次列表
            advantages_batch = []  # 初始化优势批次列表
            returns_batch = []  # 初始化回报批次列表
            value_preds_batch = []  # 初始化价值预测批次列表
            rnn_states_actor_batch = []  # 初始化演员网络RNN状态批次列表
            rnn_states_critic_batch = []  # 初始化评论家网络RNN状态批次列表

            for index in indices:  # 遍历当前批次中的索引

                ind = index * data_chunk_length  # 计算数据块的起始索引
                # size [T+1, N, M, Dim] => [T, N, M, Dim] => [N, M, T, Dim] => [N * M * T, Dim] => [L, Dim]  # 尺寸变换说明
                obs_batch.append(obs[ind:ind + data_chunk_length])  # 将观测数据块添加到观测批次列表
                share_obs_batch.append(share_obs[ind:ind + data_chunk_length])  # 将共享观测数据块添加到共享观测批次列表
                actions_batch.append(actions[ind:ind + data_chunk_length])  # 将动作数据块添加到动作批次列表
                masks_batch.append(masks[ind:ind + data_chunk_length])  # 将掩码数据块添加到掩码批次列表
                active_masks_batch.append(active_masks[ind:ind + data_chunk_length])  # 将活跃掩码数据块添加到活跃掩码批次列表
                old_action_log_probs_batch.append(old_action_log_probs[ind:ind + data_chunk_length])  # 将旧动作对数概率数据块添加到批次列表
                advantages_batch.append(advantages[ind:ind + data_chunk_length])  # 将优势数据块添加到优势批次列表
                returns_batch.append(returns[ind:ind + data_chunk_length])  # 将回报数据块添加到回报批次列表
                value_preds_batch.append(value_preds[ind:ind + data_chunk_length])  # 将价值预测数据块添加到价值预测批次列表
                # size [T+1, N, M, Dim] => [T, N, M, Dim] => [N, M, T, Dim] => [N * M * T, Dim] => [1, Dim]  # 尺寸变换说明
                rnn_states_actor_batch.append(rnn_states_actor[ind])  # 将演员网络RNN状态添加到批次列表
                rnn_states_critic_batch.append(rnn_states_critic[ind])  # 将评论家网络RNN状态添加到批次列表

            L, N = data_chunk_length, mini_batch_size  # 获取数据块长度和小批次大小

            # These are all from_numpys of size (L, N, Dim)  # 这些都是尺寸为(L, N, Dim)的numpy数组
            obs_batch = np.stack(obs_batch, axis=1)  # 将观测批次沿axis=1堆叠
            share_obs_batch = np.stack(share_obs_batch, axis=1)  # 将共享观测批次沿axis=1堆叠
            actions_batch = np.stack(actions_batch, axis=1)  # 将动作批次沿axis=1堆叠
            masks_batch = np.stack(masks_batch, axis=1)  # 将掩码批次沿axis=1堆叠
            active_masks_batch = np.stack(active_masks_batch, axis=1)  # 将活跃掩码批次沿axis=1堆叠
            old_action_log_probs_batch = np.stack(old_action_log_probs_batch, axis=1)  # 将旧动作对数概率批次沿axis=1堆叠
            advantages_batch = np.stack(advantages_batch, axis=1)  # 将优势批次沿axis=1堆叠
            returns_batch = np.stack(returns_batch, axis=1)  # 将回报批次沿axis=1堆叠
            value_preds_batch = np.stack(value_preds_batch, axis=1)  # 将价值预测批次沿axis=1堆叠

            # States is just a (N, -1) from_numpy  # 状态只是一个(N, -1)的numpy数组
            rnn_states_actor_batch = np.stack(rnn_states_actor_batch).reshape(N, *self.rnn_states_actor.shape[3:])  # 将演员网络RNN状态批次堆叠并重塑
            rnn_states_critic_batch = np.stack(rnn_states_critic_batch).reshape(N, *self.rnn_states_critic.shape[3:])  # 将评论家网络RNN状态批次堆叠并重塑

            # Flatten the (L, N, ...) from_numpys to (L * N, ...)  # 将(L, N, ...)的numpy数组展平为(L * N, ...)
            obs_batch = self._flatten(L, N, obs_batch)  # 展平观测批次
            share_obs_batch = self._flatten(L, N, share_obs_batch)  # 展平共享观测批次
            actions_batch = self._flatten(L, N, actions_batch)  # 展平动作批次
            masks_batch = self._flatten(L, N, masks_batch)  # 展平掩码批次
            active_masks_batch = self._flatten(L, N, active_masks_batch)  # 展平活跃掩码批次
            old_action_log_probs_batch = self._flatten(L, N, old_action_log_probs_batch)  # 展平旧动作对数概率批次
            advantages_batch = self._flatten(L, N, advantages_batch)  # 展平优势批次
            returns_batch = self._flatten(L, N, returns_batch)  # 展平回报批次
            value_preds_batch = self._flatten(L, N, value_preds_batch)  # 展平价值预测批次

            yield obs_batch, share_obs_batch, actions_batch, masks_batch, active_masks_batch, \
                old_action_log_probs_batch, advantages_batch, returns_batch, value_preds_batch, \
                rnn_states_actor_batch, rnn_states_critic_batch  # 产出一个批次的训练数据
