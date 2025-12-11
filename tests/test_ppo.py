"""
# @Author: ywwsnowboy@outlook.com
# @Date: 2025-10-20 18:51:49
# @LastEditors: ywwsnowboy@outlook.com
# @LastEditTime: 2025-10-20 21:10:47
# @FilePath: /CloseAirCombat/tests/test_ppo.py
# @Description: 
# @Input: 
# @Output: 
# @
# @Copyright (c) 2025 by ywwsnowboy@outlook.com, All Rights Reserved. 
"""
import os  # 导入操作系统接口模块
import sys  # 导入系统特定的参数和函数模块
from itertools import product  # 导入用于生成笛卡尔积的函数

import gymnasium as gym  # 导入gymnasium强化学习环境库
import numpy as np  # 导入numpy数值计算库
import pytest  # 导入pytest测试框架
import torch  # 导入PyTorch深度学习框架

sys.path.append(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))  # 将项目根目录添加到Python路径中

from config import get_config  # 从config模块导入配置获取函数
from algorithms.ppo.ppo_actor import PPOActor  # 从PPO算法模块导入Actor网络
from algorithms.ppo.ppo_critic import PPOCritic  # 从PPO算法模块导入Critic网络
from algorithms.utils.buffer import ReplayBuffer  # 从工具模块导入经验回放缓冲区
from algorithms.ppo.ppo_policy import PPOPolicy  # 从PPO算法模块导入策略类
from algorithms.ppo.ppo_trainer import PPOTrainer  # 从PPO算法模块导入训练器


class TestPPO:  # 定义PPO测试类

    @pytest.mark.parametrize("obs_space, act_space, batch_size", list(product(  # 使用参数化测试装饰器
        [       # obs_space  # 观测空间参数
            gym.spaces.Box(low=-1, high=1, shape=(18,))  # 定义连续观测空间，范围-1到1，形状为18维
        ], [    # act_space  # 动作空间参数
            gym.spaces.Discrete(5),  # 离散动作空间，5个动作选项
            gym.spaces.MultiDiscrete([41, 41, 41, 30]),  # 多维离散动作空间
            gym.spaces.MultiBinary(4),  # 多维二进制动作空间
            gym.spaces.Box(low=-1, high=1, shape=(4,)),  # 连续动作空间，范围-1到1，4维
        ], [    # batch_size  # 批次大小参数
            1, 5  # 测试批次大小为1和5
        ])))
    def test_ppo_actor(self, obs_space, act_space, batch_size):  # 定义测试PPO Actor的方法
        actor = PPOActor(get_config().parse_args(args=''), obs_space, act_space, device=torch.device("cpu"))  # 创建PPO Actor实例

        obs = np.array([obs_space.sample() for _ in range(batch_size)])  # 采样观测数据
        masks = np.ones((batch_size, 1))  # 创建掩码，全为1
        init_rnn_states = np.zeros((batch_size, actor.recurrent_hidden_layers, actor.recurrent_hidden_size))  # 初始化RNN状态

        actions, action_log_probs, rnn_states = actor(obs, init_rnn_states, masks)  # 执行Actor前向传播
        assert actions.shape[0] == batch_size  # 验证动作形状
        assert action_log_probs.shape == (batch_size, 1)  # 验证动作对数概率形状
        assert rnn_states.shape == init_rnn_states.shape  # 验证RNN状态形状

        pre_actions = np.array([act_space.sample() for _ in range(batch_size)])  # 采样预先动作
        if pre_actions.ndim < 2:  # 如果动作维度小于2
            pre_actions = np.expand_dims(pre_actions, axis=1)  # 扩展动作维度
        action_log_probs, dist_entropy = actor.evaluate_actions(obs, init_rnn_states, pre_actions, masks)  # 评估动作
        assert action_log_probs.shape == (batch_size, 1)  # 验证动作对数概率形状
        assert dist_entropy.shape == (batch_size, 1)  # 验证分布熵形状

    @pytest.mark.parametrize("obs_space, batch_size", list(product(  # 使用参数化测试装饰器
        [       # obs_space  # 观测空间参数
            gym.spaces.Box(low=-1, high=1, shape=(18,))  # 定义连续观测空间，范围-1到1，形状为18维
        ], [    # batch_size  # 批次大小参数
            1, 5  # 测试批次大小为1和5
        ])))
    def test_ppo_critic(self, obs_space, batch_size):  # 定义测试PPO Critic的方法
        critic = PPOCritic(get_config().parse_args(args=''), obs_space, device=torch.device("cpu"))  # 创建PPO Critic实例

        obs = np.array([obs_space.sample() for _ in range(batch_size)])  # 采样观测数据
        masks = np.ones((batch_size, 1))  # 创建掩码，全为1
        init_rnn_states = np.zeros((batch_size, critic.recurrent_hidden_layers, critic.recurrent_hidden_size))  # 初始化RNN状态

        value, rnn_states = critic(obs, init_rnn_states, masks)  # 执行Critic前向传播
        assert value.shape[0] == batch_size  # 验证价值形状
        assert rnn_states.shape == init_rnn_states.shape  # 验证RNN状态形状

    @pytest.mark.parametrize("num_agents, obs_space, act_space, num_mini_batch, data_chunk_length", list(product(  # 使用参数化测试装饰器
        [       # num_agents  # 智能体数量参数
            1, 2  # 测试1个和2个智能体
        ], [    # obs_space  # 观测空间参数
            gym.spaces.Box(low=-1, high=1, shape=(18,))  # 定义连续观测空间，范围-1到1，形状为18维
        ], [    # act_space  # 动作空间参数
            gym.spaces.Discrete(5),  # 离散动作空间，5个动作选项
            gym.spaces.MultiDiscrete([41, 41, 41, 30]),  # 多维离散动作空间
            gym.spaces.MultiBinary(4),  # 多维二进制动作空间
            gym.spaces.Box(low=-1, high=1, shape=(4,)),  # 连续动作空间，范围-1到1，4维
        ], [    # num_mini_batch  # 小批次数量参数
            1, 2  # 测试1个和2个小批次
        ], [    # data_chunk_length  # 数据块长度参数
            1, 2,  # 测试数据块长度为1和2
        ])))
    def test_ppo_buffer(self, num_agents, obs_space, act_space, num_mini_batch, data_chunk_length):  # 定义测试PPO缓冲区的方法
        buffer = ReplayBuffer(get_config().parse_args(args=''), num_agents, obs_space, act_space)  # 创建经验回放缓冲区实例

        obs = np.array([[obs_space.sample() for _ in range(num_agents)] for _ in range(buffer.n_rollout_threads)])  # 采样观测数据
        actions = np.array([[act_space.sample() for _ in range(num_agents)] for _ in range(buffer.n_rollout_threads)])  # 采样动作数据
        if np.array(actions).ndim < 3:  # 如果动作维度小于3
            actions = np.expand_dims(actions, axis=-1)  # 扩展动作维度
        rewards = np.random.randn(buffer.n_rollout_threads, num_agents, 1)  # 生成随机奖励数据
        masks = np.ones((buffer.n_rollout_threads, num_agents, 1))  # 创建掩码，全为1
        bad_masks = np.ones((buffer.n_rollout_threads, num_agents, 1))  # 创建坏掩码，全为1
        action_log_probs = np.random.randn(buffer.n_rollout_threads, num_agents, 1)  # 生成随机动作对数概率数据
        value_preds = np.random.randn(buffer.n_rollout_threads, num_agents, 1)  # 生成随机价值预测数据
        rnn_states_actor = np.zeros((buffer.n_rollout_threads, num_agents, buffer.recurrent_hidden_layers, buffer.recurrent_hidden_size))  # 初始化Actor RNN状态
        rnn_states_critic = np.zeros((buffer.n_rollout_threads, num_agents, buffer.recurrent_hidden_layers, buffer.recurrent_hidden_size))  # 初始化Critic RNN状态

        buffer.insert(obs, actions, rewards, masks, action_log_probs, value_preds, rnn_states_actor, rnn_states_critic, bad_masks)  # 插入数据到缓冲区

        next_value = np.random.randn(buffer.n_rollout_threads, num_agents, 1)  # 生成下一个价值数据
        buffer.compute_returns(next_value)  # 计算回报

        batch_count = 0  # 初始化批次计数器
        for data in buffer.recurrent_generator(buffer, num_mini_batch, data_chunk_length):  # 遍历循环生成器
            obs_batch, actions_batch, masks_batch, old_action_log_probs_batch, advantages_batch, \
                returns_batch, value_preds_batch, rnn_states_actor_batch, rnn_states_critic_batch = data  # 解包数据
            batch_count += 1  # 增加批次计数
        assert batch_count == num_mini_batch  # 验证批次数量

        buffer.after_update()  # 更新后处理

    @pytest.mark.parametrize("num_agents, obs_space, act_space", list(product(  # 使用参数化测试装饰器
        [       # num_agents  # 智能体数量参数
            1, 2  # 测试1个和2个智能体
        ], [    # obs_space  # 观测空间参数
            gym.spaces.Box(low=-1, high=1, shape=(18,))  # 定义连续观测空间，范围-1到1，形状为18维
        ], [    # act_space  # 动作空间参数
            gym.spaces.Discrete(5),  # 离散动作空间，5个动作选项
            gym.spaces.MultiDiscrete([41, 41, 41, 30]),  # 多维离散动作空间
            gym.spaces.MultiBinary(4),  # 多维二进制动作空间
            gym.spaces.Box(low=-1, high=1, shape=(4,)),  # 连续动作空间，范围-1到1，4维
        ])))
    def test_ppo_trainer(self, num_agents, obs_space, act_space):  # 定义测试PPO训练器的方法
        args = get_config().parse_args(args='')  # 获取配置参数
        buffer = ReplayBuffer(args, num_agents, obs_space, act_space)  # 创建经验回放缓冲区实例
        policy = PPOPolicy(args, obs_space, act_space, device=torch.device("cpu"))  # 创建PPO策略实例
        trainer = PPOTrainer(args, device=torch.device("cpu"))  # 创建PPO训练器实例
        policy.prep_training()  # 准备训练
        trainer.train(policy, buffer)  # 执行训练
