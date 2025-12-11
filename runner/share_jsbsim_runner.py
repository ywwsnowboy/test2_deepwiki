"""
# @Author: ywwsnowboy@outlook.com
# @Date: 2025-10-20 18:51:49
# @LastEditors: ywwsnowboy@outlook.com
# @LastEditTime: 2025-10-21 11:20:05
# @FilePath: /CloseAirCombat/runner/share_jsbsim_runner.py
# @Description: 
# @Input: 
# @Output: 
# @
# @Copyright (c) 2025 by ywwsnowboy@outlook.com, All Rights Reserved. 
"""
import logging  # 导入Python标准库中的logging模块，用于记录日志信息
import time  # 导入Python标准库中的time模块，用于处理时间相关的操作
from typing import List  # 从typing模块导入List类型提示，用于类型注解

import numpy as np  # 导入numpy库并简写为np，用于进行高效的数值计算
import torch  # 导入PyTorch深度学习框架，用于构建和训练神经网络

from algorithms.utils.buffer import SharedReplayBuffer  # 从自定义模块导入SharedReplayBuffer类，用于存储和管理经验回放缓冲区
from .base_runner import Runner  # 从当前包导入Runner基类，作为ShareJSBSimRunner的父类


def _t2n(x):  # 定义_t2n辅助函数，用于将PyTorch张量转换为NumPy数组
    return x.detach().cpu().numpy()  # 将张量从计算图中分离，移至CPU并转换为NumPy数组


class ShareJSBSimRunner(Runner):  # 定义ShareJSBSimRunner类，继承自Runner基类，用于JSBSim环境下的共享策略训练

    def load(self):  # 定义load方法，用于加载模型、策略和初始化环境
        self.obs_space = self.envs.observation_space  # 获取环境的观测空间
        self.share_obs_space = self.envs.share_observation_space  # 获取环境的共享观测空间
        self.act_space = self.envs.action_space  # 获取环境的动作空间
        self.num_agents = self.envs.num_agents  # 获取环境中智能体的数量
        self.use_selfplay = self.all_args.use_selfplay  # type: bool  # 获取是否使用自对弈训练的标志

        # policy & algorithm
        if self.algorithm_name == "mappo":  # 如果算法名称为mappo
            from algorithms.mappo.ppo_trainer import PPOTrainer as Trainer  # 从mappo模块导入PPOTrainer类并重命名为Trainer
            from algorithms.mappo.ppo_policy import PPOPolicy as Policy  # 从mappo模块导入PPOPolicy类并重命名为Policy
        else:
            raise NotImplementedError  # 如果不是mappo算法，则抛出NotImplementedError异常
        self.policy = Policy(self.all_args, self.obs_space, self.share_obs_space, self.act_space, device=self.device)  # 创建策略网络实例
        self.trainer = Trainer(self.all_args, device=self.device)  # 创建训练器实例

        # buffer
        if self.use_selfplay:  # 如果使用自对弈训练
            self.buffer = SharedReplayBuffer(self.all_args, self.num_agents // 2, self.obs_space, self.share_obs_space, self.act_space)  # 创建共享经验回放缓冲区，只考虑一半智能体
        else:
            self.buffer = SharedReplayBuffer(self.all_args, self.num_agents, self.obs_space, self.share_obs_space, self.act_space)  # 创建共享经验回放缓冲区，考虑所有智能体

        # [Selfplay] allocate memory for opponent policy/data in training
        if self.use_selfplay:  # 如果使用自对弈训练

            from algorithms.utils.selfplay import get_algorithm  # 从自定义模块导入get_algorithm函数
            self.selfplay_algo = get_algorithm(self.all_args.selfplay_algorithm)  # 获取自对弈算法实例

            assert self.all_args.n_choose_opponents <= self.n_rollout_threads, \
                "Number of different opponents({}) must less than or equal to number of training threads({})!" \
                .format(self.all_args.n_choose_opponents, self.n_rollout_threads)  # 断言对手数量不超过 rollout 线程数,错误信息：对手数量必须小于等于训练线程数,格式化错误信息
            self.policy_pool = {'latest': self.all_args.init_elo}  # type: dict[str, float]  # 初始化策略池，latest表示最新的策略，初始elo评分为init_elo
            self.opponent_policy = [  # 创建对手策略列表
                Policy(self.all_args, self.obs_space, self.share_obs_space, self.act_space, device=self.device)  # 为每个对手创建策略实例
                for _ in range(self.all_args.n_choose_opponents)]  # 根据对手数量创建相应数量的策略
            self.opponent_env_split = np.array_split(np.arange(self.n_rollout_threads), len(self.opponent_policy))  # 将环境线程分配给不同的对手策略
            self.opponent_obs = np.zeros_like(self.buffer.obs[0])  # 初始化对手观测数据
            self.opponent_rnn_states = np.zeros_like(self.buffer.rnn_states_actor[0])  # 初始化对手RNN状态
            self.opponent_masks = np.ones_like(self.buffer.masks[0])  # 初始化对手掩码

            if self.use_eval:  # 如果启用评估模式
                self.eval_opponent_policy = Policy(self.all_args, self.obs_space, self.share_obs_space, self.act_space, device=self.device)  # 创建评估时使用的对手策略

            logging.info("\n Load selfplay opponents: Algo {}, num_opponents {}.\n"  # 记录加载自对弈对手的信息
                         .format(self.all_args.selfplay_algorithm, self.all_args.n_choose_opponents))  # 格式化日志信息

        if self.model_dir is not None:  # 如果模型目录不为空
            self.restore()  # 调用restore方法恢复模型

    def run(self):  # 定义run方法，用于执行训练循环
        self.warmup()  # 调用warmup方法进行预热

        start = time.time()  # 记录开始时间
        self.total_num_steps = 0  # 初始化总步数计数器
        episodes = self.num_env_steps // self.buffer_size // self.n_rollout_threads  # 计算总的训练回合数

        for episode in range(episodes):  # 遍历每个训练回合

            for step in range(self.buffer_size):  # 遍历缓冲区大小内的每个步骤
                # Sample actions
                values, actions, action_log_probs, rnn_states_actor, rnn_states_critic = self.collect(step)  # 收集当前步骤的动作、价值等信息

                # Obser reward and next obs
                obs, share_obs, rewards, dones, infos = self.envs.step(actions)  # 执行动作并获取环境反馈

                data = obs, share_obs, actions, rewards, dones, action_log_probs, values, rnn_states_actor, rnn_states_critic  # 将收集到的数据打包

                # insert data into buffer
                self.insert(data)  # 将数据插入经验回放缓冲区

            # compute return and update network
            self.compute()  # 计算回报
            train_infos = self.train()  # 执行网络更新训练

            # post process
            self.total_num_steps = (episode + 1) * self.buffer_size * self.n_rollout_threads  # 更新总步数

            # save model
            if (episode % self.save_interval == 0) or (episode == episodes - 1):  # 如果达到保存间隔或最后一个回合
                self.save(episode)  # 保存模型

            # log information
            if episode % self.log_interval == 0:  # 如果达到日志记录间隔
                end = time.time()  # 记录结束时间
                logging.info("\n Scenario {} Algo {} Exp {} updates {}/{} episodes, total num timesteps {}/{}, FPS {}.\n"  # 记录训练信息日志
                             .format(self.all_args.scenario_name,  # 格式化场景名称
                                     self.algorithm_name,  # 格式化算法名称
                                     self.experiment_name,  # 格式化实验名称
                                     episode,  # 格式化当前回合数
                                     episodes,  # 格式化总回合数
                                     self.total_num_steps,  # 格式化总时间步数
                                     self.num_env_steps,  # 格式化环境总步数
                                     int(self.total_num_steps / (end - start))))  # 格式化FPS（每秒帧数）

                train_infos["average_episode_rewards"] = self.buffer.rewards.sum() / (self.buffer.masks == False).sum()  # 计算平均回合奖励
                logging.info("average episode rewards is {}".format(train_infos["average_episode_rewards"]))  # 记录平均回合奖励日志
                self.log_info(train_infos, self.total_num_steps)  # 记录训练信息

            # eval
            if episode % self.eval_interval == 0 and self.use_eval:  # 如果达到评估间隔且启用了评估
                self.eval(self.total_num_steps)  # 执行评估

    def warmup(self):  # 定义warmup方法，用于训练前的预热初始化
        # reset env
        obs, share_obs = self.envs.reset()  # 重置环境并获取初始观测
        # [Selfplay] divide ego/opponent of initial obs
        if self.use_selfplay:  # 如果使用自对弈训练
            self.opponent_obs = obs[:, self.num_agents // 2:, ...]  # 分离对手的观测数据
            obs = obs[:, :self.num_agents // 2, ...]  # 获取主智能体的观测数据
            share_obs = share_obs[:, :self.num_agents // 2, ...]  # 获取主智能体的共享观测数据
        self.buffer.step = 0  # 重置缓冲区步数
        self.buffer.obs[0] = obs.copy()  # 复制初始观测到缓冲区
        self.buffer.share_obs[0] = share_obs.copy()  # 复制初始共享观测到缓冲区

    @torch.no_grad()  # 使用torch.no_grad装饰器，禁用梯度计算以提高推理效率
    def collect(self, step):  # 定义collect方法，用于收集智能体在特定步骤的动作和价值信息
        self.policy.prep_rollout()  # 准备策略网络进行 rollout（推理模式）
        # 通过策略网络获取动作、价值等相关信息
        values, actions, action_log_probs, rnn_states_actor, rnn_states_critic \
            = self.policy.get_actions(np.concatenate(self.buffer.share_obs[step]),  # 拼接共享观测数据
                                      np.concatenate(self.buffer.obs[step]),  # 拼接观测数据
                                      np.concatenate(self.buffer.rnn_states_actor[step]),  # 拼接演员RNN状态
                                      np.concatenate(self.buffer.rnn_states_critic[step]),  # 拼接评论家RNN状态
                                      np.concatenate(self.buffer.masks[step]))  # 拼接掩码数据
        # split parallel data [N*M, shape] => [N, M, shape]
        values = np.array(np.split(_t2n(values), self.n_rollout_threads))  # 将拼接的价值数据分割成并行格式
        actions = np.array(np.split(_t2n(actions), self.n_rollout_threads))  # 将拼接的动作数据分割成并行格式
        action_log_probs = np.array(np.split(_t2n(action_log_probs), self.n_rollout_threads))  # 将拼接的动作对数概率分割成并行格式
        rnn_states_actor = np.array(np.split(_t2n(rnn_states_actor), self.n_rollout_threads))  # 将拼接的演员RNN状态分割成并行格式
        rnn_states_critic = np.array(np.split(_t2n(rnn_states_critic), self.n_rollout_threads))  # 将拼接的评论家RNN状态分割成并行格式

        # [Selfplay] get actions of opponent policy
        if self.use_selfplay:  # 如果使用自对弈训练
            opponent_actions = np.zeros_like(actions)  # 初始化对手动作数组
            for policy_idx, policy in enumerate(self.opponent_policy):  # 遍历每个对手策略
                env_idx = self.opponent_env_split[policy_idx]  # 获取分配给该策略的环境索引
                # 获取对手的动作和RNN状态
                opponent_action, opponent_rnn_states \
                    = policy.act(np.concatenate(self.opponent_obs[env_idx]),  # 拼接对手观测数据
                                 np.concatenate(self.opponent_rnn_states[env_idx]),  # 拼接对手RNN状态
                                 np.concatenate(self.opponent_masks[env_idx]))  # 拼接对手掩码
                opponent_actions[env_idx] = np.array(np.split(_t2n(opponent_action), len(env_idx)))  # 将对手动作分割并存入对应位置
                self.opponent_rnn_states[env_idx] = np.array(np.split(_t2n(opponent_rnn_states), len(env_idx)))  # 更新对手RNN状态
            actions = np.concatenate((actions, opponent_actions), axis=1)  # 将主智能体动作和对手动作合并

        return values, actions, action_log_probs, rnn_states_actor, rnn_states_critic  # 返回收集到的所有信息

    @torch.no_grad()  # 使用torch.no_grad装饰器，禁用梯度计算以提高推理效率
    def compute(self):  # 定义compute方法，用于计算优势和回报
        self.policy.prep_rollout()  # 准备策略网络进行 rollout（推理模式）
        next_values = self.policy.get_values(np.concatenate(self.buffer.share_obs[-1]),  # 获取下一个状态的价值
                                             np.concatenate(self.buffer.rnn_states_critic[-1]),  # 拼接评论家RNN状态
                                             np.concatenate(self.buffer.masks[-1]))  # 拼接掩码数据
        next_values = np.array(np.split(_t2n(next_values), self.buffer.n_rollout_threads))  # 将拼接的价值数据分割成并行格式
        self.buffer.compute_returns(next_values)  # 在缓冲区中计算回报

    def insert(self, data: List[np.ndarray]):  # 定义insert方法，用于将收集到的数据插入缓冲区
        obs, share_obs, actions, rewards, dones, action_log_probs, values, rnn_states_actor, rnn_states_critic = data  # 解包数据
        dones = dones.squeeze(axis=-1)  # 压缩完成标志的最后一个维度
        dones_env = np.all(dones, axis=-1)  # 判断环境中所有智能体是否都完成

        rnn_states_actor[dones_env == True] = np.zeros(((dones_env == True).sum(), *rnn_states_actor.shape[1:]), dtype=np.float32)  # 重置已完成环境的演员RNN状态
        rnn_states_critic[dones_env == True] = np.zeros(((dones_env == True).sum(), *rnn_states_critic.shape[1:]), dtype=np.float32)  # 重置已完成环境的评论家RNN状态

        masks = np.ones((self.n_rollout_threads, self.num_agents, 1), dtype=np.float32)  # 初始化掩码数组
        masks[dones_env == True] = np.zeros(((dones_env == True).sum(), self.num_agents, 1), dtype=np.float32)  # 为已完成环境设置掩码

        active_masks = np.ones((self.n_rollout_threads, self.num_agents, 1), dtype=np.float32)  # 初始化活动掩码数组
        active_masks[dones == True] = np.zeros(((dones == True).sum(), 1), dtype=np.float32)  # 为已完成智能体设置活动掩码
        active_masks[dones_env == True] = np.ones(((dones_env == True).sum(), self.num_agents, 1), dtype=np.float32)  # 为已完成环境但非智能体设置活动掩码
        # [Selfplay] divide ego/opponent of collecting data TODO: shared_obs
        if self.use_selfplay:  # 如果使用自对弈训练
            self.opponent_obs = obs[:, self.num_agents // 2:, ...]  # 分离对手观测数据
            self.opponent_masks = masks[:, self.num_agents // 2:, ...]  # 分离对手掩码

            obs = obs[:, :self.num_agents // 2, ...]  # 获取主智能体观测数据
            share_obs = share_obs[:, :self.num_agents // 2, ...]  # 获取主智能体共享观测数据
            actions = actions[:, :self.num_agents // 2, ...]  # 获取主智能体动作数据
            rewards = rewards[:, :self.num_agents // 2, ...]  # 获取主智能体奖励数据
            masks = masks[:, :self.num_agents // 2, ...]  # 获取主智能体掩码数据
            active_masks = active_masks[:, :self.num_agents // 2, ...]  # 获取主智能体活动掩码数据

        # 将处理后的数据插入缓冲区
        self.buffer.insert(obs, share_obs, actions, rewards, masks, action_log_probs, values, \
            rnn_states_actor, rnn_states_critic, active_masks = active_masks)  # 插入RNN状态和活动掩码

    @torch.no_grad()  # 使用torch.no_grad装饰器，禁用梯度计算以提高推理效率
    def eval(self, total_num_steps):  # 定义eval方法，用于评估模型性能
        logging.info("\nStart evaluation...")  # 记录开始评估的日志
        total_episodes, eval_episode_rewards = 0, []  # 初始化总评估回合数和奖励列表
        eval_cumulative_rewards = np.zeros((self.n_eval_rollout_threads, *self.buffer.rewards.shape[2:]), dtype=np.float32)  # 初始化累计奖励数组

        eval_obs, eval_share_obs = self.eval_envs.reset()  # 重置评估环境并获取初始观测
        eval_masks = np.ones((self.n_eval_rollout_threads, *self.buffer.masks.shape[2:]), dtype=np.float32)  # 初始化评估掩码
        eval_rnn_states = np.zeros((self.n_eval_rollout_threads, *self.buffer.rnn_states_actor.shape[2:]), dtype=np.float32)  # 初始化评估RNN状态

        # [Selfplay] Choose opponent policy for evaluation
        if self.use_selfplay:  # 如果使用自对弈训练
            eval_choose_opponents = [self.selfplay_algo.choose(self.policy_pool) for _ in range(self.all_args.n_choose_opponents)]  # 为评估选择对手策略
            # 断言评估回合数大于等于对手数量
            assert self.eval_episodes >= self.all_args.n_choose_opponents, \
            f"Number of evaluation episodes:{self.eval_episodes} should be greater than number of opponents:{self.all_args.n_choose_opponents}"  # 错误信息：评估回合数应大于对手数量
            eval_each_episodes = self.eval_episodes // self.all_args.n_choose_opponents  # 计算每个对手的评估回合数
            eval_cur_opponent_idx = 0  # 初始化当前对手索引
            logging.info(f" Choose opponents {eval_choose_opponents} for evaluation")  # 记录选择的对手策略日志
            # TODO: use eval results to update elo

        while total_episodes < self.eval_episodes:  # 当总评估回合数小于设定的评估回合数时循环

            # [Selfplay] Load opponent policy
            if self.use_selfplay and total_episodes >= eval_cur_opponent_idx * eval_each_episodes:  # 如果使用自对弈且达到切换对手的回合数
                policy_idx = eval_choose_opponents[eval_cur_opponent_idx]  # 获取当前对手策略索引
                self.eval_opponent_policy.actor.load_state_dict(torch.load(str(self.save_dir) + f'/actor_{policy_idx}.pt', weights_only=True))  # 加载对手策略
                self.eval_opponent_policy.prep_rollout()  # 准备对手策略进行 rollout
                eval_cur_opponent_idx += 1  # 更新对手索引
                logging.info(f" Load opponent {policy_idx} for evaluation ({total_episodes+1}/{self.eval_episodes})")  # 记录加载对手策略的日志

                # reset obs/rnn/mask
                eval_obs, eval_share_obs = self.eval_envs.reset()  # 重置评估环境
                eval_masks = np.ones_like(eval_masks, dtype=np.float32)  # 重置评估掩码
                eval_rnn_states = np.zeros_like(eval_rnn_states, dtype=np.float32)  # 重置评估RNN状态
                eval_opponent_obs = eval_obs[:, self.num_agents // 2:, ...]  # 分离对手观测数据
                eval_obs = eval_obs[:, :self.num_agents // 2, ...]  # 获取主智能体观测数据
                eval_opponent_masks = np.ones_like(eval_masks, dtype=np.float32)  # 初始化对手掩码
                eval_opponent_rnn_states = np.zeros_like(eval_rnn_states, dtype=np.float32)  # 初始化对手RNN状态

            self.policy.prep_rollout()  # 准备主策略进行 rollout
            eval_actions, eval_rnn_states = self.policy.act(np.concatenate(eval_obs),  # 主智能体执行动作
                                                            np.concatenate(eval_rnn_states),  # 拼接RNN状态
                                                            np.concatenate(eval_masks), deterministic=True)  # 拼接掩码，使用确定性策略
            eval_actions = np.array(np.split(_t2n(eval_actions), self.n_eval_rollout_threads))  # 将动作分割成并行格式
            eval_rnn_states = np.array(np.split(_t2n(eval_rnn_states), self.n_eval_rollout_threads))  # 将RNN状态分割成并行格式

            # [Selfplay] get actions of opponent policy
            if self.use_selfplay:  # 如果使用自对弈训练
                # 对手策略执行动作
                eval_opponent_actions, eval_opponent_rnn_states \
                    = self.eval_opponent_policy.act(np.concatenate(eval_opponent_obs),  # 拼接对手观测数据
                                                    np.concatenate(eval_opponent_rnn_states),  # 拼接对手RNN状态
                                                    np.concatenate(eval_opponent_masks))  # 拼接对手掩码
                eval_opponent_rnn_states = np.array(np.split(_t2n(eval_opponent_rnn_states), self.n_eval_rollout_threads))  # 将对手RNN状态分割成并行格式
                eval_opponent_actions = np.array(np.split(_t2n(eval_opponent_actions), self.n_eval_rollout_threads))  # 将对手动作分割成并行格式
                eval_actions = np.concatenate((eval_actions, eval_opponent_actions), axis=1)  # 合并主智能体和对手的动作

            # Obser reward and next obs
            eval_obs, eval_share_obs, eval_rewards, eval_dones, eval_infos = self.eval_envs.step(eval_actions)  # 执行动作并获取环境反馈

            # [Selfplay] get ego reward
            if self.use_selfplay:  # 如果使用自对弈训练
                eval_rewards = eval_rewards[:, :self.num_agents // 2, ...]  # 只获取主智能体的奖励

            eval_cumulative_rewards += eval_rewards  # 累计奖励
            eval_dones_env = np.all(eval_dones.squeeze(axis=-1), axis=-1)  # 判断环境中所有智能体是否都完成
            total_episodes += np.sum(eval_dones_env)  # 更新总评估回合数
            eval_episode_rewards.append(eval_cumulative_rewards[eval_dones_env == True])  # 记录已完成环境的累计奖励
            eval_cumulative_rewards[eval_dones_env == True] = 0  # 重置已完成环境的累计奖励

            eval_masks = np.ones_like(eval_masks, dtype=np.float32)  # 重置评估掩码
            eval_masks[eval_dones_env == True] = np.zeros(((eval_dones_env == True).sum(), *eval_masks.shape[1:]), dtype=np.float32)  # 为已完成环境设置掩码
            eval_rnn_states[eval_dones_env == True] = np.zeros(((eval_dones_env == True).sum(), *eval_rnn_states.shape[1:]), dtype=np.float32)  # 重置已完成环境的RNN状态
            # [Selfplay] reset opponent mask/rnn_states
            if self.use_selfplay:  # 如果使用自对弈训练
                eval_opponent_obs = eval_obs[:, self.num_agents // 2:, ...]  # 更新对手观测数据
                eval_obs = eval_obs[:, :self.num_agents // 2, ...]  # 更新主智能体观测数据
                # 重置对手掩码
                eval_opponent_masks[eval_dones_env == True] = \
                    np.zeros(((eval_dones_env == True).sum(), *eval_opponent_masks.shape[1:]), dtype=np.float32)  # 为已完成环境设置对手掩码
                # 重置对手RNN状态
                eval_opponent_rnn_states[eval_dones_env == True] = \
                    np.zeros(((eval_dones_env == True).sum(), *eval_opponent_rnn_states.shape[1:]), dtype=np.float32)  # 为已完成环境设置对手RNN状态

        eval_infos = {}  # 初始化评估信息字典
        eval_infos['eval_average_episode_rewards'] = np.concatenate(eval_episode_rewards).mean()  # 计算平均评估回合奖励
        logging.info(" eval average episode rewards: " + str(eval_infos['eval_average_episode_rewards']))  # 记录平均评估回合奖励日志
        self.log_info(eval_infos, total_num_steps)  # 记录评估信息

        # [Selfplay] Reset opponent
        if self.use_selfplay:  # 如果使用自对弈训练
            self.reset_opponent()  # 重置对手策略
        logging.info("...End evaluation")  # 记录结束评估的日志

    @torch.no_grad()  # 使用torch.no_grad装饰器，禁用梯度计算以提高推理效率
    def render(self):  # 定义render方法，用于可视化渲染
        logging.info("\nStart render ...")  # 记录开始渲染的日志
        self.render_opponent_index = self.all_args.render_opponent_index  # 获取渲染对手索引
        render_episode_rewards = 0  # 初始化渲染回合奖励
        render_obs, render_share_obs = self.envs.reset()  # 重置环境并获取初始观测
        render_masks = np.ones((1, *self.buffer.masks.shape[2:]), dtype=np.float32)  # 初始化渲染掩码
        render_rnn_states = np.zeros((1, *self.buffer.rnn_states_actor.shape[2:]), dtype=np.float32)  # 初始化渲染RNN状态
        self.envs.render(mode='txt', filepath=f'{self.run_dir}/{self.experiment_name}.txt.acmi')  # 执行初始渲染
        if self.use_selfplay:  # 如果使用自对弈训练
            policy_idx = self.render_opponent_index  # 获取渲染对手索引
            self.eval_opponent_policy.actor.load_state_dict(torch.load(str(self.model_dir) + f'/actor_{policy_idx}.pt', weights_only=True))  # 加载对手策略
            self.eval_opponent_policy.prep_rollout()  # 准备对手策略进行 rollout
            # reset obs/rnn/mask
            render_obs, render_share_obs = self.envs.reset()  # 重置环境
            render_masks = np.ones_like(render_masks, dtype=np.float32)  # 重置渲染掩码
            render_rnn_states = np.zeros_like(render_rnn_states, dtype=np.float32)  # 重置渲染RNN状态
            render_opponent_obs = render_obs[:, self.num_agents // 2:, ...]  # 分离对手观测数据
            render_obs = render_obs[:, :self.num_agents // 2, ...]  # 获取主智能体观测数据
            render_opponent_masks = np.ones_like(render_masks, dtype=np.float32)  # 初始化对手掩码
            render_opponent_rnn_states = np.zeros_like(render_rnn_states, dtype=np.float32)  # 初始化对手RNN状态
        while True:  # 无限循环直到环境完成
            self.policy.prep_rollout()  # 准备主策略进行 rollout
            render_actions, render_rnn_states = self.policy.act(np.concatenate(render_obs),  # 主智能体执行动作
                                                                np.concatenate(render_rnn_states),  # 拼接RNN状态
                                                                np.concatenate(render_masks),  # 拼接掩码
                                                                deterministic=True)  # 使用确定性策略
            render_actions = np.expand_dims(_t2n(render_actions), axis=0)  # 扩展动作维度
            render_rnn_states = np.expand_dims(_t2n(render_rnn_states), axis=0)  # 扩展RNN状态维度
            
            # [Selfplay] get actions of opponent policy
            if self.use_selfplay:  # 如果使用自对弈训练
                # 对手策略执行动作
                render_opponent_actions, render_opponent_rnn_states \
                    = self.eval_opponent_policy.act(np.concatenate(render_opponent_obs),  # 拼接对手观测数据
                                                    np.concatenate(render_opponent_rnn_states),  # 拼接对手RNN状态
                                                    np.concatenate(render_opponent_masks),  # 拼接对手掩码
                                                    deterministic=True)  # 使用确定性策略
                render_opponent_actions = np.expand_dims(_t2n(render_opponent_actions), axis=0)  # 扩展对手动作维度
                render_opponent_rnn_states = np.expand_dims(_t2n(render_opponent_rnn_states), axis=0)  # 扩展对手RNN状态维度
                render_actions = np.concatenate((render_actions, render_opponent_actions), axis=1)  # 合并主智能体和对手的动作
            # Obser reward and next obs
            render_obs, render_share_obs, render_rewards, render_dones, render_infos = self.envs.step(render_actions)  # 执行动作并获取环境反馈
            if self.use_selfplay:  # 如果使用自对弈训练
                render_rewards = render_rewards[:, :self.num_agents // 2, ...]  # 只获取主智能体的奖励
            render_episode_rewards += render_rewards  # 累计奖励
            self.envs.render(mode='txt', filepath=f'{self.run_dir}/{self.experiment_name}.txt.acmi')  # 执行渲染
            if render_dones.all():  # 如果所有环境都完成
                break  # 退出循环
            if self.use_selfplay:  # 如果使用自对弈训练
                render_opponent_obs = render_obs[:, self.num_agents // 2:, ...]  # 更新对手观测数据
                render_obs = render_obs[:, :self.num_agents // 2, ...]  # 更新主智能体观测数据

        render_infos = {}  # 初始化渲染信息字典
        render_infos['render_episode_reward'] = render_episode_rewards  # 记录渲染回合奖励
        logging.info("render episode reward of agent: " + str(render_infos['render_episode_reward']))  # 记录渲染回合奖励日志

    def save(self, episode):  # 定义save方法，用于保存模型
        policy_actor_state_dict = self.policy.actor.state_dict()  # 获取演员网络的状态字典
        torch.save(policy_actor_state_dict, str(self.save_dir) + '/actor_latest.pt')  # 保存最新的演员网络
        policy_critic_state_dict = self.policy.critic.state_dict()  # 获取评论家网络的状态字典
        torch.save(policy_critic_state_dict, str(self.save_dir) + '/critic_latest.pt')  # 保存最新的评论家网络
        # [Selfplay] save policy & performance
        if self.use_selfplay:  # 如果使用自对弈训练
            torch.save(policy_actor_state_dict, str(self.save_dir) + f'/actor_{episode}.pt')  # 保存当前回合的演员网络
            self.policy_pool[str(episode)] = self.all_args.init_elo  # 将当前回合策略添加到策略池

    def reset_opponent(self):
        choose_opponents = []
        for policy in self.opponent_policy:
            choose_idx = self.selfplay_algo.choose(self.policy_pool)
            choose_opponents.append(choose_idx)
            policy.actor.load_state_dict(torch.load(str(self.save_dir) + f'/actor_{choose_idx}.pt'))
            policy.prep_rollout()
        logging.info(f" Choose opponents {choose_opponents} for training")

        # clear buffer
        self.buffer.clear()
        self.opponent_obs = np.zeros_like(self.opponent_obs)
        self.opponent_rnn_states = np.zeros_like(self.opponent_rnn_states)
        self.opponent_masks = np.ones_like(self.opponent_masks)

        # reset env
        obs, share_obs = self.envs.reset()
        if self.all_args.n_choose_opponents > 0:
            self.opponent_obs = obs[:, self.num_agents // 2:, ...]
            obs = obs[:, :self.num_agents // 2, ...]
            share_obs = share_obs[:, :self.num_agents // 2, ...]
        self.buffer.obs[0] = obs.copy()
        self.buffer.share_obs[0] = share_obs.copy()
