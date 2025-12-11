"""
# @Author: ywwsnowboy@outlook.com
# @Date: 2025-10-20 18:51:49
# @LastEditors: m0_66238629@noreply.gitcode.com
# @LastEditTime: 2025-12-02 09:44:40
# @FilePath: /AirCombat/runner/selfplay_jsbsim_runner.py
# @Description: 
# @Input: 
# @Output: 
# @
# @Copyright (c) 2025 by ywwsnowboy@outlook.com, All Rights Reserved. 
"""
import torch  # 导入PyTorch深度学习框架，用于构建和训练神经网络
import logging  # 导入日志模块，用于记录程序运行信息
import numpy as np  # 导入NumPy科学计算库，用于处理多维数组和数学运算
from typing import List  # 从typing模块导入List类型提示，用于函数参数和返回值的类型标注
from .base_runner import Runner, ReplayBuffer  # 从当前包的base_runner模块导入Runner基类和ReplayBuffer回放缓冲区类
from .jsbsim_runner import JSBSimRunner  # 从当前包的jsbsim_runner模块导入JSBSimRunner类，作为父类使用


def _t2n(x):  # 定义一个辅助函数，用于将PyTorch张量转换为NumPy数组
    return x.detach().cpu().numpy()  # 将张量从计算图中分离，移至CPU并转换为NumPy数组


class SelfplayJSBSimRunner(JSBSimRunner):  # 定义SelfplayJSBSimRunner类，继承自JSBSimRunner，实现自对弈训练功能

    def load(self):  # 定义load方法，用于加载模型、算法和初始化环境
        self.use_selfplay = self.all_args.use_selfplay  # 从命令行参数中获取是否启用自对弈训练的标志
        assert self.use_selfplay == True, "Only selfplay can use SelfplayRunner"  # 断言检查，确保只有在启用自对弈时才能使用SelfplayRunner
        self.obs_space = self.envs.observation_space  # 获取环境的观测空间
        self.act_space = self.envs.action_space  # 获取环境的动作空间
        self.num_agents = self.envs.num_agents  # 获取环境中智能体的数量
        self.num_opponents = self.all_args.n_choose_opponents  # 从命令行参数中获取对手策略的数量
        assert self.eval_episodes >= self.num_opponents, \
        f"Number of evaluation episodes:{self.eval_episodes} should be greater than number of opponents:{self.num_opponents}"  # 断言检查，确保评估回合数大于等于对手数量，断言失败时的错误信息
        self.init_elo = self.all_args.init_elo  # 从命令行参数中获取初始Elo评分
        self.latest_elo = self.init_elo  # 初始化最新Elo评分为初始值

        # policy & algorithm
        if self.algorithm_name == "ppo":  # 如果指定的算法名称是PPO
            from algorithms.ppo.ppo_trainer import PPOTrainer as Trainer  # 从PPO算法模块导入PPOTrainer作为训练器
            from algorithms.ppo.ppo_policy import PPOPolicy as Policy  # 从PPO算法模块导入PPOPolicy作为策略
        else:  # 如果不是PPO算法，则抛出未实现错误
            raise NotImplementedError  # 如果不是PPO算法，则抛出未实现错误
        self.policy = Policy(self.all_args, self.obs_space, self.act_space, device=self.device)  # 创建主策略实例
        self.trainer = Trainer(self.all_args, device=self.device)  # 创建训练器实例

        # buffer
        self.buffer = ReplayBuffer(self.all_args, self.num_agents // 2, self.obs_space, self.act_space)  # 创建回放缓冲区实例，只为主智能体分配空间

        # [Selfplay] allocate memory for opponent policy/data in training
        from algorithms.utils.selfplay import get_algorithm  # 从自对弈工具模块导入获取算法函数
        self.selfplay_algo = get_algorithm(self.all_args.selfplay_algorithm)  # 根据命令行参数获取自对弈算法实例

        assert self.num_opponents <= self.n_rollout_threads, \
            "Number of different opponents({}) must less than or equal to number of training threads({})!" \
            .format(self.num_opponents, self.n_rollout_threads)  # 断言检查，确保对手数量不超过并行线程数,断言失败时的错误信息,格式化错误信息中的变量
        self.policy_pool = {}  # type: dict[str, float]  # 初始化策略池字典，存储策略ID和对应的Elo评分
        self.opponent_policy = [  # 创建对手策略列表
            Policy(self.all_args, self.obs_space, self.act_space, device=self.device)  # 为每个对手创建策略实例
            for _ in range(self.num_opponents)]  # 根据对手数量创建相应数量的策略实例
        self.opponent_env_split = np.array_split(np.arange(self.n_rollout_threads), len(self.opponent_policy))  # 将环境线程分配给不同的对手策略
        self.opponent_obs = np.zeros_like(self.buffer.obs[0])  # 初始化对手观测数据数组
        self.opponent_rnn_states = np.zeros_like(self.buffer.rnn_states_actor[0])  # 初始化对手RNN状态数组
        self.opponent_masks = np.ones_like(self.buffer.masks[0])  # 初始化对手掩码数组

        if self.use_eval:  # 如果启用了评估模式
            self.eval_opponent_policy = Policy(self.all_args, self.obs_space, self.act_space, device=self.device)  # 创建评估用的对手策略实例

        logging.info("\n Load selfplay opponents: Algo {}, num_opponents {}.\n"  # 记录加载自对弈对手的信息
                        .format(self.all_args.selfplay_algorithm, self.num_opponents))  # 格式化日志信息中的变量

        if self.model_dir is not None:  # 如果指定了模型目录
            self.restore()  # 调用restore方法恢复模型

    def warmup(self):  # 定义warmup方法，用于训练前的环境初始化
        # reset env
        obs = self.envs.reset()  # 重置环境并获取初始观测
        # [Selfplay] divide ego/opponent of initial obs
        self.opponent_obs = obs[:, self.num_agents // 2:, ...]  # 分离对手的观测数据
        obs = obs[:, :self.num_agents // 2, ...]  # 保留主智能体的观测数据
        self.buffer.step = 0  # 重置缓冲区步数计数器
        self.buffer.obs[0] = obs.copy()  # 将主智能体的初始观测存入缓冲区

    @torch.no_grad()  # 使用装饰器关闭梯度计算，提高推理效率
    def collect(self, step):  # 定义collect方法，用于收集训练数据
        self.policy.prep_rollout()  # 准备策略进行推演（设置为评估模式）
        values, actions, action_log_probs, rnn_states_actor, rnn_states_critic \
            = self.policy.get_actions(np.concatenate(self.buffer.obs[step]),  # # 调用策略获取动作及相关信息,将当前步骤的观测数据拼接后传入
                                      np.concatenate(self.buffer.rnn_states_actor[step]),  # 将当前步骤的演员RNN状态拼接后传入
                                      np.concatenate(self.buffer.rnn_states_critic[step]),  # 将当前步骤的评论家RNN状态拼接后传入
                                      np.concatenate(self.buffer.masks[step]))  # 将当前步骤的掩码拼接后传入
        # split parallel data [N*M, shape] => [N, M, shape]
        values = np.array(np.split(_t2n(values), self.n_rollout_threads))  # 将拼接的价值数据重新分割为并行格式
        actions = np.array(np.split(_t2n(actions), self.n_rollout_threads))  # 将拼接的动作数据重新分割为并行格式
        action_log_probs = np.array(np.split(_t2n(action_log_probs), self.n_rollout_threads))  # 将拼接的动作对数概率数据重新分割为并行格式
        rnn_states_actor = np.array(np.split(_t2n(rnn_states_actor), self.n_rollout_threads))  # 将拼接的演员RNN状态数据重新分割为并行格式
        rnn_states_critic = np.array(np.split(_t2n(rnn_states_critic), self.n_rollout_threads))  # 将拼接的评论家RNN状态数据重新分割为并行格式

        # [Selfplay] get actions of opponent policy
        opponent_actions = np.zeros_like(actions)  # 初始化对手动作数组
        for policy_idx, policy in enumerate(self.opponent_policy):  # 遍历所有对手策略
            env_idx = self.opponent_env_split[policy_idx]  # 获取分配给当前对手策略的环境索引
            opponent_action, opponent_rnn_states \
                = policy.act(np.concatenate(self.opponent_obs[env_idx]),  # 调用对手策略获取动作和RNN状态,将对手观测数据拼接后传入
                                np.concatenate(self.opponent_rnn_states[env_idx]),  # 将对手RNN状态数据拼接后传入
                                np.concatenate(self.opponent_masks[env_idx]))  # 将对手掩码数据拼接后传入
            opponent_actions[env_idx] = np.array(np.split(_t2n(opponent_action), len(env_idx)))  # 将对手动作数据分割并存入对应位置
            self.opponent_rnn_states[env_idx] = np.array(np.split(_t2n(opponent_rnn_states), len(env_idx)))  # 更新对手RNN状态数据
        actions = np.concatenate((actions, opponent_actions), axis=1)  # 将主智能体和对手的动作数据合并

        return values, actions, action_log_probs, rnn_states_actor, rnn_states_critic  # 返回收集到的数据

    def insert(self, data: List[np.ndarray]):  # 定义insert方法，用于将收集到的数据插入缓冲区
        obs, actions, rewards, dones, action_log_probs, values, rnn_states_actor, rnn_states_critic = data  # 解包输入数据

        dones_env = np.all(dones.squeeze(axis=-1), axis=-1)  # 判断每个环境中所有智能体是否都完成

        rnn_states_actor[dones_env == True] = np.zeros(((dones_env == True).sum(), *rnn_states_actor.shape[1:]), dtype=np.float32)  # 重置已完成环境中演员的RNN状态
        rnn_states_critic[dones_env == True] = np.zeros(((dones_env == True).sum(), *rnn_states_critic.shape[1:]), dtype=np.float32)  # 重置已完成环境中评论家的RNN状态

        masks = np.ones((self.n_rollout_threads, self.num_agents, 1), dtype=np.float32)  # 初始化掩码数组
        masks[dones_env == True] = np.zeros(((dones_env == True).sum(), self.num_agents, 1), dtype=np.float32)  # 为已完成环境设置掩码

        # [Selfplay] divide ego/opponent of collecting data
        self.opponent_obs = obs[:, self.num_agents // 2:, ...]  # 分离对手的观测数据
        self.opponent_masks = masks[:, self.num_agents // 2:, ...]  # 分离对手的掩码数据
        self.opponent_rnn_states[dones_env == True] = np.zeros(((dones_env == True).sum(), *rnn_states_actor.shape[1:]), dtype=np.float32)  # 重置对手的RNN状态
        
        obs = obs[:, :self.num_agents // 2, ...]  # 保留主智能体的观测数据
        actions = actions[:, :self.num_agents // 2, ...]  # 保留主智能体的动作数据
        rewards = rewards[:, :self.num_agents // 2, ...]  # 保留主智能体的奖励数据
        masks = masks[:, :self.num_agents // 2, ...]  # 保留主智能体的掩码数据

        self.buffer.insert(obs, actions, rewards, masks, action_log_probs, values, rnn_states_actor, rnn_states_critic)  # 将主智能体的数据插入缓冲区

    @torch.no_grad()  # 使用装饰器关闭梯度计算，提高推理效率
    def eval(self, total_num_steps):  # 定义eval方法，用于评估模型性能
        logging.info("\nStart evaluation...")  # 记录开始评估的日志
        self.policy.prep_rollout()  # 准备策略进行推演（设置为评估模式）
        total_episodes = 0  # 初始化总评估回合数
        episode_rewards, opponent_episode_rewards = [], []  # 初始化主智能体和对手的回合奖励列表
        cumulative_rewards = np.zeros((self.n_eval_rollout_threads, *self.buffer.rewards.shape[2:]), dtype=np.float32)  # 初始化主智能体累计奖励数组
        opponent_cumulative_rewards= np.zeros_like(cumulative_rewards)  # 初始化对手累计奖励数组

        # [Selfplay] Choose opponent policy for evaluation
        eval_choose_opponents = [self.selfplay_algo.choose(self.policy_pool) for _ in range(self.num_opponents)]  # 为评估选择对手策略
        eval_each_episodes = self.eval_episodes // self.num_opponents  # 计算每个对手的评估回合数
        logging.info(f" Choose opponents {eval_choose_opponents} for evaluation")  # 记录选择的对手策略日志

        eval_cur_opponent_idx = 0  # 初始化当前评估对手索引
        # use for tacview's timestamp
        self.timestamp = 0  # 初始化TacView时间戳
        while total_episodes < self.eval_episodes:  # 当总评估回合数小于设定值时继续循环

            # [Selfplay] Load opponent policy
            if total_episodes >= eval_cur_opponent_idx * eval_each_episodes:  # 如果达到切换对手的回合数
                policy_idx = eval_choose_opponents[eval_cur_opponent_idx]  # 获取当前对手策略索引
                self.eval_opponent_policy.actor.load_state_dict(torch.load(str(self.save_dir) + f'/actor_{policy_idx}.pt', weights_only=True))  # 加载对手策略的演员网络权重
                self.eval_opponent_policy.prep_rollout()  # 准备对手策略进行推演
                eval_cur_opponent_idx += 1  # 更新当前评估对手索引
                logging.info(f" Load opponent {policy_idx} for evaluation ({total_episodes}/{self.eval_episodes})")  # 记录加载对手策略的日志

                # reset obs/rnn/mask
                obs = self.eval_envs.reset()  # 重置评估环境并获取初始观测
                masks = np.ones((self.n_eval_rollout_threads, *self.buffer.masks.shape[2:]), dtype=np.float32)  # 初始化评估掩码数组
                rnn_states = np.zeros((self.n_eval_rollout_threads, *self.buffer.rnn_states_actor.shape[2:]), dtype=np.float32)  # 初始化评估RNN状态数组
                opponent_obs = obs[:, self.num_agents // 2:, ...]  # 分离对手的观测数据
                obs = obs[:, :self.num_agents // 2, ...]  # 保留主智能体的观测数据
                opponent_masks = np.ones_like(masks, dtype=np.float32)  # 初始化对手掩码数组
                opponent_rnn_states = np.zeros_like(rnn_states, dtype=np.float32)  # 初始化对手RNN状态数组

            # [Selfplay] get actions
            actions, rnn_states = self.policy.act(np.concatenate(obs),  # 主智能体根据观测获取动作和RNN状态
                                                    np.concatenate(rnn_states),  # 拼接RNN状态数据
                                                    np.concatenate(masks), deterministic=True)  # 拼接掩码数据，使用确定性策略
            actions = np.array(np.split(_t2n(actions), self.n_eval_rollout_threads))  # 将主智能体动作数据分割为并行格式
            rnn_states = np.array(np.split(_t2n(rnn_states), self.n_eval_rollout_threads))  # 将主智能体RNN状态数据分割为并行格式

            opponent_actions, opponent_rnn_states \
                = self.eval_opponent_policy.act(np.concatenate(opponent_obs),  # 对手根据观测获取动作和RNN状态,拼接对手观测数据
                                                np.concatenate(opponent_rnn_states),  # 拼接对手RNN状态数据
                                                np.concatenate(opponent_masks), deterministic=True)  # 拼接对手掩码数据，使用确定性策略
            opponent_rnn_states = np.array(np.split(_t2n(opponent_rnn_states), self.n_eval_rollout_threads))  # 将对手RNN状态数据分割为并行格式
            opponent_actions = np.array(np.split(_t2n(opponent_actions), self.n_eval_rollout_threads))  # 将对手动作数据分割为并行格式
            actions = np.concatenate((actions, opponent_actions), axis=1)  # 合并主智能体和对手的动作数据

            # Obser reward and next obs
            obs, eval_rewards, dones, eval_infos = self.eval_envs.step(actions)  # 执行动作并获取下一步观测、奖励、完成标志和信息
            dones_env = np.all(dones.squeeze(axis=-1), axis=-1)  # 判断每个环境中所有智能体是否都完成
            total_episodes += np.sum(dones_env)  # 更新总评估回合数

            # [Selfplay] Reset obs, masks, rnn_states
            opponent_obs = obs[:, self.num_agents // 2:, ...]  # 更新对手的观测数据
            obs = obs[:, :self.num_agents // 2, ...]  # 更新主智能体的观测数据
            masks[dones_env == True] = np.zeros(((dones_env == True).sum(), *masks.shape[1:]), dtype=np.float32)  # 为已完成环境重置掩码
            rnn_states[dones_env == True] = np.zeros(((dones_env == True).sum(), *rnn_states.shape[1:]), dtype=np.float32)  # 为已完成环境重置RNN状态

            opponent_masks[dones_env == True] = \
                np.zeros(((dones_env == True).sum(), *opponent_masks.shape[1:]), dtype=np.float32)  # 为已完成环境重置对手掩码,设置对手掩码为零
            opponent_rnn_states[dones_env == True] = \
                np.zeros(((dones_env == True).sum(), *opponent_rnn_states.shape[1:]), dtype=np.float32)  # 为已完成环境重置对手RNN状态,设置对手RNN状态为零

            # [Selfplay] Get rewards
            opponent_rewards = eval_rewards[:, self.num_agents//2:, ...]  # 提取对手的奖励数据
            opponent_cumulative_rewards += opponent_rewards  # 累加对手奖励
            opponent_episode_rewards.append(opponent_cumulative_rewards[dones_env == True])  # 记录已完成环境的对手回合奖励
            opponent_cumulative_rewards[dones_env == True] = 0  # 重置已完成环境的对手累计奖励

            eval_rewards = eval_rewards[:, :self.num_agents // 2, ...]  # 提取主智能体的奖励数据
            cumulative_rewards += eval_rewards  # 累加主智能体奖励
            episode_rewards.append(cumulative_rewards[dones_env == True])  # 记录已完成环境的主智能体回合奖励
            cumulative_rewards[dones_env == True] = 0  # 重置已完成环境的主智能体累计奖励
            
            # Tacview real time render
            if self.render_mode == "real_time":  # 如果渲染模式为实时渲染
                render_data = [f"#{self.timestamp:.2f}\n"]  # 初始化渲染数据，包含时间戳
                for sim in self.eval_envs.envs[0]._jsbsims.values():  # 遍历环境中的JSBSim仿真器
                    log_msg = sim.log()  # 获取仿真器日志
                    
                    if log_msg is not None:  # 如果日志信息不为空
                        render_data.append(log_msg + "\n")  # 添加日志信息到渲染数据
                        
                render_data_str = "".join(render_data)  # 将渲染数据连接成字符串
                self.tacview.send_data_to_client(render_data_str)  # 发送渲染数据到客户端
            self.timestamp += 0.2  # 更新时间戳

        # Compute average episode rewards
        episode_rewards = np.concatenate(episode_rewards) # shape (self.eval_episodes, self.num_agents, 1)  # 合并所有回合奖励数据
        episode_rewards = episode_rewards.squeeze(-1).mean(axis=-1) # shape: (self.eval_episodes,)  # 计算每个回合的平均奖励
        eval_average_episode_rewards = np.array(np.split(episode_rewards, self.num_opponents)).mean(axis=-1) # shape (self.num_opponents,)  # 计算每个对手的平均回合奖励

        opponent_episode_rewards = np.concatenate(opponent_episode_rewards)  # 合并所有对手回合奖励数据
        opponent_episode_rewards = opponent_episode_rewards.squeeze(-1).mean(axis=-1)  # 计算每个对手回合的平均奖励
        opponent_average_episode_rewards = np.array(np.split(opponent_episode_rewards, self.num_opponents)).mean(axis=-1)  # 计算每个对手的平均回合奖励

        # Update elo
        ego_elo = np.array([self.latest_elo for _ in range(self.n_eval_rollout_threads)])  # 获取主智能体的Elo评分
        opponent_elo = np.array([self.policy_pool[key] for key in eval_choose_opponents])  # 获取对手的Elo评分
        expected_score = 1 / (1 + 10**((opponent_elo-ego_elo)/400))  # 计算期望得分

        actual_score = np.zeros_like(expected_score)  # 初始化实际得分数组
        diff = opponent_average_episode_rewards - eval_average_episode_rewards  # 计算对手与主智能体的奖励差值
        actual_score[diff > 100] = 1 # win  # 如果对手奖励高出100以上，则标记为主智能体胜利
        actual_score[abs(diff) < 100] = 0.5 # tie  # 如果奖励差值在100以内，则标记为平局
        actual_score[diff < -100] = 0 # lose  # 如果对手奖励低于100以上，则标记为主智能体失败

        elo_gain = 32 * (actual_score - expected_score)  # 计算Elo评分变化
        update_opponent_elo = opponent_elo + elo_gain  # 更新对手Elo评分
        for i, key in enumerate(eval_choose_opponents):  # 遍历评估过的对手
            self.policy_pool[key] = update_opponent_elo[i]  # 更新策略池中对手的Elo评分
        ego_elo = ego_elo - elo_gain  # 更新主智能体Elo评分
        self.latest_elo = ego_elo.mean()  # 计算并保存最新的主智能体Elo评分

        # Logging
        eval_infos = {}  # 初始化评估信息字典
        eval_infos['eval_average_episode_rewards'] = eval_average_episode_rewards.mean()  # 计算并保存平均回合奖励
        eval_infos['latest_elo'] = self.latest_elo  # 保存最新的Elo评分
        logging.info(" eval average episode rewards: " + str(eval_infos['eval_average_episode_rewards']))  # 记录平均回合奖励日志
        logging.info(" latest elo score: " + str(self.latest_elo))  # 记录最新Elo评分日志
        self.log_info(eval_infos, total_num_steps)  # 记录评估信息到日志
        logging.info("...End evaluation")  # 记录评估结束日志

        # [Selfplay] Reset opponent for the following training
        self.reset_opponent()  # 重置对手以进行后续训练
        
    def save(self, episode):  # 定义save方法，用于保存模型
        policy_actor_state_dict = self.policy.actor.state_dict()  # 获取主策略演员网络的状态字典
        torch.save(policy_actor_state_dict, str(self.save_dir) + '/actor_latest.pt')  # 保存最新的演员网络权重
        policy_critic_state_dict = self.policy.critic.state_dict()  # 获取主策略评论家网络的状态字典
        torch.save(policy_critic_state_dict, str(self.save_dir) + '/critic_latest.pt')  # 保存最新的评论家网络权重
        # [Selfplay] save policy & performance
        torch.save(policy_actor_state_dict, str(self.save_dir) + f'/actor_{episode}.pt')  # 保存当前回合的演员网络权重
        self.policy_pool[str(episode)] = self.latest_elo  # 将当前回合和对应的Elo评分存入策略池

    def reset_opponent(self):  # 定义reset_opponent方法，用于重置对手策略
        choose_opponents = []  # 初始化选择的对手列表
        for policy in self.opponent_policy:  # 遍历所有对手策略
            choose_idx = self.selfplay_algo.choose(self.policy_pool)  # 使用自对弈算法从策略池中选择对手
            choose_opponents.append(choose_idx)  # 将选择的对手索引添加到列表
            policy.actor.load_state_dict(torch.load(str(self.save_dir) + f'/actor_{choose_idx}.pt', weights_only=True))  # 加载对手策略的演员网络权重
            policy.prep_rollout()  # 准备对手策略进行推演
        logging.info(f" Choose opponents {choose_opponents} for training")  # 记录选择的对手策略日志

        # clear buffer
        self.buffer.clear()  # 清空缓冲区
        self.opponent_obs = np.zeros_like(self.opponent_obs)  # 重置对手观测数据
        self.opponent_rnn_states = np.zeros_like(self.opponent_rnn_states)  # 重置对手RNN状态数据
        self.opponent_masks = np.ones_like(self.opponent_masks)  # 重置对手掩码数据

        # reset env
        obs = self.envs.reset()  # 重置环境并获取初始观测
        if self.num_opponents > 0:  # 如果存在对手
            self.opponent_obs = obs[:, self.num_agents // 2:, ...]  # 更新对手观测数据
            obs = obs[:, :self.num_agents // 2, ...]  # 保留主智能体观测数据
        self.buffer.obs[0] = obs.copy()  # 将主智能体初始观测存入缓冲区

    @torch.no_grad()  # 使用装饰器关闭梯度计算，提高推理效率
    def render(self):  # 定义render方法，用于可视化渲染
        idx = self.all_args.render_index  # 获取渲染索引
        opponent_idx = self.all_args.render_opponent_index  # 获取对手渲染索引
        # dir_list = str(self.run_dir).split('/')  # 分割运行目录路径
        dir_list = str(self.run_dir).replace('\\', '/').split('/')  # 分割运行目录路径
        file_path = '/'.join(dir_list[:dir_list.index('results')+1])  # 构造结果文件路径
        self.policy.actor.load_state_dict(torch.load(str(self.model_dir)+ f'/actor_{idx}.pt'))  # 加载主策略的演员网络权重
        self.policy.prep_rollout()  # 准备主策略进行推演
        self.eval_opponent_policy.actor.load_state_dict(torch.load(str(self.model_dir) + f'/actor_{opponent_idx}.pt',weights_only=True))  # 加载对手策略的演员网络权重
        self.eval_opponent_policy.prep_rollout()  # 准备对手策略进行推演
        logging.info("\nStart render ...")  # 记录开始渲染的日志
        render_episode_rewards = 0  # 初始化渲染回合奖励
        render_obs = self.envs.reset()  # 重置环境并获取初始观测
        self.envs.render(mode='txt', filepath=f'{file_path}/{self.experiment_name}.txt.acmi')  # 以文本模式渲染环境到ACMI文件
        render_masks = np.ones((1, *self.buffer.masks.shape[2:]), dtype=np.float32)  # 初始化渲染掩码数组
        render_rnn_states = np.zeros((1, *self.buffer.rnn_states_actor.shape[2:]), dtype=np.float32)  # 初始化渲染RNN状态数组
        render_opponent_obs = render_obs[:, self.num_agents // 2:, ...]  # 分离对手的观测数据
        render_obs = render_obs[:, :self.num_agents // 2, ...]  # 保留主智能体的观测数据
        render_opponent_masks = np.ones_like(render_masks, dtype=np.float32)  # 初始化对手掩码数组
        render_opponent_rnn_states = np.zeros_like(render_rnn_states, dtype=np.float32)  # 初始化对手RNN状态数组
        while True:  # 开始渲染循环
            self.policy.prep_rollout()  # 准备主策略进行推演
            render_actions, render_rnn_states = self.policy.act(np.concatenate(render_obs),  # 主智能体根据观测获取动作和RNN状态
                                                                np.concatenate(render_rnn_states),  # 拼接RNN状态数据
                                                                np.concatenate(render_masks),  # 拼接掩码数据
                                                                deterministic=True)  # 使用确定性策略
            render_actions = np.expand_dims(_t2n(render_actions), axis=0)  # 将主智能体动作数据扩展维度
            render_rnn_states = np.expand_dims(_t2n(render_rnn_states), axis=0)  # 将主智能体RNN状态数据扩展维度
            render_opponent_actions, render_opponent_rnn_states \
                = self.eval_opponent_policy.act(np.concatenate(render_opponent_obs),  # 对手根据观测获取动作和RNN状态,拼接对手观测数据
                                                np.concatenate(render_opponent_rnn_states),  # 拼接对手RNN状态数据
                                                np.concatenate(render_opponent_masks),  # 拼接对手掩码数据
                                                deterministic=True)  # 使用确定性策略
            render_opponent_actions = np.expand_dims(_t2n(render_opponent_actions), axis=0)  # 将对手动作数据扩展维度
            render_opponent_rnn_states = np.expand_dims(_t2n(render_opponent_rnn_states), axis=0)  # 将对手RNN状态数据扩展维度
            render_actions = np.concatenate((render_actions, render_opponent_actions), axis=1)  # 合并主智能体和对手的动作数据
            # Obser reward and next obs
            render_obs, render_rewards, render_dones, render_infos = self.envs.step(render_actions)  # 执行动作并获取下一步观测、奖励、完成标志和信息
            render_rewards = render_rewards[:, :self.num_agents // 2, ...]  # 提取主智能体的奖励数据
            render_episode_rewards += render_rewards  # 累加主智能体奖励
            self.envs.render(mode='txt', filepath=f'{file_path}/{self.experiment_name}.txt.acmi')  # 以文本模式渲染环境到ACMI文件
            if render_dones.all():  # 如果所有环境都完成
                break  # 退出渲染循环
            render_opponent_obs = render_obs[:, self.num_agents // 2:, ...]  # 更新对手的观测数据
            render_obs = render_obs[:, :self.num_agents // 2, ...]  # 更新主智能体的观测数据
        print(render_episode_rewards)  # 打印渲染回合奖励
