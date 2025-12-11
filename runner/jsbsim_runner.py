"""
# @Author: ywwsnowboy@outlook.com
# @Date: 2025-10-20 18:51:49
# @LastEditors: ywwsnowboy@outlook.com
# @LastEditTime: 2025-10-23 11:21:53
# @FilePath: /CloseAirCombat/runner/jsbsim_runner.py
# @Description: 
# @Input: 
# @Output: 
# @
# @Copyright (c) 2025 by ywwsnowboy@outlook.com, All Rights Reserved. 
"""
import time  # 导入时间模块，用于计时和延时操作
import torch  # 导入PyTorch深度学习框架
import logging  # 导入日志模块，用于记录程序运行信息
import numpy as np  # 导入NumPy数值计算库
from typing import List  # 从typing模块导入List类型，用于类型提示
from .base_runner import Runner, ReplayBuffer  # 从当前包的base_runner模块导入Runner基类和ReplayBuffer类


def _t2n(x):  # 定义张量转numpy数组的辅助函数
    return x.detach().cpu().numpy()  # 将张量从GPU移动到CPU并转换为numpy数组


class JSBSimRunner(Runner):  # 定义JSBSimRunner类，继承自Runner基类

    def load(self):  # 定义加载方法
        self.obs_space = self.envs.observation_space  # 保存观测空间
        self.act_space = self.envs.action_space  # 保存动作空间
        self.num_agents = self.envs.num_agents  # 保存智能体数量
        self.use_selfplay = self.all_args.use_selfplay  # 保存是否使用自我对弈的标志

        # policy & algorithm  # 注释：策略和算法设置
        if self.algorithm_name == "ppo":  # 如果算法名称为ppo
            from algorithms.ppo.ppo_trainer import PPOTrainer as Trainer  # 从ppo算法模块导入PPOTrainer类并重命名为Trainer
            from algorithms.ppo.ppo_policy import PPOPolicy as Policy  # 从ppo算法模块导入PPOPolicy类并重命名为Policy
        else:  # 否则
            raise NotImplementedError  # 抛出未实现错误
        self.policy = Policy(self.all_args, self.obs_space, self.act_space, device=self.device)  # 创建策略实例
        self.trainer = Trainer(self.all_args, device=self.device)  # 创建训练器实例

        # buffer  # 注释：缓冲区设置
        self.buffer = ReplayBuffer(self.all_args, self.num_agents, self.obs_space, self.act_space)  # 创建经验回放缓冲区实例

        if self.model_dir is not None:  # 如果模型目录不为空
            self.restore()  # 调用恢复方法

    def run(self):  # 定义运行方法
        self.warmup()  # 调用预热方法

        start = time.time()  # 记录开始时间
        self.total_num_steps = 0  # 初始化总步数为0
        episodes = self.num_env_steps // self.buffer_size // self.n_rollout_threads  # 计算总回合数

        logging.info(f"训练总回合数: {episodes}, 缓冲区大小: {self.buffer_size}, 并行环境数: {self.n_rollout_threads}")
        logging.info(f"开始训练循环...")

        for episode in range(episodes):  # 遍历每个回合

            heading_turns_list = []  # 初始化航向转弯次数列表

            for step in range(self.buffer_size):  # 遍历缓冲区大小内的每个步骤
                # Sample actions  # 注释：采样动作
                values, actions, action_log_probs, rnn_states_actor, rnn_states_critic = self.collect(step)  # 收集数据

                # Obser reward and next obs  # 注释：观察奖励和下一个观测
                obs, rewards, dones, infos = self.envs.step(actions)  # 执行动作并获取环境反馈

                # Extra recorded information  # 注释：额外记录的信息
                for info in infos:  # 遍历信息列表
                    if 'heading_turn_counts' in info:  # 如果信息中包含航向转弯次数
                        heading_turns_list.append(info['heading_turn_counts'])  # 添加到航向转弯次数列表

                data = obs, actions, rewards, dones, action_log_probs, values, rnn_states_actor, rnn_states_critic  # 组装数据

                # insert data into buffer  # 注释：将数据插入缓冲区
                self.insert(data)  # 插入数据
                
            # 显示每个episode的简要进度
            if episode < 3 or episode % 10 == 0:
                logging.info(f"Episode {episode + 1}/{episodes} 完成, 步数: {(episode + 1) * self.buffer_size * self.n_rollout_threads}")

            # compute return and update network  # 注释：计算回报并更新网络
            self.compute()  # 计算回报
            train_infos = self.train()  # 训练并获取训练信息

            # post process  # 注释：后处理
            self.total_num_steps = (episode + 1) * self.buffer_size * self.n_rollout_threads  # 更新总步数

            # log information  # 注释：记录信息
            if episode % self.log_interval == 0 or episode < 5:  # 如果达到日志记录间隔或前5个回合
                end = time.time()  # 记录结束时间
                logging.info("\n Scenario {} Algo {} Exp {} updates {}/{} episodes, total num timesteps {}/{}, FPS {}.\n"
                             .format(self.all_args.scenario_name,  # 格式化日志信息
                                     self.algorithm_name,
                                     self.experiment_name,
                                     episode,
                                     episodes,
                                     self.total_num_steps,
                                     self.num_env_steps,
                                     int(self.total_num_steps / (end - start))))

                train_infos["average_episode_rewards"] = self.buffer.rewards.sum() / (self.buffer.masks == False).sum()  # 计算平均回合奖励
                logging.info("average episode rewards is {}".format(train_infos["average_episode_rewards"]))  # 记录平均回合奖励

                if len(heading_turns_list):  # 如果航向转弯次数列表非空
                    train_infos["average_heading_turns"] = np.mean(heading_turns_list)  # 计算平均航向转弯次数
                    logging.info("average heading turns is {}".format(train_infos["average_heading_turns"]))  # 记录平均航向转弯次数
                self.log_info(train_infos, self.total_num_steps)  # 记录训练信息

            # eval  # 注释：评估
            if episode % self.eval_interval == 0 and episode != 0 and self.use_eval:  # 如果达到评估间隔且不是第一回合且使用评估
                    self.eval(self.total_num_steps)  # 进行评估

            # save model  # 注释：保存模型
            if (episode % self.save_interval == 0) or (episode == episodes - 1):  # 如果达到保存间隔或最后一个回合
                self.save(episode)  # 保存模型

    def warmup(self):  # 定义预热方法
        # reset env  # 注释：重置环境
        obs = self.envs.reset()  # 重置环境并获取初始观测
        self.buffer.step = 0  # 重置缓冲区步数
        self.buffer.obs[0] = obs.copy()  # 复制初始观测到缓冲区

    @torch.no_grad()  # 使用torch.no_grad装饰器禁用梯度计算
    def collect(self, step):  # 定义收集数据方法，接收步数参数
        self.policy.prep_rollout()  # 准备策略网络进行rollout
        values, actions, action_log_probs, rnn_states_actor, rnn_states_critic \
            = self.policy.get_actions(np.concatenate(self.buffer.obs[step]),  # 获取动作及相关信息
                                      np.concatenate(self.buffer.rnn_states_actor[step]),
                                      np.concatenate(self.buffer.rnn_states_critic[step]),
                                      np.concatenate(self.buffer.masks[step]))
        # split parallel data [N*M, shape] => [N, M, shape]  # 注释：分割并行数据
        values = np.array(np.split(_t2n(values), self.n_rollout_threads))  # 分割价值数据
        actions = np.array(np.split(_t2n(actions), self.n_rollout_threads))  # 分割动作数据
        action_log_probs = np.array(np.split(_t2n(action_log_probs), self.n_rollout_threads))  # 分割动作对数概率数据
        rnn_states_actor = np.array(np.split(_t2n(rnn_states_actor), self.n_rollout_threads))  # 分割演员RNN状态数据
        rnn_states_critic = np.array(np.split(_t2n(rnn_states_critic), self.n_rollout_threads))  # 分割评论家RNN状态数据
        return values, actions, action_log_probs, rnn_states_actor, rnn_states_critic  # 返回收集的数据

    def insert(self, data: List[np.ndarray]):  # 定义插入数据方法，接收数据列表参数
        obs, actions, rewards, dones, action_log_probs, values, rnn_states_actor, rnn_states_critic = data  # 解包数据

        dones_env = np.all(dones.squeeze(axis=-1), axis=-1)  # 计算环境完成标志

        rnn_states_actor[dones_env == True] = np.zeros(((dones_env == True).sum(), *rnn_states_actor.shape[1:]), dtype=np.float32)  # 重置演员RNN状态
        rnn_states_critic[dones_env == True] = np.zeros(((dones_env == True).sum(), *rnn_states_critic.shape[1:]), dtype=np.float32)  # 重置评论家RNN状态

        masks = np.ones((self.n_rollout_threads, self.num_agents, 1), dtype=np.float32)  # 创建掩码
        masks[dones_env == True] = np.zeros(((dones_env == True).sum(), self.num_agents, 1), dtype=np.float32)  # 更新掩码

        self.buffer.insert(obs, actions, rewards, masks, action_log_probs, values, rnn_states_actor, rnn_states_critic)  # 插入数据到缓冲区

    @torch.no_grad()  # 使用torch.no_grad装饰器禁用梯度计算
    def eval(self, total_num_steps):  # 定义评估方法，接收总步数参数
        logging.info("\nStart evaluation...")  # 记录开始评估信息
        total_episodes, eval_episode_rewards = 0, []  # 初始化总回合数和评估回合奖励列表
        eval_cumulative_rewards = np.zeros((self.n_eval_rollout_threads, *self.buffer.rewards.shape[2:]), dtype=np.float32)  # 初始化累积奖励

        eval_obs = self.eval_envs.reset()  # 重置评估环境并获取初始观测
        eval_masks = np.ones((self.n_eval_rollout_threads, *self.buffer.masks.shape[2:]), dtype=np.float32)  # 创建评估掩码
        eval_rnn_states = np.zeros((self.n_eval_rollout_threads, *self.buffer.rnn_states_actor.shape[2:]), dtype=np.float32)  # 创建评估RNN状态

        self.timestamp = 0 # use for tacview real time render  # 注释：用于Tacview实时渲染的时间戳
        
        while total_episodes < self.eval_episodes:  # 当总回合数小于评估回合数时循环

            self.policy.prep_rollout()  # 准备策略网络进行rollout
            eval_actions, eval_rnn_states = self.policy.act(np.concatenate(eval_obs),  # 获取评估动作和RNN状态
                                                            np.concatenate(eval_rnn_states),
                                                            np.concatenate(eval_masks), deterministic=True)
            eval_actions = np.array(np.split(_t2n(eval_actions), self.n_eval_rollout_threads))  # 分割评估动作
            eval_rnn_states = np.array(np.split(_t2n(eval_rnn_states), self.n_eval_rollout_threads))  # 分割评估RNN状态

            # Obser reward and next obs  # 注释：观察奖励和下一个观测
            eval_obs, eval_rewards, eval_dones, eval_infos = self.eval_envs.step(eval_actions)  # 执行评估动作并获取环境反馈

             # real render with tacview  # 注释：使用Tacview进行实时渲染
            if self.render_mode == "real_time" and self.tacview:  # 如果渲染模式为实时且Tacview对象存在
                render_data = [f"#{self.timestamp:.2f}\n"]  # 创建渲染数据
                for sim in self.eval_envs.envs[0]._jsbsims.values():  # 遍历JSBSim仿真器
                    log_msg = sim.log()  # 获取日志消息
                    if log_msg is not None:  # 如果日志消息不为空
                        render_data.append(log_msg + "\n")  # 添加日志消息到渲染数据

                render_data_str = "".join(render_data)  # 合并渲染数据为字符串
                try:  # 尝试执行
                    self.tacview.send_data_to_client(render_data_str)  # 发送数据到客户端
                except Exception as e:  # 捕获异常
                    logging.error(f"Tacview rendering error: {e}")  # 记录错误日志
                    
            self.timestamp += 0.2   # step 0.2s  # 注释：时间戳增加0.2秒
            eval_cumulative_rewards += eval_rewards  # 累积奖励
            eval_dones_env = np.all(eval_dones.squeeze(axis=-1), axis=-1)  # 计算环境完成标志
            total_episodes += np.sum(eval_dones_env)  # 更新总回合数
            eval_episode_rewards.append(eval_cumulative_rewards[eval_dones_env == True])  # 添加回合奖励到列表
            eval_cumulative_rewards[eval_dones_env == True] = 0  # 重置已完成环境的累积奖励

            eval_masks = np.ones_like(eval_masks, dtype=np.float32)  # 创建新的评估掩码
            eval_masks[eval_dones_env == True] = np.zeros(((eval_dones_env == True).sum(), *eval_masks.shape[1:]), dtype=np.float32)  # 更新评估掩码
            eval_rnn_states[eval_dones_env == True] = np.zeros(((eval_dones_env == True).sum(), *eval_rnn_states.shape[1:]), dtype=np.float32)  # 重置已完成环境的RNN状态

        eval_infos = {}  # 初始化评估信息字典
        eval_infos['eval_average_episode_rewards'] = np.concatenate(eval_episode_rewards).mean(axis=1)  # 计算评估平均回合奖励
        logging.info(" eval average episode rewards: " + str(np.mean(eval_infos['eval_average_episode_rewards'])))  # 记录评估平均回合奖励
        self.log_info(eval_infos, total_num_steps)  # 记录评估信息
        logging.info("...End evaluation")  # 记录结束评估信息

    @torch.no_grad()  # 使用torch.no_grad装饰器禁用梯度计算
    def render(self):  # 定义渲染方法
        logging.info(f"\nStart render, render mode is {self.render_mode} ... ...")  # 记录开始渲染信息
        render_episode_rewards = 0  # 初始化渲染回合奖励
        render_obs = self.envs.reset()  # 重置环境并获取初始观测
        render_masks = np.ones((1, *self.buffer.masks.shape[2:]), dtype=np.float32)  # 创建渲染掩码
        render_rnn_states = np.zeros((1, *self.buffer.rnn_states_actor.shape[2:]), dtype=np.float32)  # 创建渲染RNN状态
        
        # 根据渲染模式进行初始渲染
        if self.render_mode in ["txt", "real_time"]:
            if self.render_mode == "real_time" and self.tacview:
                # 实时渲染模式，需要传递tacview对象
                self.envs.render(mode=self.render_mode, filepath=f'{self.run_dir}/{self.experiment_name}.txt.acmi', tacview=self.tacview)
            else:
                # 文本模式或其他模式
                self.envs.render(mode=self.render_mode, filepath=f'{self.run_dir}/{self.experiment_name}.txt.acmi')  # 渲染环境
        
        while True:  # 无限循环
            self.policy.prep_rollout()  # 准备策略网络进行rollout
            render_actions, render_rnn_states = self.policy.act(np.concatenate(render_obs),  # 获取渲染动作和RNN状态
                                                                np.concatenate(render_rnn_states),
                                                                np.concatenate(render_masks),
                                                                deterministic=True)
            render_actions = np.expand_dims(_t2n(render_actions), axis=0)  # 扩展渲染动作维度
            render_rnn_states = np.expand_dims(_t2n(render_rnn_states), axis=0)  # 扩展渲染RNN状态维度

            # Obser reward and next obs  # 注释：观察奖励和下一个观测
            render_obs, render_rewards, render_dones, render_infos = self.envs.step(render_actions)  # 执行渲染动作并获取环境反馈
            if self.use_selfplay:  # 如果使用自我对弈
                render_rewards = render_rewards[:, :self.num_agents // 2, ...]  # 只保留前半部分智能体的奖励
            render_episode_rewards += render_rewards  # 累积奖励
            
            # 根据渲染模式进行渲染
            if self.render_mode == "real_time" and self.tacview:
                # 实时渲染模式，需要传递tacview对象
                self.envs.render(mode=self.render_mode, filepath=f'{self.run_dir}/{self.experiment_name}.txt.acmi', tacview=self.tacview)
            elif self.render_mode == "txt":
                # 文本模式
                self.envs.render(mode='txt', filepath=f'{self.run_dir}/{self.experiment_name}.txt.acmi')  # 渲染环境
            
            if render_dones.all():  # 如果所有环境都完成
                break  # 退出循环
        render_infos = {}  # 初始化渲染信息字典
        render_infos['render_episode_reward'] = render_episode_rewards  # 保存渲染回合奖励
        logging.info("render episode reward of agent: " + str(render_infos['render_episode_reward']))  # 记录渲染回合奖励

    def save(self, episode):  # 定义保存方法，接收回合数参数
        policy_actor_state_dict = self.policy.actor.state_dict()  # 获取策略网络演员的状态字典
        torch.save(policy_actor_state_dict, str(self.save_dir) + '/actor_latest.pt')  # 保存演员网络权重
        policy_critic_state_dict = self.policy.critic.state_dict()  # 获取策略网络评论家的状态字典
        torch.save(policy_critic_state_dict, str(self.save_dir) + '/critic_latest.pt')  # 保存评论家网络权重
