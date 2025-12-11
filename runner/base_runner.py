"""
# @Author: ywwsnowboy@outlook.com
# @Date: 2025-10-20 18:51:49
# @LastEditors: ywwsnowboy@outlook.com
# @LastEditTime: 2025-10-21 11:06:40
# @FilePath: /CloseAirCombat/runner/base_runner.py
# @Description: 
# @Input: 
# @Output: 
# @
# @Copyright (c) 2025 by ywwsnowboy@outlook.com, All Rights Reserved. 
"""
import os  # 导入操作系统接口模块
import sys  # 导入系统特定的参数和函数模块
import wandb  # 导入Weights and Biases实验跟踪工具
import torch  # 导入PyTorch深度学习框架
import numpy as np  # 导入NumPy数值计算库
sys.path.append(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))  # 将项目根目录添加到Python路径中
from algorithms.utils.buffer import ReplayBuffer  # 从算法工具模块导入经验回放缓冲区类
import logging  # 导入日志模块

def _t2n(x):  # 定义张量转numpy数组的辅助函数
    return x.detach().cpu().numpy()  # 将张量从GPU移动到CPU并转换为numpy数组


class Runner(object):  # 定义Runner基类
    def __init__(self, config):  # 初始化方法，接收配置参数

        self.all_args = config['all_args']  # 保存所有命令行参数
        self.envs = config['envs']  # 保存训练环境
        self.eval_envs = config['eval_envs']  # 保存评估环境
        self.device = config['device']  # 保存设备信息（CPU或GPU）
        self.render_mode = config['render_mode']  # 保存渲染模式
        
        # Tacview render obj  # 注释：Tacview渲染对象
        self.tacview = None  # 初始化Tacview渲染对象为None
        if self.render_mode == "real_time":  # 如果渲染模式为实时渲染
            from runner.tacview import Tacview  # 导入Tacview类
            self.tacview = Tacview()  # 创建Tacview实例

        # parameters  # 注释：参数设置
        self.env_name = self.all_args.env_name  # 保存环境名称
        self.algorithm_name = self.all_args.algorithm_name  # 保存算法名称
        self.experiment_name = self.all_args.experiment_name  # 保存实验名称
        self.num_env_steps = int(self.all_args.num_env_steps)  # 保存环境步数
        self.n_rollout_threads = self.all_args.n_rollout_threads  # 保存rollout线程数
        self.n_eval_rollout_threads = self.all_args.n_eval_rollout_threads  # 保存评估rollout线程数
        self.buffer_size = self.all_args.buffer_size  # 保存缓冲区大小
        self.use_wandb = self.all_args.use_wandb  # 保存是否使用wandb的标志

        # interval  # 注释：间隔设置
        self.save_interval = self.all_args.save_interval  # 保存模型保存间隔
        self.log_interval = self.all_args.log_interval  # 保存日志记录间隔
        self.use_eval = self.all_args.use_eval  # 保存是否使用评估的标志
        self.eval_interval = self.all_args.eval_interval  # 保存评估间隔
        self.eval_episodes = self.all_args.eval_episodes  # 保存评估回合数

        # dir  # 注释：目录设置
        self.model_dir = self.all_args.model_dir  # 保存模型目录
        self.run_dir = config["run_dir"]  # 保存运行目录
        if self.use_wandb:  # 如果使用wandb
            self.save_dir = str(wandb.run.dir)  # 保存目录设置为wandb运行目录
        else:  # 否则
            self.save_dir = str(self.run_dir)  # 保存目录设置为运行目录
            if not os.path.exists(self.save_dir):  # 如果保存目录不存在
                os.makedirs(self.save_dir)  # 创建保存目录

        self.load()  # 调用加载方法

    def load(self):  # 定义加载方法
        # algorithm  # 注释：算法设置
        if self.algorithm_name == "ppo":  # 如果算法名称为ppo
            from ..algorithms.ppo.ppo_trainer import PPOTrainer as Trainer  # 从ppo算法模块导入PPOTrainer类并重命名为Trainer
            from ..algorithms.ppo.ppo_policy import PPOPolicy as Policy  # 从ppo算法模块导入PPOPolicy类并重命名为Policy
        else:  # 否则
            raise NotImplementedError  # 抛出未实现错误
        self.policy = Policy(self.all_args,  # 创建策略实例
                             self.envs.observation_space,  # 观测空间
                             self.envs.action_space,  # 动作空间
                             device=self.device)  # 设备
        self.trainer = Trainer(self.all_args, self.policy, device=self.device)  # 创建训练器实例

        # buffer  # 注释：缓冲区设置
        self.buffer = ReplayBuffer(self.all_args,  # 创建经验回放缓冲区实例
                                   self.envs.observation_space,  # 观测空间
                                   self.envs.action_space)  # 动作空间

        if self.model_dir is not None:  # 如果模型目录不为空
            self.restore()  # 调用恢复方法

    def run(self):  # 定义运行方法
        raise NotImplementedError  # 抛出未实现错误

    def warmup(self):  # 定义预热方法
        raise NotImplementedError  # 抛出未实现错误

    def collect(self, step):  # 定义收集数据方法，接收步数参数
        raise NotImplementedError  # 抛出未实现错误

    def rollout(self):  # 定义rollout方法
        raise NotImplementedError  # 抛出未实现错误

    @torch.no_grad()  # 使用torch.no_grad装饰器禁用梯度计算
    def compute(self):  # 定义计算方法
        self.policy.prep_rollout()  # 准备策略网络进行rollout
        next_values = self.policy.get_values(np.concatenate(self.buffer.obs[-1]),  # 获取下一个状态的价值
                                             np.concatenate(self.buffer.rnn_states_critic[-1]),  # RNN状态
                                             np.concatenate(self.buffer.masks[-1]))  # 掩码
        next_values = np.array(np.split(_t2n(next_values), self.buffer.n_rollout_threads))  # 将下一个状态价值拆分为多个线程
        self.buffer.compute_returns(next_values)  # 计算回报

    def train(self):  # 定义训练方法
        self.policy.prep_training()  # 准备策略网络进行训练
        train_infos = self.trainer.train(self.policy, self.buffer)  # 使用训练器进行训练
        self.buffer.after_update()  # 更新缓冲区
        return train_infos  # 返回训练信息

    def save(self):  # 定义保存方法
        policy_actor = self.policy.actor  # 获取策略网络的actor
        torch.save(policy_actor.state_dict(), str(self.save_dir) + "/actor_latest.pt")  # 保存actor网络权重
        policy_critic = self.policy.critic  # 获取策略网络的critic
        torch.save(policy_critic.state_dict(), str(self.save_dir) + "/critic_latest.pt")  # 保存critic网络权重

    def restore(self):  # 定义恢复方法
        policy_actor_state_dict = torch.load(str(self.model_dir) + '/actor_latest.pt')  # 加载actor网络权重
        self.policy.actor.load_state_dict(policy_actor_state_dict)  # 恢复actor网络权重
        policy_critic_state_dict = torch.load(str(self.model_dir) + '/critic_latest.pt')  # 加载critic网络权重
        self.policy.critic.load_state_dict(policy_critic_state_dict)  # 恢复critic网络权重

    def log_info(self, infos, total_num_steps):  # 定义日志记录方法，接收信息和总步数参数
        if self.use_wandb:  # 如果使用wandb
            for k, v in infos.items():  # 遍历信息字典
                wandb.log({k: v}, step=total_num_steps)  # 记录日志到wandb
        else:  # 否则
            pass  # 什么都不做
        
    def render_with_tacview(self, data):  # 定义Tacview渲染方法，接收数据参数
        """
        Send data to Tacview for real-time rendering.  # 注释：发送数据到Tacview进行实时渲染
        :param data: The data to be rendered, which can be a string or a specific structure.  # 注释：要渲染的数据，可以是字符串或特定结构
        """
        if self.tacview:  # 如果Tacview对象存在
            try:  # 尝试执行
                self.tacview.send_data_to_client(data)  # 发送数据到客户端
            except Exception as e:  # 捕获异常
                logging.error(f"Tacview rendering error: {e}")  # 记录错误日志
