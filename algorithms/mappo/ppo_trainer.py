"""
# @Author: ywwsnowboy@outlook.com
# @Date: 2025-10-20 18:51:49
# @LastEditors: ywwsnowboy@outlook.com
# @LastEditTime: 2025-10-20 21:37:50
# @FilePath: /CloseAirCombat/algorithms/mappo/ppo_trainer.py
# @Description: 
# @Input: 
# @Output: 
# @
# @Copyright (c) 2025 by ywwsnowboy@outlook.com, All Rights Reserved. 
"""
import torch  # 导入PyTorch深度学习框架
import torch.nn as nn  # 导入PyTorch神经网络模块
import numpy as np  # 导入NumPy科学计算库
from typing import Union, List  # 从typing模块导入Union和List类型提示
from .ppo_policy import PPOPolicy  # 从当前目录导入PPOPolicy类
from ..utils.buffer import SharedReplayBuffer  # 从上级目录的utils模块导入SharedReplayBuffer共享经验回放缓冲区
from ..utils.utils import check, get_gard_norm  # 从上级目录的utils模块导入check数据检查函数和get_gard_norm梯度范数计算函数


class PPOTrainer():  # 定义PPOTrainer训练器类
    def __init__(self, args, device=torch.device("cpu")):  # 初始化方法，接收参数和设备

        self.device = device  # 保存设备信息
        self.tpdv = dict(dtype=torch.float32, device=device)  # 设置张量属性字典，指定数据类型为float32
        # ppo config  # PPO配置
        self.ppo_epoch = args.ppo_epoch  # 获取PPO训练轮数参数
        self.clip_param = args.clip_param  # 获取裁剪参数
        self.use_clipped_value_loss = args.use_clipped_value_loss  # 获取是否使用裁剪价值损失参数
        self.num_mini_batch = args.num_mini_batch  # 获取小批量数量参数
        self.value_loss_coef = args.value_loss_coef  # 获取价值损失系数参数
        self.entropy_coef = args.entropy_coef  # 获取熵系数参数
        self.use_max_grad_norm = args.use_max_grad_norm  # 获取是否使用最大梯度范数参数
        self.max_grad_norm = args.max_grad_norm  # 获取最大梯度范数参数
        # rnn configs  # RNN配置
        self.use_recurrent_policy = args.use_recurrent_policy  # 获取是否使用循环策略参数
        self.data_chunk_length = args.data_chunk_length  # 获取数据块长度参数

    def ppo_update(self, policy: PPOPolicy, sample):  # PPO更新方法，接收策略和样本数据

        obs_batch, share_obs_batch, actions_batch, masks_batch, active_masks_batch, old_action_log_probs_batch, advantages_batch, \
            returns_batch, value_preds_batch, rnn_states_actor_batch, rnn_states_critic_batch = sample  # 解包样本数据

        old_action_log_probs_batch = check(old_action_log_probs_batch).to(**self.tpdv)  # 检查旧动作对数概率并转换到指定设备
        advantages_batch = check(advantages_batch).to(**self.tpdv)  # 检查优势函数值并转换到指定设备
        returns_batch = check(returns_batch).to(**self.tpdv)  # 检查回报值并转换到指定设备
        value_preds_batch = check(value_preds_batch).to(**self.tpdv)  # 检查预测价值并转换到指定设备

        # Reshape to do in a single forward pass for all steps  # 重塑以在单次前向传播中处理所有步骤
        values, action_log_probs, dist_entropy = policy.evaluate_actions(share_obs_batch,  # 通过策略评估动作，获取状态价值、动作对数概率和分布熵
                                                                         obs_batch,  # 观测数据
                                                                         rnn_states_actor_batch,  # actor的RNN状态
                                                                         rnn_states_critic_batch,  # critic的RNN状态
                                                                         actions_batch,  # 动作数据
                                                                         masks_batch)  # 掩码数据

        # Obtain the loss function  # 获取损失函数
        ratio = torch.exp(action_log_probs - old_action_log_probs_batch)  # 计算新旧策略比率
        surr1 = ratio * advantages_batch  # 计算第一项替代函数
        surr2 = torch.clamp(ratio, 1.0 - self.clip_param, 1.0 + self.clip_param) * advantages_batch  # 计算第二项裁剪替代函数
        policy_loss = torch.sum(torch.min(surr1, surr2), dim=-1, keepdim=True)  # 计算策略损失
        policy_loss = -policy_loss.mean()  # 取负均值作为最终策略损失

        if self.use_clipped_value_loss:  # 如果使用裁剪价值损失
            value_pred_clipped = value_preds_batch + (values - value_preds_batch).clamp(-self.clip_param, self.clip_param)  # 计算裁剪后的价值预测
            value_losses = (values - returns_batch).pow(2)  # 计算价值损失
            value_losses_clipped = (value_pred_clipped - returns_batch).pow(2)  # 计算裁剪后的价值损失
            value_loss = 0.5 * torch.max(value_losses, value_losses_clipped)  # 取最大值作为价值损失
        else:  # 如果不使用裁剪价值损失
            value_loss = 0.5 * (returns_batch - values).pow(2)  # 计算价值损失
        value_loss = value_loss.mean()  # 取均值作为最终价值损失

        policy_entropy_loss = -dist_entropy.mean()  # 计算策略熵损失

        loss = policy_loss + value_loss * self.value_loss_coef + policy_entropy_loss * self.entropy_coef  # 计算总损失

        # Optimize the loss function  # 优化损失函数
        policy.optimizer.zero_grad()  # 清零优化器梯度
        loss.backward()  # 反向传播计算梯度
        if self.use_max_grad_norm:  # 如果使用最大梯度范数
            actor_grad_norm = nn.utils.clip_grad_norm_(policy.actor.parameters(), self.max_grad_norm).item()  # 裁剪actor梯度范数
            critic_grad_norm = nn.utils.clip_grad_norm_(policy.critic.parameters(), self.max_grad_norm).item()  # 裁剪critic梯度范数
        else:  # 如果不使用最大梯度范数
            actor_grad_norm = get_gard_norm(policy.actor.parameters())  # 计算actor梯度范数
            critic_grad_norm = get_gard_norm(policy.critic.parameters())  # 计算critic梯度范数
        policy.optimizer.step()  # 执行优化步骤

        return policy_loss, value_loss, policy_entropy_loss, ratio, actor_grad_norm, critic_grad_norm  # 返回策略损失、价值损失、策略熵损失、比率、actor梯度范数和critic梯度范数

    def train(self, policy: PPOPolicy, buffer: SharedReplayBuffer):  # 训练方法，接收策略和缓冲区
        train_info = {}  # 初始化训练信息字典
        train_info['value_loss'] = 0  # 初始化价值损失
        train_info['policy_loss'] = 0  # 初始化策略损失
        train_info['policy_entropy_loss'] = 0  # 初始化策略熵损失
        train_info['actor_grad_norm'] = 0  # 初始化actor梯度范数
        train_info['critic_grad_norm'] = 0  # 初始化critic梯度范数
        train_info['ratio'] = 0  # 初始化比率

        for _ in range(self.ppo_epoch):  # 遍历PPO训练轮数
            if self.use_recurrent_policy:  # 如果使用循环策略
                data_generator = buffer.recurrent_generator(buffer.advantages, self.num_mini_batch, self.data_chunk_length)  # 生成循环数据
            else:  # 如果不使用循环策略
                raise NotImplementedError  # 抛出未实现错误

            for sample in data_generator:  # 遍历数据生成器

                policy_loss, value_loss, policy_entropy_loss, ratio, \
                    actor_grad_norm, critic_grad_norm = self.ppo_update(policy, sample)  # 执行PPO更新

                train_info['value_loss'] += value_loss.item()  # 累加价值损失
                train_info['policy_loss'] += policy_loss.item()  # 累加策略损失
                train_info['policy_entropy_loss'] += policy_entropy_loss.item()  # 累加策略熵损失
                train_info['actor_grad_norm'] += actor_grad_norm  # 累加actor梯度范数
                train_info['critic_grad_norm'] += critic_grad_norm  # 累加critic梯度范数
                train_info['ratio'] += ratio.mean().item()  # 累加比率均值

        num_updates = self.ppo_epoch * self.num_mini_batch  # 计算更新次数

        for k in train_info.keys():  # 遍历训练信息键
            train_info[k] /= num_updates  # 计算平均值

        return train_info  # 返回训练信息
