"""
# @Author: ywwsnowboy@outlook.com
# @Date: 2025-10-20 18:51:49
# @LastEditors: ywwsnowboy@outlook.com
# @LastEditTime: 2025-10-20 21:50:13
# @FilePath: /CloseAirCombat/algorithms/ppo/ppo_trainer.py
# @Description: 
# @Input: 
# @Output: 
# @
# @Copyright (c) 2025 by ywwsnowboy@outlook.com, All Rights Reserved. 
"""
import torch  # 导入PyTorch库，用于张量计算和神经网络构建
import torch.nn as nn  # 导入PyTorch的神经网络模块
from typing import Union, List  # 从typing模块导入Union和List类型提示
from .ppo_policy import PPOPolicy  # 从当前目录导入PPOPolicy类，用于策略网络
from ..utils.buffer import ReplayBuffer  # 从utils模块导入ReplayBuffer类，用于经验回放
from ..utils.utils import check, get_gard_norm  # 从utils模块导入check和get_gard_norm函数


class PPOTrainer():  # 定义PPOTrainer类，用于训练PPO策略
    def __init__(self, args, device=torch.device("cpu")):  # 初始化方法，接收参数和设备

        self.device = device  # 保存设备信息
        self.tpdv = dict(dtype=torch.float32, device=device)  # 设置张量类型和设备
        # ppo config  # PPO配置
        self.ppo_epoch = args.ppo_epoch  # 获取PPO训练轮数
        self.clip_param = args.clip_param  # 获取裁剪参数
        self.use_clipped_value_loss = args.use_clipped_value_loss  # 获取是否使用裁剪价值损失
        self.num_mini_batch = args.num_mini_batch  # 获取小批量数量
        self.value_loss_coef = args.value_loss_coef  # 获取价值损失系数
        self.entropy_coef = args.entropy_coef  # 获取熵系数
        self.use_max_grad_norm = args.use_max_grad_norm  # 获取是否使用最大梯度范数裁剪
        self.max_grad_norm = args.max_grad_norm  # 获取最大梯度范数
        # rnn configs  # RNN配置
        self.use_recurrent_policy = args.use_recurrent_policy  # 获取是否使用循环策略
        self.data_chunk_length = args.data_chunk_length  # 获取数据块长度

    def ppo_update(self, policy: PPOPolicy, sample):  # PPO更新方法

        obs_batch, actions_batch, masks_batch, old_action_log_probs_batch, advantages_batch, \
            returns_batch, value_preds_batch, rnn_states_actor_batch, rnn_states_critic_batch = sample  # 解包样本数据

        old_action_log_probs_batch = check(old_action_log_probs_batch).to(**self.tpdv)  # 检查并转换旧动作对数概率到指定设备和类型
        advantages_batch = check(advantages_batch).to(**self.tpdv)  # 检查并转换优势函数到指定设备和类型
        returns_batch = check(returns_batch).to(**self.tpdv)  # 检查并转换回报到指定设备和类型
        value_preds_batch = check(value_preds_batch).to(**self.tpdv)  # 检查并转换预测价值到指定设备和类型

        # Reshape to do in a single forward pass for all steps  # 重塑以在单次前向传递中处理所有步骤
        values, action_log_probs, dist_entropy = policy.evaluate_actions(obs_batch,  # 通过策略评估动作
                                                                         rnn_states_actor_batch,
                                                                         rnn_states_critic_batch,
                                                                         actions_batch,
                                                                         masks_batch)

        # Obtain the loss function  # 获取损失函数
        ratio = torch.exp(action_log_probs - old_action_log_probs_batch)  # 计算概率比率
        surr1 = ratio * advantages_batch  # 计算第一个替代函数
        surr2 = torch.clamp(ratio, 1.0 - self.clip_param, 1.0 + self.clip_param) * advantages_batch  # 计算第二个替代函数（裁剪后的）
        policy_loss = torch.sum(torch.min(surr1, surr2), dim=-1, keepdim=True)  # 计算策略损失
        policy_loss = -policy_loss.mean()  # 取负号并计算均值

        if self.use_clipped_value_loss:  # 如果使用裁剪价值损失
            value_pred_clipped = value_preds_batch + (values - value_preds_batch).clamp(-self.clip_param, self.clip_param)  # 计算裁剪后的价值预测
            value_losses = (values - returns_batch).pow(2)  # 计算价值损失
            value_losses_clipped = (value_pred_clipped - returns_batch).pow(2)  # 计算裁剪后的价值损失
            value_loss = 0.5 * torch.max(value_losses, value_losses_clipped)  # 取最大值并乘以0.5
        else:  # 如果不使用裁剪价值损失
            value_loss = 0.5 * (returns_batch - values).pow(2)  # 计算价值损失
        value_loss = value_loss.mean()  # 计算价值损失均值

        policy_entropy_loss = -dist_entropy.mean()  # 计算策略熵损失

        loss = policy_loss + value_loss * self.value_loss_coef + policy_entropy_loss * self.entropy_coef  # 计算总损失

        # Optimize the loss function  # 优化损失函数
        policy.optimizer.zero_grad()  # 清零梯度
        loss.backward()  # 反向传播
        if self.use_max_grad_norm:  # 如果使用最大梯度范数裁剪
            actor_grad_norm = nn.utils.clip_grad_norm_(policy.actor.parameters(), self.max_grad_norm).item()  # 裁剪Actor梯度范数
            critic_grad_norm = nn.utils.clip_grad_norm_(policy.critic.parameters(), self.max_grad_norm).item()  # 裁剪Critic梯度范数
        else:  # 如果不使用最大梯度范数裁剪
            actor_grad_norm = get_gard_norm(policy.actor.parameters())  # 获取Actor梯度范数
            critic_grad_norm = get_gard_norm(policy.critic.parameters())  # 获取Critic梯度范数
        policy.optimizer.step()  # 更新参数

        return policy_loss, value_loss, policy_entropy_loss, ratio, actor_grad_norm, critic_grad_norm  # 返回损失和梯度范数

    def train(self, policy: PPOPolicy, buffer: Union[ReplayBuffer, List[ReplayBuffer]]):  # 训练方法
        train_info = {}  # 初始化训练信息字典
        train_info['value_loss'] = 0  # 初始化价值损失
        train_info['policy_loss'] = 0  # 初始化策略损失
        train_info['policy_entropy_loss'] = 0  # 初始化策略熵损失
        train_info['actor_grad_norm'] = 0  # 初始化Actor梯度范数
        train_info['critic_grad_norm'] = 0  # 初始化Critic梯度范数
        train_info['ratio'] = 0  # 初始化比率

        for _ in range(self.ppo_epoch):  # 遍历PPO训练轮数
            if self.use_recurrent_policy:  # 如果使用循环策略
                data_generator = ReplayBuffer.recurrent_generator(buffer, self.num_mini_batch, self.data_chunk_length)  # 生成循环数据
            else:  # 如果不使用循环策略
                raise NotImplementedError  # 抛出未实现错误

            for sample in data_generator:  # 遍历数据生成器

                policy_loss, value_loss, policy_entropy_loss, ratio, \
                    actor_grad_norm, critic_grad_norm = self.ppo_update(policy, sample)  # 更新PPO

                train_info['value_loss'] += value_loss.item()  # 累加价值损失
                train_info['policy_loss'] += policy_loss.item()  # 累加策略损失
                train_info['policy_entropy_loss'] += policy_entropy_loss.item()  # 累加策略熵损失
                train_info['actor_grad_norm'] += actor_grad_norm  # 累加Actor梯度范数
                train_info['critic_grad_norm'] += critic_grad_norm  # 累加Critic梯度范数
                train_info['ratio'] += ratio.mean().item()  # 累加比率

        num_updates = self.ppo_epoch * self.num_mini_batch  # 计算更新次数

        for k in train_info.keys():  # 遍历训练信息键
            train_info[k] /= num_updates  # 计算平均值

        return train_info  # 返回训练信息
