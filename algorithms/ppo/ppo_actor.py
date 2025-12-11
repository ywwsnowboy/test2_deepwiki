"""
# @Author: ywwsnowboy@outlook.com
# @Date: 2025-10-20 18:51:49
# @LastEditors: ywwsnowboy@outlook.com
# @LastEditTime: 2025-10-20 21:39:32
# @FilePath: /CloseAirCombat/algorithms/ppo/ppo_actor.py
# @Description: 
# @Input: 
# @Output: 
# @
# @Copyright (c) 2025 by ywwsnowboy@outlook.com, All Rights Reserved. 
"""
import torch  # 导入PyTorch库，用于张量计算和神经网络构建
import torch.nn as nn  # 导入PyTorch的神经网络模块

from ..utils.mlp import MLPBase  # 从utils模块导入MLPBase类，用于特征提取
from ..utils.gru import GRULayer  # 从utils模块导入GRULayer类，用于循环神经网络层
from ..utils.act import ACTLayer  # 从utils模块导入ACTLayer类，用于动作选择层
from ..utils.utils import check  # 从utils模块导入check函数，用于数据检查和转换


class PPOActor(nn.Module):  # 定义PPOActor类，继承自PyTorch的nn.Module
    def __init__(self, args, obs_space, act_space, device=torch.device("cpu")):  # 初始化方法，接收参数、观测空间、动作空间和设备
        super(PPOActor, self).__init__()  # 调用父类初始化方法
        # network config  # 网络配置部分
        self.gain = args.gain  # 获取动作层的增益参数
        self.hidden_size = args.hidden_size  # 获取隐藏层大小
        self.act_hidden_size = args.act_hidden_size  # 获取动作层隐藏层大小
        self.activation_id = args.activation_id  # 获取激活函数ID
        self.use_feature_normalization = args.use_feature_normalization  # 获取是否使用特征归一化
        self.use_recurrent_policy = args.use_recurrent_policy  # 获取是否使用循环策略
        self.recurrent_hidden_size = args.recurrent_hidden_size  # 获取循环层隐藏大小
        self.recurrent_hidden_layers = args.recurrent_hidden_layers  # 获取循环层隐藏层数
        self.tpdv = dict(dtype=torch.float32, device=device)  # 设置张量类型和设备
        self.use_prior = args.use_prior  # 获取是否使用先验知识
        # (1) feature extraction module  # (1) 特征提取模块
        self.base = MLPBase(obs_space, self.hidden_size, self.activation_id, self.use_feature_normalization)  # 创建MLP基础网络用于特征提取
        # (2) rnn module  # (2) 循环神经网络模块
        input_size = self.base.output_size  # 获取基础网络输出大小作为RNN输入大小
        if self.use_recurrent_policy:  # 如果使用循环策略
            self.rnn = GRULayer(input_size, self.recurrent_hidden_size, self.recurrent_hidden_layers)  # 创建GRU层
            input_size = self.rnn.output_size  # 更新输入大小为RNN输出大小
        # (3) act module  # (3) 动作模块
        self.act = ACTLayer(act_space, input_size, self.act_hidden_size, self.activation_id, self.gain)  # 创建动作层

        self.to(device)  # 将模型移动到指定设备

    def forward(self, obs, rnn_states, masks, deterministic=False):  # 前向传播方法
        obs = check(obs).to(**self.tpdv)  # 检查并转换观测数据到指定设备和类型
        rnn_states = check(rnn_states).to(**self.tpdv)  # 检查并转换RNN状态到指定设备和类型
        masks = check(masks).to(**self.tpdv)  # 检查并转换掩码到指定设备和类型
        if self.use_prior:  # 如果使用先验知识
            # prior knowledage for controling shoot missile  # 控制导弹发射的先验知识
            attack_angle = torch.rad2deg(obs[:, 11]) # unit degree  # 将攻击角度从弧度转换为度
            distance = obs[:, 13] * 10000 # unit m  # 将距离转换为米
            alpha0 = torch.full(size=(obs.shape[0],1), fill_value=3).to(**self.tpdv)  # 创建alpha0参数张量
            beta0 = torch.full(size=(obs.shape[0],1), fill_value=10).to(**self.tpdv)  # 创建beta0参数张量
            alpha0[distance<=12000] = 6  # 根据距离调整alpha0参数
            alpha0[distance<=8000] = 10  # 根据距离调整alpha0参数
            beta0[attack_angle<=45] = 6  # 根据攻击角度调整beta0参数
            beta0[attack_angle<=22.5] = 3  # 根据攻击角度调整beta0参数

        actor_features = self.base(obs)  # 通过基础网络提取特征

        if self.use_recurrent_policy:  # 如果使用循环策略
            actor_features, rnn_states = self.rnn(actor_features, rnn_states, masks)  # 通过RNN层处理特征

        if self.use_prior:  # 如果使用先验知识
            actions, action_log_probs = self.act(actor_features, deterministic, alpha0=alpha0, beta0=beta0)  # 使用先验知识选择动作
        else:  # 如果不使用先验知识
            actions, action_log_probs = self.act(actor_features, deterministic)  # 直接选择动作

        return actions, action_log_probs, rnn_states  # 返回动作、动作对数概率和RNN状态

    def evaluate_actions(self, obs, rnn_states, action, masks, active_masks=None):  # 动作评估方法
        obs = check(obs).to(**self.tpdv)  # 检查并转换观测数据到指定设备和类型
        rnn_states = check(rnn_states).to(**self.tpdv)  # 检查并转换RNN状态到指定设备和类型
        action = check(action).to(**self.tpdv)  # 检查并转换动作数据到指定设备和类型
        masks = check(masks).to(**self.tpdv)  # 检查并转换掩码到指定设备和类型
        if self.use_prior:  # 如果使用先验知识
            # prior knowledage for controling shoot missile  # 控制导弹发射的先验知识
            attack_angle = torch.rad2deg(obs[:, 11]) # unit degree  # 将攻击角度从弧度转换为度
            distance = obs[:, 13] * 10000 # unit m  # 将距离转换为米
            alpha0 = torch.full(size=(obs.shape[0], 1), fill_value=3).to(**self.tpdv)  # 创建alpha0参数张量
            beta0 = torch.full(size=(obs.shape[0], 1), fill_value=10).to(**self.tpdv)  # 创建beta0参数张量
            alpha0[distance<=12000] = 6  # 根据距离调整alpha0参数
            alpha0[distance<=8000] = 10  # 根据距离调整alpha0参数
            beta0[attack_angle<=45] = 6  # 根据攻击角度调整beta0参数
            beta0[attack_angle<=22.5] = 3  # 根据攻击角度调整beta0参数

        if active_masks is not None:  # 如果存在活跃掩码
            active_masks = check(active_masks).to(**self.tpdv)  # 检查并转换活跃掩码到指定设备和类型

        actor_features = self.base(obs)  # 通过基础网络提取特征

        if self.use_recurrent_policy:  # 如果使用循环策略
            actor_features, rnn_states = self.rnn(actor_features, rnn_states, masks)  # 通过RNN层处理特征

        if self.use_prior:  # 如果使用先验知识
            action_log_probs, dist_entropy = self.act.evaluate_actions(actor_features, action, active_masks, alpha0=alpha0, beta0=beta0)  # 使用先验知识评估动作
        else:  # 如果不使用先验知识
            action_log_probs, dist_entropy = self.act.evaluate_actions(actor_features, action, active_masks)  # 直接评估动作

        return action_log_probs, dist_entropy  # 返回动作对数概率和分布熵
