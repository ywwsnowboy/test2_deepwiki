"""
# @Author: ywwsnowboy@outlook.com
# @Date: 2025-10-20 18:51:49
# @LastEditors: ywwsnowboy@outlook.com
# @LastEditTime: 2025-10-20 21:34:19
# @FilePath: /CloseAirCombat/algorithms/mappo/ppo_actor.py
# @Description: 
# @Input: 
# @Output: 
# @
# @Copyright (c) 2025 by ywwsnowboy@outlook.com, All Rights Reserved. 
"""
import torch  # 导入PyTorch深度学习框架
import torch.nn as nn  # 导入PyTorch神经网络模块

from ..utils.mlp import MLPBase  # 从上级目录的utils模块导入MLPBase多层感知机基类
from ..utils.gru import GRULayer  # 从上级目录的utils模块导入GRULayer GRU层
from ..utils.act import ACTLayer  # 从上级目录的utils模块导入ACTLayer动作层
from ..utils.utils import check  # 从上级目录的utils模块导入check检查函数


class PPOActor(nn.Module):  # 定义PPOActor类，继承自PyTorch的nn.Module
    def __init__(self, args, obs_space, act_space, device=torch.device("cpu")):  # 初始化方法，接收参数、观测空间、动作空间和设备
        super(PPOActor, self).__init__()  # 调用父类初始化方法
        # network config  # 网络配置部分
        self.gain = args.gain  # 获取动作层增益参数
        self.hidden_size = args.hidden_size  # 获取隐藏层大小参数
        self.act_hidden_size = args.act_hidden_size  # 获取动作层隐藏层大小参数
        self.activation_id = args.activation_id  # 获取激活函数ID参数
        self.use_feature_normalization = args.use_feature_normalization  # 获取是否使用特征归一化参数
        self.use_recurrent_policy = args.use_recurrent_policy  # 获取是否使用循环策略参数
        self.recurrent_hidden_size = args.recurrent_hidden_size  # 获取循环层隐藏层大小参数
        self.recurrent_hidden_layers = args.recurrent_hidden_layers  # 获取循环层隐藏层数量参数
        self.tpdv = dict(dtype=torch.float32, device=device)  # 设置张量属性字典，指定数据类型为float32
        # (1) feature extraction module  # (1) 特征提取模块
        self.base = MLPBase(obs_space, self.hidden_size, self.activation_id, self.use_feature_normalization)  # 创建MLP基础网络作为特征提取器
        # (2) rnn module  # (2) 循环神经网络模块
        input_size = self.base.output_size  # 获取基础网络输出大小作为RNN输入大小
        if self.use_recurrent_policy:  # 如果使用循环策略
            self.rnn = GRULayer(input_size, self.recurrent_hidden_size, self.recurrent_hidden_layers)  # 创建GRU层
            input_size = self.rnn.output_size  # 更新输入大小为RNN输出大小
        # (3) act module  # (3) 动作模块
        self.act = ACTLayer(act_space, input_size, self.act_hidden_size, self.activation_id, self.gain)  # 创建动作层

        self.to(device)  # 将模型移动到指定设备

    def forward(self, obs, rnn_states, masks, deterministic=False):  # 前向传播方法
        obs = check(obs).to(**self.tpdv)  # 检查观测数据并转换到指定设备
        rnn_states = check(rnn_states).to(**self.tpdv)  # 检查RNN状态并转换到指定设备
        masks = check(masks).to(**self.tpdv)  # 检查掩码并转换到指定设备

        actor_features = self.base(obs)  # 通过基础网络提取特征

        if self.use_recurrent_policy:  # 如果使用循环策略
            actor_features, rnn_states = self.rnn(actor_features, rnn_states, masks)  # 通过RNN层处理特征和状态

        actions, action_log_probs = self.act(actor_features, deterministic)  # 通过动作层获取动作和动作对数概率

        return actions, action_log_probs, rnn_states  # 返回动作、动作对数概率和RNN状态

    def evaluate_actions(self, obs, rnn_states, action, masks, active_masks=None):  # 动作评估方法
        obs = check(obs).to(**self.tpdv)  # 检查观测数据并转换到指定设备
        rnn_states = check(rnn_states).to(**self.tpdv)  # 检查RNN状态并转换到指定设备
        action = check(action).to(**self.tpdv)  # 检查动作数据并转换到指定设备
        masks = check(masks).to(**self.tpdv)  # 检查掩码并转换到指定设备

        if active_masks is not None:  # 如果存在活跃掩码
            active_masks = check(active_masks).to(**self.tpdv)  # 检查活跃掩码并转换到指定设备

        actor_features = self.base(obs)  # 通过基础网络提取特征

        if self.use_recurrent_policy:  # 如果使用循环策略
            actor_features, rnn_states = self.rnn(actor_features, rnn_states, masks)  # 通过RNN层处理特征和状态

        action_log_probs, dist_entropy = self.act.evaluate_actions(actor_features, action, active_masks)  # 评估动作，获取动作对数概率和分布熵

        return action_log_probs, dist_entropy  # 返回动作对数概率和分布熵
