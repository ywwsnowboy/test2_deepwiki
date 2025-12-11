"""
# @Author: ywwsnowboy@outlook.com
# @Date: 2025-10-20 18:51:49
# @LastEditors: ywwsnowboy@outlook.com
# @LastEditTime: 2025-10-20 21:40:33
# @FilePath: /CloseAirCombat/algorithms/ppo/ppo_critic.py
# @Description: 
# @Input: 
# @Output: 
# @
# @Copyright (c) 2025 by ywwsnowboy@outlook.com, All Rights Reserved. 
"""
import torch  # 导入PyTorch库，用于张量计算和神经网络构建
import torch.nn as nn  # 导入PyTorch的神经网络模块

from ..utils.mlp import MLPBase, MLPLayer  # 从utils模块导入MLPBase和MLPLayer类，用于特征提取和价值网络
from ..utils.gru import GRULayer  # 从utils模块导入GRULayer类，用于循环神经网络层
from ..utils.utils import check  # 从utils模块导入check函数，用于数据检查和转换


class PPOCritic(nn.Module):  # 定义PPOCritic类，继承自PyTorch的nn.Module
    def __init__(self, args, obs_space, device=torch.device("cpu")):  # 初始化方法，接收参数、观测空间和设备
        super(PPOCritic, self).__init__()  # 调用父类初始化方法
        # network config  # 网络配置部分
        self.hidden_size = args.hidden_size  # 获取隐藏层大小
        self.act_hidden_size = args.act_hidden_size  # 获取动作层隐藏层大小
        self.activation_id = args.activation_id  # 获取激活函数ID
        self.use_feature_normalization = args.use_feature_normalization  # 获取是否使用特征归一化
        self.use_recurrent_policy = args.use_recurrent_policy  # 获取是否使用循环策略
        self.recurrent_hidden_size = args.recurrent_hidden_size  # 获取循环层隐藏大小
        self.recurrent_hidden_layers = args.recurrent_hidden_layers  # 获取循环层隐藏层数
        self.tpdv = dict(dtype=torch.float32, device=device)  # 设置张量类型和设备
        # (1) feature extraction module  # (1) 特征提取模块
        self.base = MLPBase(obs_space, self.hidden_size, self.activation_id, self.use_feature_normalization)  # 创建MLP基础网络用于特征提取
        # (2) rnn module  # (2) 循环神经网络模块
        input_size = self.base.output_size  # 获取基础网络输出大小作为RNN输入大小
        if self.use_recurrent_policy:  # 如果使用循环策略
            self.rnn = GRULayer(input_size, self.recurrent_hidden_size, self.recurrent_hidden_layers)  # 创建GRU层
            input_size = self.rnn.output_size  # 更新输入大小为RNN输出大小
        # (3) value module  # (3) 价值模块
        if len(self.act_hidden_size) > 0:  # 如果动作隐藏层大小列表不为空
            self.mlp = MLPLayer(input_size, self.act_hidden_size, self.activation_id)  # 创建MLP层用于价值计算
        self.value_out = nn.Linear(input_size, 1)  # 创建线性层输出价值

        self.to(device)  # 将模型移动到指定设备

    def forward(self, obs, rnn_states, masks):  # 前向传播方法
        obs = check(obs).to(**self.tpdv)  # 检查并转换观测数据到指定设备和类型
        rnn_states = check(rnn_states).to(**self.tpdv)  # 检查并转换RNN状态到指定设备和类型
        masks = check(masks).to(**self.tpdv)  # 检查并转换掩码到指定设备和类型

        critic_features = self.base(obs)  # 通过基础网络提取特征

        if self.use_recurrent_policy:  # 如果使用循环策略
            critic_features, rnn_states = self.rnn(critic_features, rnn_states, masks)  # 通过RNN层处理特征

        if len(self.act_hidden_size) > 0:  # 如果有额外的MLP层
            critic_features = self.mlp(critic_features)  # 通过MLP层进一步处理特征

        values = self.value_out(critic_features)  # 通过线性层输出价值

        return values, rnn_states  # 返回价值和RNN状态
