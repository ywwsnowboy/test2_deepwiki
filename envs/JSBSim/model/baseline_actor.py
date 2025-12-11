"""
# @Author: ywwsnowboy@outlook.com
# @Date: 2025-10-20 18:51:49
# @LastEditors: ywwsnowboy@outlook.com
# @LastEditTime: 2025-10-21 09:51:43
# @FilePath: /CloseAirCombat/envs/JSBSim/model/baseline_actor.py
# @Description: 
# @Input: 
# @Output: 
# @
# @Copyright (c) 2025 by ywwsnowboy@outlook.com, All Rights Reserved. 
"""
import torch  # 导入PyTorch库，用于张量计算和深度学习操作
import torch.nn as nn  # 导入PyTorch神经网络模块
import torch.nn.functional as F  # 导入PyTorch函数式API
import numpy as np  # 导入NumPy库，用于数值计算


def check(input):  # 定义检查函数，用于将NumPy数组转换为PyTorch张量
    output = torch.from_numpy(input) if type(input) == np.ndarray else input  # 如果输入是NumPy数组则转换为PyTorch张量，否则直接返回
    return output  # 返回转换后的结果


class MLPLayer(nn.Module):  # 定义MLP层类，继承自PyTorch的nn.Module
    def __init__(self, input_dim, hidden_size) -> None:  # 初始化函数，接收输入维度和隐藏层大小
        super().__init__()  # 调用父类初始化函数
        self._size = [input_dim] + list(map(int, hidden_size.split(' ')))  # 将输入维度和隐藏层大小组合成一个列表
        self._hidden_layers = len(self._size) - 1  # 计算隐藏层数量
        active_func = nn.ReLU()  # 定义激活函数为ReLU

        fc_h = []  # 初始化全连接层列表
        for j in range(len(self._size) - 1):  # 遍历每一层
            fc_h += [  # 添加线性层、激活函数和层归一化
                nn.Linear(self._size[j], self._size[j + 1]), active_func, nn.LayerNorm(self._size[j + 1])
            ]
        self.fc = nn.Sequential(*fc_h)  # 将所有层组合成一个顺序模型

    def forward(self, x):  # 前向传播函数
        x = self.fc(x)  # 通过全连接层
        return x  # 返回结果


class MLPBase(nn.Module):  # 定义MLP基础类，继承自PyTorch的nn.Module
    def __init__(self, input_dim, hidden_size):  # 初始化函数，接收输入维度和隐藏层大小
        super().__init__()  # 调用父类初始化函数
        self.mlp = MLPLayer(input_dim, hidden_size)  # 创建MLP层实例

    def forward(self, x):  # 前向传播函数
        x = self.mlp(x)  # 通过MLP层
        return x  # 返回结果


class GRULayer(nn.Module):  # 定义GRU层类，继承自PyTorch的nn.Module
    def __init__(self, input_size, hidden_size, num_layers):  # 初始化函数，接收输入大小、隐藏层大小和层数
        super().__init__()  # 调用父类初始化函数
        self.gru = nn.GRU(input_size=input_size,  # 创建GRU层
                          hidden_size=hidden_size,
                          num_layers=num_layers)
        # NOTE: self.gru(x, hxs) needs x=[T, N, input_size] and hxs=[L, N, hidden_size]
        self.norm = nn.LayerNorm(hidden_size)  # 创建层归一化实例

    def forward(self, x: F.Tensor, hxs: F.Tensor):  # 前向传播函数，接收输入张量和隐藏状态
        # x=[N, input_size], hxs=[N, L, hidden_size]
        x, hxs = self.gru(x.unsqueeze(0), hxs.transpose(0, 1).contiguous())  # 通过GRU层，调整维度以匹配GRU输入要求
        x = x.squeeze(0)            # [1, N, input_size] => [N, input_size]  # 压缩第0维
        hxs = hxs.transpose(0, 1)   # [L, N, hidden_size] => [N, L, hidden_size]  # 调整隐藏状态维度
        x = self.norm(x)  # 对输出进行层归一化
        return x, hxs  # 返回输出和隐藏状态


class Categorical(nn.Module):  # 定义分类类，继承自PyTorch的nn.Module
    def __init__(self, input_dim, output_dim):  # 初始化函数，接收输入维度和输出维度
        super(Categorical, self).__init__()  # 调用父类初始化函数
        self.logits_net = nn.Linear(input_dim, output_dim)  # 创建线性层用于生成logits

    def forward(self, x):  # 前向传播函数
        logits = self.logits_net(x)  # 通过线性层得到logits
        return torch.distributions.Categorical(logits=logits).probs.argmax(dim=-1, keepdim=True)  # 根据logits生成分类分布，并返回概率最大的类别索引


class ACTLayer(nn.Module):  # 定义动作层类，继承自PyTorch的nn.Module
    def __init__(self, input_dim, action_dims, use_mlp_actlayer=False):  # 初始化函数，接收输入维度、动作维度和是否使用MLP动作层的标志
        super(ACTLayer, self).__init__()  # 调用父类初始化函数
        self._mlp_actlayer = use_mlp_actlayer  # 保存是否使用MLP动作层的标志
        if self._mlp_actlayer:  # 如果使用MLP动作层
            self.mlp = MLPLayer(128, '128 128')  # 创建MLP层实例
        action_outs = []  # 初始化动作输出列表
        for action_dim in action_dims:  # 遍历每个动作维度
            action_outs.append(Categorical(input_dim, action_dim))  # 添加分类器实例到列表
        self.action_outs = nn.ModuleList(action_outs)  # 将动作输出列表转换为PyTorch模块列表

    def forward(self, x):  # 前向传播函数
        if self._mlp_actlayer:  # 如果使用MLP动作层
            x = self.mlp(x)  # 通过MLP层
        actions = []  # 初始化动作列表
        for action_out in self.action_outs:  # 遍历每个动作输出模块
            action = action_out(x)  # 获取动作
            actions.append(action)  # 添加到动作列表
        actions = torch.cat(actions, dim=-1)  # 拼接所有动作
        return actions  # 返回动作


class BaselineActor(nn.Module):  # 定义基础演员类，继承自PyTorch的nn.Module
    def __init__(self, input_dim=12, use_mlp_actlayer=False) -> None:  # 初始化函数，接收输入维度和是否使用MLP动作层的标志
        super().__init__()  # 调用父类初始化函数
        self.tpdv = dict(dtype=torch.float32, device=torch.device('cpu'))  # 定义张量属性字典
        self.base = MLPBase(input_dim, '128 128')  # 创建MLP基础实例
        self.rnn = GRULayer(128, 128, 1)  # 创建GRU层实例
        self.act = ACTLayer(128, [41, 41, 41, 30], use_mlp_actlayer)  # 创建动作层实例
        self.to(torch.device('cpu'))  # 将模型移动到CPU设备

    def check(self, input):  # 定义检查函数
        output = torch.from_numpy(input) if type(input) == np.ndarray else input  # 如果输入是NumPy数组则转换为PyTorch张量，否则直接返回
        return output  # 返回转换后的结果

    def forward(self, obs, rnn_states):  # 前向传播函数，接收观测值和RNN状态
        x = check(obs).to(**self.tpdv)  # 检查并转换观测值，并设置张量属性
        h_s = check(rnn_states).to(**self.tpdv)  # 检查并转换RNN状态，并设置张量属性
        x = self.base(x)  # 通过基础MLP层
        x, h_s = self.rnn(x, h_s)  # 通过RNN层
        actions = self.act(x)  # 通过动作层
        return actions, h_s  # 返回动作和隐藏状态
