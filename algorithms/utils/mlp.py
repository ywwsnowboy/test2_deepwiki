"""
# @Author: ywwsnowboy@outlook.com
# @Date: 2025-10-20 18:51:49
# @LastEditors: ywwsnowboy@outlook.com
# @LastEditTime: 2025-10-20 23:29:42
# @FilePath: /CloseAirCombat/algorithms/utils/mlp.py
# @Description: 
# @Input: 
# @Output: 
# @
# @Copyright (c) 2025 by ywwsnowboy@outlook.com, All Rights Reserved. 
"""
import torch  # 导入PyTorch库，用于张量计算和神经网络构建
import torch.nn as nn  # 导入PyTorch的神经网络模块
from .flatten import build_flattener  # 从当前包的flatten模块导入build_flattener函数，用于构建展平器


class MLPLayer(nn.Module):  # 定义MLP层类，继承自PyTorch的nn.Module
    def __init__(self, input_dim, hidden_size, activation_id):  # 初始化方法，接收输入维度、隐藏层大小和激活函数ID参数
        super(MLPLayer, self).__init__()  # 调用父类初始化方法
        self._size = [input_dim] + list(map(int, hidden_size.split(' ')))  # 构建网络层大小列表，包含输入层和各隐藏层
        self._hidden_layers = len(self._size) - 1  # 计算隐藏层数量（总层数减去输入层）
        active_func = [nn.Tanh(), nn.ReLU(), nn.LeakyReLU(), nn.ELU()][activation_id]  # 根据ID选择激活函数

        fc_h = []  # 创建空列表用于存储全连接层组件
        for j in range(len(self._size) - 1):  # 遍历每一层（除输入层外）
            fc_h += [  # 为每一层添加线性变换、激活函数和层归一化
                nn.Linear(self._size[j], self._size[j + 1]), active_func, nn.LayerNorm(self._size[j + 1])
            ]
        self.fc = nn.Sequential(*fc_h)  # 将所有层组件组合成一个顺序模型

    def forward(self, x: torch.Tensor):  # 前向传播方法，接收输入张量
        x = self.fc(x)  # 通过顺序模型进行前向传播
        return x  # 返回输出结果

    @property  # 定义属性装饰器
    def output_size(self) -> int:  # 定义输出大小属性方法，返回整数类型
        return self._size[-1]  # 返回最后一层的大小（输出维度）


# Feature extraction module  # 注释：特征提取模块
class MLPBase(nn.Module):  # 定义MLP基础类，继承自PyTorch的nn.Module
    def __init__(self, obs_space, hidden_size, activation_id, use_feature_normalization):  # 初始化方法，接收观测空间、隐藏层大小、激活函数ID和是否使用特征归一化参数
        super(MLPBase, self).__init__()  # 调用父类初始化方法
        self._hidden_size = hidden_size  # 保存隐藏层大小
        self._activation_id = activation_id  # 保存激活函数ID
        self._use_feature_normalization = use_feature_normalization  # 保存是否使用特征归一化标志

        self.obs_flattener = build_flattener(obs_space)  # 构建观测空间展平器
        input_dim = self.obs_flattener.size  # 获取展平后的输入维度
        if self._use_feature_normalization:  # 如果使用特征归一化
            self.feature_norm = nn.LayerNorm(input_dim)  # 创建层归一化层
        self.mlp = MLPLayer(input_dim, self._hidden_size, self._activation_id)  # 创建MLP层

    def forward(self, x: torch.Tensor):  # 前向传播方法，接收输入张量
        if self._use_feature_normalization:  # 如果使用特征归一化
            x = self.feature_norm(x)  # 对输入进行归一化处理
        x = self.mlp(x)  # 通过MLP层进行前向传播
        return x  # 返回输出结果

    @property  # 定义属性装饰器
    def output_size(self) -> int:  # 定义输出大小属性方法，返回整数类型
        return self.mlp.output_size  # 返回MLP层的输出大小
