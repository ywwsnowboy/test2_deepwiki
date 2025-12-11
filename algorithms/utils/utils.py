"""
# @Author: ywwsnowboy@outlook.com
# @Date: 2025-10-20 18:51:49
# @LastEditors: ywwsnowboy@outlook.com
# @LastEditTime: 2025-10-20 23:31:19
# @FilePath: /CloseAirCombat/algorithms/utils/utils.py
# @Description: 
# @Input: 
# @Output: 
# @
# @Copyright (c) 2025 by ywwsnowboy@outlook.com, All Rights Reserved. 
"""
import copy  # 导入copy模块，用于深度复制对象
import math  # 导入math模块，用于数学运算

import gymnasium as gym  # 导入gymnasium库，用于强化学习环境接口
import numpy as np  # 导入numpy库，用于数值计算
import torch  # 导入PyTorch库，用于张量计算和神经网络
import torch.nn as nn  # 导入PyTorch的神经网络模块


def check(input):  # 定义检查函数，用于将输入转换为torch张量
    output = torch.from_numpy(input) if type(input) == np.ndarray else input  # 如果输入是numpy数组则转换为torch张量，否则直接返回
    return output  # 返回转换后的结果


def get_shape_from_space(space):  # 定义从空间获取形状的函数，接收gym空间对象
    if isinstance(space, gym.spaces.Discrete):  # 如果是离散空间
        return (1,)  # 返回形状(1,)
    elif isinstance(space, gym.spaces.Box) \
            or isinstance(space, gym.spaces.MultiDiscrete) \
            or isinstance(space, gym.spaces.MultiBinary):  # 如果是连续空间，或者是多离散空间，或者是多二进制空间
        return space.shape  # 返回空间的形状
    elif isinstance(space,gym.spaces.Tuple) and \
           isinstance(space[0], gym.spaces.MultiDiscrete) and \
               isinstance(space[1], gym.spaces.Discrete):  # 如果是元组空间且满足特定条件，第一个元素是多离散空间，第二个元素是离散空间
        return (space[0].shape[0] + 1,)  # 返回第一个元素形状的第一个维度加1
    else:  # 其他情况
        raise NotImplementedError(f"Unsupported action space type: {type(space)}!")  # 抛出未实现错误，提示不支持的动作空间类型


def get_gard_norm(it):  # 定义获取梯度范数的函数，接收可迭代对象
    sum_grad = 0  # 初始化梯度平方和为0
    for x in it:  # 遍历可迭代对象中的每个元素
        if x.grad is None:  # 如果元素的梯度为空
            continue  # 跳过当前循环
        sum_grad += x.grad.norm() ** 2  # 累加梯度的平方
    return math.sqrt(sum_grad)  # 返回梯度平方和的平方根


def init(module: nn.Module, weight_init, bias_init, gain=1):  # 定义初始化函数，接收神经网络模块、权重初始化方法、偏置初始化方法和增益参数
    weight_init(module.weight.data, gain=gain)  # 使用权重初始化方法初始化模块的权重数据
    bias_init(module.bias.data)  # 使用偏置初始化方法初始化模块的偏置数据
    return module  # 返回初始化后的模块


def get_clones(module, N):  # 定义获取克隆模块的函数，接收模块和克隆数量
    return nn.ModuleList([copy.deepcopy(module) for i in range(N)])  # 返回包含N个深拷贝模块的ModuleList
