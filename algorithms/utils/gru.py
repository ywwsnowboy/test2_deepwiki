"""
# @Author: ywwsnowboy@outlook.com
# @Date: 2025-10-20 18:51:49
# @LastEditors: ywwsnowboy@outlook.com
# @LastEditTime: 2025-10-20 23:27:45
# @FilePath: /CloseAirCombat/algorithms/utils/gru.py
# @Description: 
# @Input: 
# @Output: 
# @
# @Copyright (c) 2025 by ywwsnowboy@outlook.com, All Rights Reserved. 
"""

import torch  # 导入PyTorch库，用于张量计算和神经网络构建
import torch.nn as nn  # 导入PyTorch的神经网络模块


class GRULayer(nn.Module):  # 定义GRU层类，继承自PyTorch的nn.Module
    def __init__(self, input_size: int, hidden_size: int, num_layers: int):  # 初始化方法，接收输入大小、隐藏层大小和层数参数
        super(GRULayer, self).__init__()  # 调用父类初始化方法
        self._hidden_size = hidden_size  # 保存隐藏层大小
        self._num_layers = num_layers  # 保存GRU层数

        self.gru = nn.GRU(input_size=input_size,  # 创建GRU层，设置输入大小
                          hidden_size=hidden_size,  # 设置隐藏层大小
                          num_layers=num_layers)  # 设置GRU层数
        # NOTE: self.gru(x, hxs) needs x=[T, N, input_size] and hxs=[L, N, hidden_size]  # 注释说明GRU输入要求

        self.norm = nn.LayerNorm(hidden_size)  # 创建层归一化层，用于规范化输出

    def forward(self, x: torch.Tensor, hxs: torch.Tensor, masks: torch.Tensor):  # 前向传播方法，接收输入张量、隐藏状态和掩码
        # NOTE: N = mini_batch_size; T = recurrent chunk length; L = gru layers  # 注释说明各维度含义

        # (T=1) x: [N, input_size], hxs: [N, L, hidden_size], masks: [N, 1]  # 注释说明T=1时的输入形状
        if x.size(0) == hxs.size(0):  # 如果输入序列长度为1（即T=1）
            # masks: [N, 1] => [N, L] => [N, L, 1]  # 注释说明掩码变换过程
            x, hxs = self.gru(x.unsqueeze(0), (hxs * masks.repeat(1, self._num_layers).unsqueeze(-1)).transpose(0, 1).contiguous())  # 执行GRU计算

            x = x.squeeze(0)            # [1, N, input_size] => [N, input_size]  # 去除第0维的大小为1的维度
            hxs = hxs.transpose(0, 1)   # [L, N, hidden_size] => [N, L, hidden_size]  # 转置隐藏状态维度

        # (T>1): x=[T * N, input_size], hxs=[N, L, hidden_size], masks=[T * N, 1]  # 注释说明T>1时的输入形状
        else:  # 如果输入序列长度大于1（即T>1）
            # Mannual reset hxs to zero at ternimal states might be too slow to calculate  # 注释说明手动重置隐藏状态可能较慢
            # We need to tackle the problem more efficiently  # 注释说明需要更高效的解决方案

            # x is a (T, N, input_size) tensor that has been flatten to (T * N, -1)  # 注释说明x是被展平的张量
            N = hxs.size(0)  # 获取批次大小
            T = int(x.size(0) / N)  # 计算序列长度
            # unflatten x and masks  # 注释说明需要恢复x和masks的形状
            x = x.view(T, N, x.size(1))  # [T * N, input_size] => [T, N, input_size]  # 恢复x的三维形状
            masks = masks.view(T, N)     # [T * N, 1] => [T, N]  # 恢复masks的二维形状

            # Let's figure out which steps in the sequence have a zero for any agent  # 注释说明需要找出序列中任何智能体为零的步骤
            # We will always assume t=0 has a zero in it as that makes the logic cleaner  # 注释说明假设t=0总是为零以简化逻辑
            has_zeros = ((masks[1:] == 0.0)  # 检查t>0时刻的掩码是否为零
                         .any(dim=-1)       # [T, N] => [T, 1]  # 沿最后一个维度检查是否有零
                         .nonzero(as_tuple=False)  # 获取非零元素的索引
                         .squeeze(dim=-1)   # [T, 1] => [T]  # 压缩最后一个维度
                         .cpu())  # 将结果移到CPU上
            # +1 to correct the masks[1:]  # 注释说明需要加1来纠正masks[1:]的偏移
            has_zeros = (has_zeros + 1).numpy().tolist()  # 转换为numpy数组再转为列表
            # add t=0 and t=T to the list  # 注释说明需要添加t=0和t=T到列表中
            has_zeros = [0] + has_zeros + [T]  # 在列表开头添加0，末尾添加T

            hxs = hxs.transpose(0, 1)   # [N, L, hidden_size] => [L, N, hidden_size]  # 转置隐藏状态维度
            outputs = []  # 创建空列表用于存储输出
            for i in range(len(has_zeros) - 1):  # 遍历所有零点区间
                # We can now process steps that don't have any zeros in masks together!  # 注释说明现在可以一起处理没有零点的步骤
                start_idx = has_zeros[i]  # 获取起始索引
                end_idx = has_zeros[i + 1]  # 获取结束索引
                # masks[start_idx]: [N] => [1, N, 1] => [L, N, 1]  # 注释说明掩码变换过程
                temp = (hxs * masks[start_idx].view(1, -1, 1).repeat(self._num_layers, 1, 1)).contiguous()  # 根据掩码重置隐藏状态
                rnn_scores, hxs = self.gru(x[start_idx:end_idx], temp)  # 执行GRU计算
                outputs.append(rnn_scores)  # 将输出添加到列表中
            # x is a (T, N, -1) tensor  # 注释说明x是(T, N, -1)形状的张量
            x = torch.cat(outputs, dim=0)  # 拼接所有输出

            # flatten  # 注释说明需要展平输出
            x = x.view(T * N, -1)       # [T, N, input_size] => [T * N, input_size]  # 展平输出张量
            hxs = hxs.transpose(0, 1)   # [L, N, hidden_size] => [N, L, hidden_size]  # 转置隐藏状态维度

        x = self.norm(x)  # 对输出进行层归一化
        return x, hxs  # 返回处理后的输出和隐藏状态

    @property  # 定义属性装饰器
    def output_size(self):  # 定义输出大小属性方法
        return self._hidden_size  # 返回隐藏层大小
