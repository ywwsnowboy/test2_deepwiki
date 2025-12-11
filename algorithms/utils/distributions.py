"""
# @Author: ywwsnowboy@outlook.com
# @Date: 2025-10-20 18:51:49
# @LastEditors: ywwsnowboy@outlook.com
# @LastEditTime: 2025-10-20 23:20:38
# @FilePath: /CloseAirCombat/algorithms/utils/distributions.py
# @Description: 
# @Input: 
# @Output: 
# @
# @Copyright (c) 2025 by ywwsnowboy@outlook.com, All Rights Reserved. 
"""
import torch  # 导入PyTorch库，用于张量计算和神经网络操作
import torch.nn as nn  # 导入PyTorch神经网络模块

from .utils import init  # 从utils模块导入init函数，用于参数初始化

"""
Modify standard PyTorch distributions so they are compatible with this code.
"""  # 注释：修改标准PyTorch分布以使其与此代码兼容

# Standardize distribution interfaces  # 标准化分布接口


# Categorical  # 分类分布
class FixedCategorical(torch.distributions.Categorical):  # 定义FixedCategorical类，继承自PyTorch的Categorical分布
    def sample(self):  # 定义采样方法
        return super().sample().unsqueeze(-1)  # 调用父类采样方法并增加一个维度

    def log_probs(self, actions):  # 定义对数概率计算方法，接收动作参数
        # Single: [1] => [] => [] => [1, 1] => [1] => [1]  # 单个动作的维度变换说明
        # Batch: [N]/[N, 1] => [N] => [N] => [N, 1] => [N] => [N, 1]  # 批量动作的维度变换说明
        return (
            super()
            .log_prob(actions.squeeze(-1))  # 移除动作张量的最后一个维度后计算对数概率
            .view(actions.squeeze(-1).unsqueeze(-1).size())  # 重新调整张量形状
            .sum(-1, keepdim=True)  # 沿最后一个维度求和并保持维度
        )

    def mode(self):  # 定义模式计算方法
        return self.probs.argmax(dim=-1, keepdim=True)  # 返回概率最大的索引作为模式

    def entropy(self):  # 定义熵计算方法
        return super().entropy().unsqueeze(-1)  # 调用父类熵计算方法并增加一个维度


# Normal  # 正态分布
class FixedNormal(torch.distributions.Normal):  # 定义FixedNormal类，继承自PyTorch的Normal分布
    def log_probs(self, actions):  # 定义对数概率计算方法，接收动作参数
        return super().log_prob(actions).sum(-1, keepdim=True)  # 计算对数概率并沿最后一个维度求和

    def entropy(self):  # 定义熵计算方法
        return super().entropy().sum(-1, keepdim=True)  # 计算熵并沿最后一个维度求和

    def mode(self):  # 定义模式计算方法
        return self.mean  # 返回均值作为模式


# Bernoulli  # 伯努利分布
class FixedBernoulli(torch.distributions.Bernoulli):  # 定义FixedBernoulli类，继承自PyTorch的Bernoulli分布
    def log_probs(self, actions):  # 定义对数概率计算方法，接收动作参数
        # Single: [K] => [K] => [1]  # 单个动作的维度变换说明
        # Batch: [N, K] => [N, K] => [N, 1]  # 批量动作的维度变换说明
        return super().log_prob(actions).sum(-1, keepdim=True)  # 计算对数概率并沿最后一个维度求和

    def entropy(self):  # 定义熵计算方法
        return super().entropy().sum(-1, keepdim=True)  # 计算熵并沿最后一个维度求和

    def mode(self):  # 定义模式计算方法
        return torch.gt(self.probs, 0.5).float()  # 返回概率大于0.5的位置作为模式


class Categorical(nn.Module):  # 定义Categorical类，继承自PyTorch的Module
    def __init__(self, num_inputs, num_outputs, gain=0.01):  # 初始化方法，接收输入数量、输出数量和增益参数
        super(Categorical, self).__init__()  # 调用父类初始化方法

        def init_(m):  # 定义初始化函数，接收模块参数
            return init(m, nn.init.orthogonal_, lambda x: nn.init.constant_(x, 0), gain)  # 使用正交初始化和常数初始化

        self.logits_net = init_(nn.Linear(num_inputs, num_outputs))  # 初始化线性层用于计算logits

    def forward(self, x):  # 定义前向传播方法，接收输入张量
        x = self.logits_net(x)  # 通过logits网络计算logits
        return FixedCategorical(logits=x)  # 返回FixedCategorical分布实例

    @property
    def output_size(self) -> int:  # 定义输出大小属性
        return 1  # 返回输出大小为1


class DiagGaussian(nn.Module):  # 定义DiagGaussian类，继承自PyTorch的Module
    def __init__(self, num_inputs, num_outputs, gain=0.01):  # 初始化方法，接收输入数量、输出数量和增益参数
        super(DiagGaussian, self).__init__()  # 调用父类初始化方法

        def init_(m):  # 定义初始化函数，接收模块参数
            return init(m, nn.init.orthogonal_, lambda x: nn.init.constant_(x, 0), gain)  # 使用正交初始化和常数初始化

        self.mu_net = init_(nn.Linear(num_inputs, num_outputs))  # 初始化线性层用于计算均值
        self.log_std = nn.Parameter(torch.zeros(num_outputs))  # 初始化对数标准差参数
        self._num_outputs = num_outputs  # 保存输出数量

    def forward(self, x):  # 定义前向传播方法，接收输入张量
        action_mean = self.mu_net(x)  # 通过均值网络计算动作均值
        return FixedNormal(action_mean, self.log_std.exp())  # 返回FixedNormal分布实例

    @property
    def output_size(self) -> int:  # 定义输出大小属性
        return self._num_outputs  # 返回输出大小


class BetaShootBernoulli(nn.Module):  # 定义BetaShootBernoulli类，继承自PyTorch的Module
    def __init__(self, num_inputs, num_outputs, gain=0.01):  # 初始化方法，接收输入数量、输出数量和增益参数
        super(BetaShootBernoulli, self).__init__()  # 调用父类初始化方法

        def init_(m):  # 定义初始化函数，接收模块参数
            return init(m, nn.init.orthogonal_, lambda x: nn.init.constant_(x, 0), gain)  # 使用正交初始化和常数初始化

        self.net = init_(nn.Linear(num_inputs, num_outputs))  # 初始化线性层
        self._num_outputs = num_outputs  # 保存输出数量
        self.constraint = nn.Softplus()  # 初始化Softplus激活函数用于约束参数

    def forward(self, x, **kwargs):  # 定义前向传播方法，接收输入张量和额外关键字参数
        x = self.net(x)  # 通过网络计算输出
        x = self.constraint(x) # contrain alpha, beta >=0  # 使用Softplus约束alpha, beta >=0
        x = 100 - self.constraint(100-x) # constrain alpha, beta <=100  # 使用Softplus约束alpha, beta <=100
        alpha = 1 + x[:, 0].unsqueeze(-1)  # 计算alpha参数
        beta = 1 + x[:, 1].unsqueeze(-1)  # 计算beta参数
        alpha_0 = kwargs['alpha0']  # 获取alpha0参数
        beta_0 = kwargs['beta0']  # 获取beta0参数
        # print(f"{alpha}, {beta}, {alpha_0}, {beta_0}")  # 打印调试信息
        p = (alpha + alpha_0) / (alpha + alpha_0 + beta + beta_0)  # 计算概率参数
        return FixedBernoulli(p)  # 返回FixedBernoulli分布实例

    @property
    def output_size(self) -> int:  # 定义输出大小属性
        return self._num_outputs  # 返回输出大小


class Bernoulli(nn.Module):  # 定义Bernoulli类，继承自PyTorch的Module
    def __init__(self, num_inputs, num_outputs, gain=0.01):  # 初始化方法，接收输入数量、输出数量和增益参数
        super(Bernoulli, self).__init__()  # 调用父类初始化方法

        def init_(m):  # 定义初始化函数，接收模块参数
            return init(m, nn.init.orthogonal_, lambda x: nn.init.constant_(x, 0), gain)  # 使用正交初始化和常数初始化

        self.logits_net = init_(nn.Linear(num_inputs, num_outputs))  # 初始化线性层用于计算logits
        self._num_outputs = num_outputs  # 保存输出数量

    def forward(self, x):  # 定义前向传播方法，接收输入张量
        x = self.logits_net(x)  # 通过logits网络计算logits
        return FixedBernoulli(logits=x)  # 返回FixedBernoulli分布实例

    @property
    def output_size(self) -> int:  # 定义输出大小属性
        return self._num_outputs  # 返回输出大小
