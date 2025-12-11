"""
# @Author: ywwsnowboy@outlook.com
# @Date: 2025-10-20 18:51:49
# @LastEditors: ywwsnowboy@outlook.com
# @LastEditTime: 2025-10-20 21:53:06
# @FilePath: /CloseAirCombat/algorithms/utils/act.py
# @Description: 
# @Input: 
# @Output: 
# @
# @Copyright (c) 2025 by ywwsnowboy@outlook.com, All Rights Reserved. 
"""
import gymnasium as gym  # 导入gymnasium库，用于定义动作空间
import torch  # 导入PyTorch库，用于张量计算和神经网络构建
import torch.nn as nn  # 导入PyTorch的神经网络模块

from .distributions import BetaShootBernoulli, Categorical, DiagGaussian, Bernoulli  # 从本地distributions模块导入各种分布类
from .mlp import MLPLayer  # 从本地mlp模块导入MLPLayer类


class ACTLayer(nn.Module):  # 定义ACTLayer类，继承自nn.Module，用于处理动作输出
    def __init__(self, act_space, input_dim, hidden_size, activation_id, gain):  # 初始化方法，接收动作空间、输入维度、隐藏层大小、激活函数ID和增益值
        super(ACTLayer, self).__init__()  # 调用父类初始化方法
        self._mlp_actlayer = False  # 标记是否使用MLP层
        self._continuous_action = False  # 标记是否为连续动作空间
        self._multidiscrete_action = False  # 标记是否为多离散动作空间
        self._mixed_action = False  # 标记是否为混合动作空间
        self._shoot_action = False  # 标记是否为射击动作空间

        if len(hidden_size) > 0:  # 如果隐藏层大小列表非空
            self._mlp_actlayer = True  # 设置MLP标记为True
            self.mlp = MLPLayer(input_dim, hidden_size, activation_id)  # 创建MLP层
            input_dim = self.mlp.output_size  # 更新输入维度为MLP层输出大小

        if isinstance(act_space, gym.spaces.Discrete):  # 如果动作空间是离散空间
            action_dim = act_space.n  # 获取动作维度
            self.action_out = Categorical(input_dim, action_dim, gain)  # 创建分类分布动作输出层
        elif isinstance(act_space, gym.spaces.Box):  # 如果动作空间是Box空间（连续空间）
            self._continuous_action = True  # 设置连续动作标记为True
            action_dim = act_space.shape[0]  # 获取动作维度
            self.action_out = DiagGaussian(input_dim, action_dim, gain)  # 创建对角高斯分布动作输出层
        elif isinstance(act_space, gym.spaces.MultiBinary):  # 如果动作空间是多二进制空间
            action_dim = act_space.shape[0]  # 获取动作维度
            self.action_out = Bernoulli(input_dim, action_dim, gain)  # 创建伯努利分布动作输出层
        elif isinstance(act_space, gym.spaces.MultiDiscrete):  # 如果动作空间是多离散空间
            self._multidiscrete_action = True  # 设置多离散动作标记为True
            action_dims = act_space.nvec  # 获取各维度的动作数量
            action_outs = []  # 初始化动作输出层列表
            for action_dim in action_dims:  # 遍历各维度的动作数量
                action_outs.append(Categorical(input_dim, action_dim, gain))  # 为每个维度创建分类分布动作输出层
            self.action_outs = nn.ModuleList(action_outs)  # 将动作输出层列表封装为ModuleList
        elif isinstance(act_space, gym.spaces.Tuple) and  \
              isinstance(act_space[0], gym.spaces.MultiDiscrete) and \
                  isinstance(act_space[1], gym.spaces.Discrete):   # 如果动作空间是元组空间且满足特定条件
            # NOTE: only for shoot missile  # 注意：仅用于导弹射击
            self._shoot_action = True  # 设置射击动作标记为True
            discrete_dims = act_space[0].nvec  # 获取离散维度的动作数量
            self._discrete_dim = act_space[0].shape[0]  # 获取离散维度的数量
            self._control_shoot_dim = 2  # 设置控制射击维度为2
            self._shoot_dim = 1  # 设置射击维度为1
            action_outs = []  # 初始化动作输出层列表
            for discrete_dim in discrete_dims:  # 遍历离散维度
                action_outs.append(Categorical(input_dim, discrete_dim, gain))  # 为每个离散维度创建分类分布动作输出层
            action_outs.append(BetaShootBernoulli(input_dim, self._control_shoot_dim, gain))  # 添加BetaShootBernoulli分布动作输出层
            self.action_outs = nn.ModuleList(action_outs)  # 将动作输出层列表封装为ModuleList
        else:  # 如果动作空间类型不支持
            raise NotImplementedError(f"Unsupported action space type: {type(act_space)}!")  # 抛出未实现错误

    def forward(self, x, deterministic=False, **kwargs):  # 前向传播方法，接收输入张量、确定性标志和其他关键字参数
        """
        Compute actions and action logprobs from given input.  # 根据给定输入计算动作和动作对数概率

        Args:  # 参数说明
            x (torch.Tensor): input to network.  # 输入到网络的张量
            deterministic (bool): whether to sample from action distribution or return the mode.  # 是否从动作分布中采样或返回众数

        Returns:  # 返回值说明
            actions (torch.Tensor): actions to take.  # 要执行的动作张量
            action_log_probs (torch.Tensor): log probabilities of taken actions.  # 已执行动作的对数概率张量
        """
        if self._mlp_actlayer:  # 如果使用MLP层
            x = self.mlp(x)  # 通过MLP层处理输入

        if self._multidiscrete_action:  # 如果是多离散动作空间
            actions = []  # 初始化动作列表
            action_log_probs = []  # 初始化动作对数概率列表
            for action_out in self.action_outs:  # 遍历动作输出层
                action_dist = action_out(x)  # 获取动作分布
                action = action_dist.mode() if deterministic else action_dist.sample()  # 根据确定性标志选择动作
                action_log_prob = action_dist.log_probs(action)  # 计算动作的对数概率
                actions.append(action)  # 添加动作到列表
                action_log_probs.append(action_log_prob)  # 添加动作对数概率到列表
            actions = torch.cat(actions, dim=-1)  # 拼接动作为张量
            action_log_probs = torch.cat(action_log_probs, dim=-1).sum(dim=-1, keepdim=True)  # 拼接并对数概率求和
        
        elif self._shoot_action:  # 如果是射击动作空间
            actions = []  # 初始化动作列表
            action_log_probs = []  # 初始化动作对数概率列表
            for action_out in self.action_outs[:-1]:  # 遍历除最后一个外的动作输出层
                action_dist = action_out(x)  # 获取动作分布
                action = action_dist.mode() if deterministic else action_dist.sample()  # 根据确定性标志选择动作
                action_log_prob = action_dist.log_probs(action)  # 计算动作的对数概率
                actions.append(action)  # 添加动作到列表
                action_log_probs.append(action_log_prob)  # 添加动作对数概率到列表
            shoot_action_dist = self.action_outs[-1](x, **kwargs)  # 获取射击动作分布
            shoot_action = shoot_action_dist.mode() if deterministic else shoot_action_dist.sample()  # 根据确定性标志选择射击动作
            actions.append(shoot_action)  # 添加射击动作到列表
            actions = torch.cat(actions, dim=-1)  # 拼接动作为张量
            action_log_probs = torch.cat(action_log_probs, dim=-1).sum(dim=-1, keepdim=True)  # 拼接并对数概率求和

        else:  # 其他情况
            action_dists = self.action_out(x)  # 获取动作分布
            actions = action_dists.mode() if deterministic else action_dists.sample()  # 根据确定性标志选择动作
            action_log_probs = action_dists.log_probs(actions)  # 计算动作的对数概率
        return actions, action_log_probs  # 返回动作和动作对数概率

    def evaluate_actions(self, x, action, active_masks=None, **kwargs):  # 评估动作方法，接收输入张量、动作张量、活跃掩码和其他关键字参数
        """
        Compute log probability and entropy of given actions.  # 计算给定动作的对数概率和熵

        Args:  # 参数说明
            x (torch.Tensor): input to network.  # 输入到网络的张量
            action (torch.Tensor): actions whose entropy and log probability to evaluate.  # 要评估熵和对数概率的动作
            active_masks (torch.Tensor): denotes whether an agent is active or dead.  # 表示智能体是否活跃或死亡的掩码

        Returns:  # 返回值说明
            action_log_probs (torch.Tensor): log probabilities of the input actions.  # 输入动作的对数概率张量
            dist_entropy (torch.Tensor): action distribution entropy for the given inputs.  # 给定输入的动作分布熵张量
        """
        if self._mlp_actlayer:  # 如果使用MLP层
            x = self.mlp(x)  # 通过MLP层处理输入

        if self._multidiscrete_action:  # 如果是多离散动作空间
            action = torch.transpose(action, 0, 1)  # 转置动作张量
            action_log_probs = []  # 初始化动作对数概率列表
            dist_entropy = []  # 初始化分布熵列表
            for action_out, act in zip(self.action_outs, action):  # 同时遍历动作输出层和动作张量
                action_dist = action_out(x)  # 获取动作分布
                action_log_probs.append(action_dist.log_probs(act.unsqueeze(-1)))  # 计算动作的对数概率并添加到列表
                if active_masks is not None:  # 如果存在活跃掩码
                    dist_entropy.append((action_dist.entropy() * active_masks) / active_masks.sum())  # 计算加权熵并添加到列表
                else:  # 如果不存在活跃掩码
                    dist_entropy.append(action_dist.entropy() / action_log_probs[-1].size(0))  # 计算平均熵并添加到列表
            action_log_probs = torch.cat(action_log_probs, dim=-1).sum(dim=-1, keepdim=True)  # 拼接并对数概率求和
            dist_entropy = torch.cat(dist_entropy, dim=-1).sum(dim=-1, keepdim=True)  # 拼接并熵求和

        elif self._shoot_action:  # 如果是射击动作空间
            dis_action, shoot_action = action.split((self._discrete_dim, self._shoot_dim), dim=-1)  # 分离离散动作和射击动作
            action_log_probs = []  # 初始化动作对数概率列表
            dist_entropy = []  # 初始化分布熵列表
            # multi-discrete action  # 多离散动作
            dis_action = torch.transpose(dis_action, 0, 1)  # 转置离散动作张量
            for action_out, act in zip(self.action_outs[:-1], dis_action):  # 同时遍历除最后一个外的动作输出层和离散动作张量
                action_dist = action_out(x)  # 获取动作分布
                action_log_probs.append(action_dist.log_probs(act.unsqueeze(-1)))  # 计算动作的对数概率并添加到列表
                if active_masks is not None:  # 如果存在活跃掩码
                    dist_entropy.append((action_dist.entropy() * active_masks) / active_masks.sum())  # 计算加权熵并添加到列表
                else:  # 如果不存在活跃掩码
                    dist_entropy.append(action_dist.entropy() / action_log_probs[-1].size(0))  # 计算平均熵并添加到列表

            # shoot action  # 射击动作
            shoot_action_dist = self.action_outs[-1](x, **kwargs)  # 获取射击动作分布
            action_log_probs.append(shoot_action_dist.log_probs(shoot_action))  # 计算射击动作的对数概率并添加到列表
            if active_masks is not None:  # 如果存在活跃掩码
                dist_entropy.append((shoot_action_dist.entropy() * active_masks) / active_masks.sum())  # 计算加权射击动作熵并添加到列表
            else:  # 如果不存在活跃掩码
                dist_entropy.append(shoot_action_dist.entropy() / action_log_probs[-1].size(0))  # 计算平均射击动作熵并添加到列表

            action_log_probs = torch.cat(action_log_probs, dim=-1).sum(dim=-1, keepdim=True)  # 拼接并对数概率求和
            dist_entropy = torch.cat(dist_entropy, dim=-1).sum(dim=-1, keepdim=True)  # 拼接并熵求和

        else:  # 其他情况
            action_dist = self.action_out(x)  # 获取动作分布
            action_log_probs = action_dist.log_probs(action)  # 计算动作的对数概率
            if active_masks is not None:  # 如果存在活跃掩码
                dist_entropy = (action_dist.entropy() * active_masks) / active_masks.sum()  # 计算加权熵
            else:  # 如果不存在活跃掩码
                dist_entropy = action_dist.entropy() / action_log_probs.size(0)  # 计算平均熵
        return action_log_probs, dist_entropy  # 返回动作对数概率和分布熵

    def get_probs(self, x):  # 获取概率方法，接收输入张量
        """
        Compute action probabilities from inputs.  # 根据输入计算动作概率

        Args:  # 参数说明
            x (torch.Tensor): input to network.  # 输入到网络的张量

        Return:  # 返回值说明
            action_probs (torch.Tensor):  # 动作概率张量
        """
        if self._mlp_actlayer:  # 如果使用MLP层
            x = self.mlp(x)  # 通过MLP层处理输入
        if self._multidiscrete_action:  # 如果是多离散动作空间
            action_probs = []  # 初始化动作概率列表
            for action_out in self.action_outs:  # 遍历动作输出层
                action_dist = action_out(x)  # 获取动作分布
                action_prob = action_dist.probs  # 获取动作概率
                action_probs.append(action_prob)  # 添加动作概率到列表
            action_probs = torch.cat(action_probs, dim=-1)  # 拼接动作为张量
        elif self._continuous_action or self._shoot_action:  # 如果是连续动作空间或射击动作空间
            raise ValueError("Normal distribution has no `probs` attribute!")  # 抛出数值错误，正态分布没有probs属性
        else:  # 其他情况
            action_dists = self.action_out(x)  # 获取动作分布
            action_probs = action_dists.probs  # 获取动作概率
        return action_probs  # 返回动作概率

    @property  # 属性装饰器
    def output_size(self) -> int:  # 输出大小属性，返回整数类型
        if self._multidiscrete_action or self._shoot_action:  # 如果是多离散动作空间或射击动作空间
            return len(self.action_outs)  # 返回动作输出层数量
        else:  # 其他情况
            return self.action_out.output_size  # 返回动作输出层的输出大小
