"""
# @Author: ywwsnowboy@outlook.com
# @Date: 2025-10-20 18:51:49
# @LastEditors: ywwsnowboy@outlook.com
# @LastEditTime: 2025-10-20 21:36:07
# @FilePath: /CloseAirCombat/algorithms/mappo/ppo_policy.py
# @Description: 
# @Input: 
# @Output: 
# @
# @Copyright (c) 2025 by ywwsnowboy@outlook.com, All Rights Reserved. 
"""
import torch  # 导入PyTorch深度学习框架
from .ppo_actor import PPOActor  # 从当前目录导入PPOActor类
from .ppo_critic import PPOCritic  # 从当前目录导入PPOCritic类


class PPOPolicy:  # 定义PPOPolicy策略类
    def __init__(self, args, obs_space, cent_obs_space, act_space, device=torch.device("cpu")):  # 初始化方法，接收参数、观测空间、中心化观测空间、动作空间和设备

        self.args = args  # 保存参数配置
        self.device = device  # 保存设备信息
        # optimizer config  # 优化器配置
        self.lr = args.lr  # 获取学习率参数
        
        self.obs_space = obs_space  # 保存观测空间
        self.cent_obs_space = cent_obs_space  # 保存中心化观测空间
        self.act_space = act_space  # 保存动作空间

        self.actor = PPOActor(args, self.obs_space, self.act_space, self.device)  # 创建PPOActor实例
        self.critic = PPOCritic(args, self.cent_obs_space, self.device)  # 创建PPOCritic实例

        self.optimizer = torch.optim.Adam([  # 创建Adam优化器
            {'params': self.actor.parameters()},  # 优化actor参数
            {'params': self.critic.parameters()}  # 优化critic参数
        ], lr=self.lr)  # 设置学习率

    def get_actions(self, cent_obs, obs, rnn_states_actor, rnn_states_critic, masks):  # 获取动作的方法
        """
        Returns:
            values, actions, action_log_probs, rnn_states_actor, rnn_states_critic
        """
        actions, action_log_probs, rnn_states_actor = self.actor(obs, rnn_states_actor, masks)  # 通过actor获取动作、动作对数概率和RNN状态
        values, rnn_states_critic = self.critic(cent_obs, rnn_states_critic, masks)  # 通过critic获取状态价值和RNN状态
        return values, actions, action_log_probs, rnn_states_actor, rnn_states_critic  # 返回状态价值、动作、动作对数概率和RNN状态

    def get_values(self, cent_obs, rnn_states_critic, masks):  # 获取状态价值的方法
        """
        Returns:
            values
        """
        values, _ = self.critic(cent_obs, rnn_states_critic, masks)  # 通过critic获取状态价值
        return values  # 返回状态价值

    def evaluate_actions(self, cent_obs, obs, rnn_states_actor, rnn_states_critic, action, masks, active_masks=None):  # 评估动作的方法
        """
        Returns:
            values, action_log_probs, dist_entropy
        """
        action_log_probs, dist_entropy = self.actor.evaluate_actions(obs, rnn_states_actor, action, masks, active_masks)  # 通过actor评估动作，获取动作对数概率和分布熵
        values, _ = self.critic(cent_obs, rnn_states_critic, masks)  # 通过critic获取状态价值
        return values, action_log_probs, dist_entropy  # 返回状态价值、动作对数概率和分布熵

    def act(self, obs, rnn_states_actor, masks, deterministic=False):  # 执行动作的方法
        """
        Returns:
            actions, rnn_states_actor
        """
        actions, _, rnn_states_actor = self.actor(obs, rnn_states_actor, masks, deterministic)  # 通过actor获取动作和RNN状态
        return actions, rnn_states_actor  # 返回动作和RNN状态

    def prep_training(self):  # 准备训练模式的方法
        self.actor.train()  # 设置actor为训练模式
        self.critic.train()  # 设置critic为训练模式

    def prep_rollout(self):  # 准备推演模式的方法
        self.actor.eval()  # 设置actor为评估模式
        self.critic.eval()  # 设置critic为评估模式

    def copy(self):  # 复制策略的方法
        return PPOPolicy(self.args, self.obs_space, self.act_space, self.device)  # 返回新的PPOPolicy实例
