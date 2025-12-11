"""
# @Author: ywwsnowboy@outlook.com
# @Date: 2025-10-20 18:51:49
# @LastEditors: ywwsnowboy@outlook.com
# @LastEditTime: 2025-10-21 11:03:53
# @FilePath: /CloseAirCombat/renders/render_2v2_indepent.py
# @Description: 
# @Input: 
# @Output: 
# @
# @Copyright (c) 2025 by ywwsnowboy@outlook.com, All Rights Reserved. 
"""
import numpy as np  # 导入NumPy数值计算库
import torch  # 导入PyTorch深度学习框架
from envs.JSBSim.envs import SingleCombatEnv, SingleControlEnv, MultipleCombatEnv  # 从JSBSim环境模块导入单机战斗、单机控制和多机战斗环境类
from envs.env_wrappers import SubprocVecEnv, DummyVecEnv  # 从环境包装器模块导入多进程和虚拟向量环境类
from envs.JSBSim.core.catalog import Catalog as c  # 从JSBSim核心目录导入Catalog类并重命名为c
from algorithms.ppo.ppo_actor import PPOActor  # 从PPO算法模块导入PPOActor类
from gym import spaces  # 从gym库导入spaces模块用于定义动作和观测空间
import time  # 导入时间模块用于性能测试
import logging  # 导入日志模块
logging.basicConfig(level=logging.DEBUG)  # 设置日志基础配置，日志级别为DEBUG

class Args:  # 定义Args类用于存储模型参数
    def __init__(self) -> None:  # 初始化方法
        self.gain = 0.01  # 设置策略网络输出层的初始化增益
        self.hidden_size = '128 128'  # 设置critic网络隐藏层大小
        self.act_hidden_size = '128 128'  # 设置actor网络隐藏层大小
        self.activation_id = 1  # 设置激活函数ID
        self.use_feature_normalization = False  # 是否使用特征归一化
        self.use_recurrent_policy = True  # 是否使用循环策略
        self.recurrent_hidden_size = 128  # 循环网络隐藏层大小
        self.recurrent_hidden_layers = 1  # 循环网络隐藏层数量
        self.tpdv = dict(dtype=torch.float32, device=torch.device('cpu'))  # 设置张量数据类型和设备
        self.use_prior = True  # 是否使用先验知识
    
def _t2n(x):  # 定义张量转numpy数组的辅助函数
    return x.detach().cpu().numpy()  # 将张量从GPU移动到CPU并转换为numpy数组

def convert(obs):  # 定义观测值转换函数，将2v2观测转换为1v1观测
    ego = 9  # 自机观测维度
    offset = 6  # 偏移量
    assert len(obs[0]) == ego + offset * 3  # 断言观测维度正确
    single_obs = np.zeros((2,ego+offset))  # 初始化单机观测数组
    single_obs[0][:ego] = obs[0][:ego]  # 复制第一个智能体的自机部分观测
    single_obs[0][ego:] = obs[0][ego+offset:ego+2*offset]  # 复制第一个智能体的目标观测
    single_obs[1][:ego] = obs[1][:ego]  # 复制第二个智能体的自机部分观测
    single_obs[1][ego:] = obs[1][ego+2*offset:ego+3*offset]  # 复制第二个智能体的目标观测
    return single_obs  # 返回转换后的观测值

num_agents = 4  # 设置智能体数量为4
render = True  # 设置是否渲染标志为True
ego_policy_index = 1040  # 设置自机策略模型索引
enm_policy_index = 1040  # 设置敌机策略模型索引
episode_rewards = 0  # 初始化回合奖励为0
ego_run_dir = "/home/lqh/jyh/CloseAirCombat/scripts/results/MultipleCombat/2v2/NoWeapon/HierarchySelfplay/mappo/artillery_check/wandb/latest-run/files"  # 设置自机模型运行目录
enm_run_dir = "/home/lqh/jyh/CloseAirCombat/scripts/results/SingleCombat/1v1/NoWeapon/HierarchySelfplay/ppo/artillery_check/wandb/latest-run/files"  # 设置敌机模型运行目录
experiment_name = ego_run_dir.split('/')[-4]  # 从路径中提取实验名称

env = MultipleCombatEnv("2v2/NoWeapon/HierarchySelfplay")  # 创建2v2无武器层次化自对弈战斗环境实例
env.seed(0)  # 设置环境随机种子
args = Args()  # 创建参数对象

# 创建自机和敌机策略网络实例
ego_policy = PPOActor(args, env.observation_space, env.action_space, device=torch.device("cuda"))  # 创建自机PPO策略网络，使用CUDA设备
enm_policy = PPOActor(args, spaces.Box(low=-10, high=10., shape=(15,)), env.action_space, device=torch.device("cuda"))  # 创建敌机PPO策略网络，使用CUDA设备
ego_policy.eval()  # 设置自机策略网络为评估模式
enm_policy.eval()  # 设置敌机策略网络为评估模式
# 加载预训练的策略网络权重
ego_policy.load_state_dict(torch.load(ego_run_dir + f"/actor_{ego_policy_index}.pt"))  # 加载自机策略网络权重
enm_policy.load_state_dict(torch.load(enm_run_dir + f"/actor_{enm_policy_index}.pt"))  # 加载敌机策略网络权重


print("Start render")  # 打印开始渲染信息
obs, _ = env.reset()  # 重置环境并获取初始观测值和额外信息
if render:  # 如果需要渲染
    env.render(mode='txt', filepath=f'{experiment_name}.txt.acmi')  # 以txt模式渲染环境到指定文件
# 初始化RNN状态和掩码
ego_rnn_states = np.zeros((1, 1, 128), dtype=np.float32)  # 初始化自机RNN状态为零
masks = np.ones((num_agents // 2, 1))  # 初始化掩码为1
enm_obs =  obs[num_agents // 2:, :]  # 获取敌机观测值
ego_obs =  obs[:num_agents // 2, :]  # 获取自机观测值
enm_rnn_states = np.zeros_like(ego_rnn_states, dtype=np.float32)  # 初始化敌机RNN状态为零
while True:  # 开始循环执行动作
    start = time.time()  # 记录开始时间
    # 自机策略网络前向传播
    ego_actions, _, ego_rnn_states = ego_policy(ego_obs, ego_rnn_states, masks, deterministic=True)  # 获取自机动作、值和更新后的RNN状态
    end = time.time()  # 记录结束时间
    # print(f"NN forward time: {end-start}")  # 打印神经网络前向传播时间（注释掉）
    ego_actions = _t2n(ego_actions)  # 将自机动作张量转换为numpy数组
    ego_rnn_states = _t2n(ego_rnn_states)  # 将自机RNN状态张量转换为numpy数组
    # 2v2 obs converst to 1v1 obs  # 注释说明：将2v2观测转换为1v1观测
    enm_obs = convert(enm_obs)  # 转换敌机观测值
    # 敌机策略网络前向传播
    enm_actions, _, enm_rnn_states = enm_policy(enm_obs, enm_rnn_states, masks, deterministic=True)  # 获取敌机动作、值和更新后的RNN状态
    enm_actions = _t2n(enm_actions)  # 将敌机动作张量转换为numpy数组
    enm_rnn_states = _t2n(enm_rnn_states)  # 将敌机RNN状态张量转换为numpy数组
    actions = np.concatenate((ego_actions, enm_actions), axis=0)  # 将自机和敌机动作拼接成完整动作数组
    # 执行环境步骤
    start = time.time()  # 记录开始时间
    obs, _, rewards, dones, infos = env.step(actions)  # 执行动作并获取新观测值、额外信息、奖励、完成标志和信息
    end = time.time()  # 记录结束时间
    # print(f"Env step time: {end-start}")  # 打印环境步骤执行时间（注释掉）
    rewards = rewards[:num_agents // 2, ...]  # 获取自机奖励
    episode_rewards += rewards  # 累积回合奖励
    if render:  # 如果需要渲染
        env.render(mode='txt', filepath=f'{experiment_name}.txt.acmi')  # 以txt模式渲染环境到指定文件
    if dones.all():  # 如果所有智能体都完成
        print(infos)  # 打印信息
        break  # 退出循环
    bloods = [env.agents[agent_id].bloods for agent_id in env.agents.keys()]  # 获取所有智能体的血量
    print(f"step:{env.current_step}, bloods:{bloods}")  # 打印当前步骤和血量信息
    enm_obs =  obs[num_agents // 2:, ...]  # 更新敌机观测值
    ego_obs =  obs[:num_agents // 2, ...]  # 更新自机观测值

print(episode_rewards)  # 打印回合总奖励