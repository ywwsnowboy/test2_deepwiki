"""
# @Author: ywwsnowboy@outlook.com
# @Date: 2025-10-23 22:20:31
# @LastEditors: m0_66238629@noreply.gitcode.com
# @LastEditTime: 2025-12-03 10:24:38
# @FilePath: /AirCombat/scripts/train_selfplay_shoot_txt.py
# @Description: 
# @Input: 
# @Output: 
# @
# @Copyright (c) 2025 by ywwsnowboy@outlook.com, All Rights Reserved. 
"""
#!/usr/bin/env python3 # 指定使用Python3解释器运行此脚本
"""
训练脚本：单对单导弹射击层次自博弈 # 脚本描述信息
功能与train_selfplay_shoot.sh相同，使用Python实现 # 说明此脚本功能与shell脚本版本相同
"""

import sys # 导入系统相关模块，用于访问系统特定参数和函数
import os # 导入操作系统接口模块，用于与操作系统交互
import logging # 导入日志记录模块，用于输出运行日志
import random # 导入随机数生成模块，用于生成随机数
import numpy as np # 导入NumPy科学计算库，用于数值计算
import torch # 导入PyTorch深度学习框架
import wandb # 导入Weights & Biases实验跟踪工具
import socket # 导入套接字模块，用于获取主机名等网络相关信息
import setproctitle # 导入设置进程标题模块，用于设置当前进程的标题
from pathlib import Path # 导入路径操作模块，用于处理文件路径

# # 添加项目根目录到Python路径 # 注释说明下一行代码的作用
# sys.path.append(os.path.dirname(os.path.dirname(os.path.realpath(__file__)))) # 将项目根目录添加到Python模块搜索路径中

# print("\n更新后的 sys.path (只显示相关部分):")
# for i, path in enumerate(sys.path):
#     print(f"{i:2d}. {path}")

# 导入必要的模块 # 注释说明导入模块的目的
from config import get_config # 从config模块导入配置获取函数
from runner.share_jsbsim_runner import ShareJSBSimRunner # 从runner模块导入共享JSBSim运行器
from envs.JSBSim.envs import SingleCombatEnv, SingleControlEnv, MultipleCombatEnv # 从环境模块导入不同类型的战斗环境类
from envs.env_wrappers import SubprocVecEnv, DummyVecEnv, ShareSubprocVecEnv, ShareDummyVecEnv # 从环境包装器模块导入向量化环境包装器


def make_train_env(all_args): # 定义创建训练环境的函数
    """创建训练环境""" # 函数文档字符串说明
    def get_env_fn(rank): # 定义获取环境函数的内部函数，rank表示环境编号
        def init_env(): # 定义初始化环境的内部函数
            if all_args.env_name == "SingleCombat": # 判断环境名称是否为单体战斗环境
                env = SingleCombatEnv(all_args.scenario_name) # 创建单体战斗环境实例
            elif all_args.env_name == "SingleControl": # 判断环境名称是否为单体控制环境
                env = SingleControlEnv(all_args.scenario_name) # 创建单体控制环境实例
            elif all_args.env_name == "MultipleCombat": # 判断环境名称是否为多体战斗环境
                env = MultipleCombatEnv(all_args.scenario_name) # 创建多体战斗环境实例
            else: # 如果不是以上任何一种环境
                logging.error("Can not support the " + all_args.env_name + "environment.") # 记录错误日志
                raise NotImplementedError # 抛出未实现异常
            env.seed(all_args.seed + rank * 1000) # 设置环境随机种子，确保不同环境有不同的种子
            return env # 返回创建的环境实例
        return init_env # 返回初始化环境的函数
    if all_args.env_name == "MultipleCombat": # 判断是否为多体战斗环境
        if all_args.n_rollout_threads == 1: # 如果rollout线程数为1
            return ShareDummyVecEnv([get_env_fn(0)]) # 返回共享虚拟向量环境（单线程）
        else: # 如果rollout线程数大于1
            return ShareSubprocVecEnv([get_env_fn(i) for i in range(all_args.n_rollout_threads)]) # 返回共享子进程向量环境（多线程）
    else: # 如果不是多体战斗环境
        if all_args.n_rollout_threads == 1: # 如果rollout线程数为1
            return DummyVecEnv([get_env_fn(0)]) # 返回虚拟向量环境（单线程）
        else: # 如果rollout线程数大于1
            return SubprocVecEnv([get_env_fn(i) for i in range(all_args.n_rollout_threads)]) # 返回子进程向量环境（多线程）


def make_eval_env(all_args): # 定义创建评估环境的函数
    """创建评估环境""" # 函数文档字符串说明
    def get_env_fn(rank): # 定义获取环境函数的内部函数，rank表示环境编号
        def init_env(): # 定义初始化环境的内部函数
            if all_args.env_name == "SingleCombat": # 判断环境名称是否为单体战斗环境
                env = SingleCombatEnv(all_args.scenario_name) # 创建单体战斗环境实例
            elif all_args.env_name == "SingleControl": # 判断环境名称是否为单体控制环境
                env = SingleControlEnv(all_args.scenario_name) # 创建单体控制环境实例
            elif all_args.env_name == "MultipleCombat": # 判断环境名称是否为多体战斗环境
                env = MultipleCombatEnv(all_args.scenario_name) # 创建多体战斗环境实例
            else: # 如果不是以上任何一种环境
                logging.error("Can not support the " + all_args.env_name + "environment.") # 记录错误日志
                raise NotImplementedError # 抛出未实现异常
            env.seed(all_args.seed * 50000 + rank * 1000) # 设置评估环境随机种子，与训练环境区分开
            return env # 返回创建的环境实例
        return init_env # 返回初始化环境的函数
    if all_args.env_name == "MultipleCombat": # 判断是否为多体战斗环境
        if all_args.n_eval_rollout_threads == 1: # 如果评估rollout线程数为1
            return ShareDummyVecEnv([get_env_fn(0)]) # 返回共享虚拟向量评估环境（单线程）
        else: # 如果评估rollout线程数大于1
            return ShareSubprocVecEnv([get_env_fn(i) for i in range(all_args.n_eval_rollout_threads)]) # 返回共享子进程向量评估环境（多线程）
    else: # 如果不是多体战斗环境
        if all_args.n_eval_rollout_threads == 1: # 如果评估rollout线程数为1
            return DummyVecEnv([get_env_fn(0)]) # 返回虚拟向量评估环境（单线程）
        else: # 如果评估rollout线程数大于1
            return SubprocVecEnv([get_env_fn(i) for i in range(all_args.n_eval_rollout_threads)]) # 返回子进程向量评估环境（多线程）


def parse_args(parser): # 定义解析命令行参数的函数
    """解析命令行参数""" # 函数文档字符串说明
    # 设置训练参数 # 注释说明下面几行代码的作用
    env = "SingleCombat" # 设置默认环境名称为单体战斗环境
    scenario = "1v1/ShootMissile/HierarchySelfplay" # 设置默认场景名称为1对1导弹射击层次自博弈
    algo = "ppo" # 设置默认算法名称为PPO
    exp = "v1" # 设置默认实验名称为v1
    seed = 1 # 设置默认随机种子为1
    
    print(f"env is {env}, scenario is {scenario}, algo is {algo}, exp is {exp}, seed is {seed}") # 打印当前使用的参数配置信息
    
    # 设置默认值 # 注释说明下面的代码作用是设置参数的默认值
    parser.set_defaults(**{
        "env_name": env,
        "algorithm_name": algo,
        "scenario_name": scenario,
        "experiment_name": exp,
        "seed": seed,
        "n_training_threads": 1,
        "n_rollout_threads": 1,
        "cuda": True,
        "log_interval": 1,
        "save_interval": 1,
        "use_selfplay": True,
        "selfplay_algorithm": "fsp",
        "n_choose_opponents": 1,
        "use_eval": True,
        "n_eval_rollout_threads": 1,
        "eval_interval": 1,
        "eval_episodes": 1,
        "num_mini_batch": 5,
        "buffer_size": 3000,
        "num_env_steps": 960000, # 原始 100000000,
        "lr": 3e-4,
        "gamma": 0.99,
        "ppo_epoch": 4,
        "clip_param": 0.2,  # 修正参数名，保持与config.py中的一致
        "max_grad_norm": 2,
        "entropy_coef": 1e-3,
        "hidden_size": "128 128",
        "act_hidden_size": "128 128",
        "recurrent_hidden_size": 128,
        "recurrent_hidden_layers": 1,
        "data_chunk_length": 8,
        "user_name": "jyh",
        "use_wandb": False,
        "wandb_name": "thu_jsbsim",
        "use_prior": True
    })
    
    all_args = parser.parse_args() # 使用解析器解析所有命令行参数
    return all_args # 返回解析后的参数对象


def main(): # 定义主函数
    """主函数""" # 函数文档字符串说明
    # 获取配置解析器 # 注释说明下一行代码的作用
    parser = get_config() # 调用get_config函数获取配置解析器
    
    # 解析参数 # 注释说明下一行代码的作用
    all_args = parse_args(parser) # 调用parse_args函数解析参数
    
    # 设置随机种子 # 注释说明下面几行代码的作用
    np.random.seed(all_args.seed) # 设置NumPy随机种子
    random.seed(all_args.seed) # 设置Python随机种子
    torch.manual_seed(all_args.seed) # 设置PyTorch CPU随机种子
    torch.cuda.manual_seed_all(all_args.seed) # 设置PyTorch GPU随机种子
    
    # CUDA设置 # 注释说明下面的代码块作用
    if all_args.cuda and torch.cuda.is_available(): # 如果启用了CUDA并且CUDA可用
        logging.info("choose to use gpu...") # 记录使用GPU的日志信息
        device = torch.device("cuda:0") # 设置设备为第一个GPU
        torch.set_num_threads(all_args.n_training_threads) # 设置PyTorch线程数
        torch.backends.cudnn.deterministic = True # 设置cuDNN为确定性模式
        torch.backends.cudnn.benchmark = False # 设置cuDNN使用基准测试模式
        # 设置CUDA可见设备 # 如果有多个GPU，需要指定可见的GPU设备
        # os.environ["CUDA_VISIBLE_DEVICES"] = "1" # 设置可见的CUDA设备为设备1
    else: # 如果没有启用CUDA或CUDA不可用
        logging.info("choose to use cpu...") # 记录使用CPU的日志信息
        device = torch.device("cpu") # 设置设备为CPU
        torch.set_num_threads(all_args.n_training_threads) # 设置PyTorch线程数
    
    # 运行目录设置
    run_dir = Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/results") / all_args.env_name / all_args.scenario_name / all_args.algorithm_name / all_args.experiment_name # 构建运行结果目录路径
    if not run_dir.exists(): # 如果运行目录不存在
        os.makedirs(str(run_dir)) # 创建运行目录
    
    # wandb设置 # 注释说明下面的代码块作用
    if all_args.use_wandb: # 如果启用了Wandb
        run = wandb.init(config=all_args, # 初始化Wandb运行，传入配置参数
                         project=all_args.env_name, # 设置项目名称为环境名称
                         notes=socket.gethostname(), # 设置备注为主机名
                         name=f"{all_args.experiment_name}_seed{all_args.seed}", # 设置运行名称为实验名称加种子
                         group=all_args.scenario_name, # 设置分组为场景名称
                         dir=str(run_dir), # 设置运行目录
                         job_type="training", # 设置作业类型为训练
                         reinit=True) # 允许重新初始化
    else: # 如果没有启用Wandb
        if not run_dir.exists(): # 如果运行目录不存在
            curr_run = 'run1' # 设置当前运行为run1
        else: # 如果运行目录存在
            exst_run_nums = [int(str(folder.name).split('run')[1]) for folder in run_dir.iterdir() if str(folder.name).startswith('run')] # 获取已存在的运行编号列表
            if len(exst_run_nums) == 0: # 如果没有已存在的运行
                curr_run = 'run1' # 设置当前运行为run1
            else: # 如果有已存在的运行
                curr_run = 'run%i' % (max(exst_run_nums) + 1) # 设置当前运行为最大编号加1
        run_dir = run_dir / curr_run # 更新运行目录路径
        if not run_dir.exists(): # 如果更新后的运行目录不存在
            os.makedirs(str(run_dir)) # 创建运行目录
    
    setproctitle.setproctitle(str(all_args.algorithm_name) + "-" + str(all_args.env_name) + "-" + str(all_args.experiment_name) + "@" + str(all_args.user_name)) # 设置进程标题
    
    # 环境初始化 # 注释说明下面的代码作用
    envs = make_train_env(all_args) # 创建训练环境
    eval_envs = make_eval_env(all_args) if all_args.use_eval else None # 如果启用了评估则创建评估环境，否则为None
    
    render_mode = "txt" # 设置渲染模式为文本模式
    
    config = { # 创建配置字典
        "all_args": all_args, # 添加所有参数
        "envs": envs, # 添加训练环境
        "eval_envs": eval_envs, # 添加评估环境
        "device": device, # 添加设备信息
        "run_dir": run_dir, # 添加运行目录
        "render_mode": render_mode # 添加渲染模式
    }
    
    # 运行实验 # 注释说明下面的代码块作用
    if all_args.env_name == "MultipleCombat": # 如果环境名称为多体战斗环境
        runner = ShareJSBSimRunner(config) # 创建共享JSBSim运行器
    else: # 如果不是多体战斗环境
        if all_args.use_selfplay: # 如果启用了自博弈
            from runner.selfplay_jsbsim_runner import SelfplayJSBSimRunner as Runner # 从自博弈运行器模块导入自博弈JSBSim运行器
        else: # 如果没有启用自博弈
            from runner.jsbsim_runner import JSBSimRunner as Runner # 从运行器模块导入JSBSim运行器
        runner = Runner(config) # 创建运行器实例
    
    try: # 尝试执行训练
        runner.run() # 调用运行器的run方法开始训练
    except BaseException: # 捕获基础异常
        import traceback # 导入traceback模块用于异常追踪
        traceback.print_exc() # 打印异常追踪信息
    finally: # 最终处理块
        # 后处理 # 注释说明下面的代码作用
        envs.close() # 关闭训练环境
        
        if all_args.use_wandb: # 如果启用了Wandb
            run.finish() # 结束Wandb运行
    
    print("训练完成！") # 打印训练完成信息


if __name__ == "__main__": # 当脚本作为主程序运行时执行
    logging.basicConfig(level=logging.INFO, format="%(message)s") # 配置基本日志设置，级别为INFO，格式为仅消息内容
    main() # 调用主函数开始执行