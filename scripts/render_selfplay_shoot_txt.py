"""
# @Author: m0_66238629@noreply.gitcode.com
# @Date: 2025-12-01 22:21:35
# @LastEditors: m0_66238629@noreply.gitcode.com
# @LastEditTime: 2025-12-02 14:55:04
# @FilePath: /AirCombat/scripts/render_selfplay_shoot_txt.py
# @Description: 
# @Input: 
# @Output: 
# @
# @Copyright (c) 2025 by ywwsnowboy@outlook.com, All Rights Reserved. 
"""
#!/usr/bin/env python3 # 指定解释器
"""
测试/渲染脚本：单对单导弹射击层次自博弈
用于加载训练好的模型并生成Tacview可读的txt/acmi文件
"""

import sys # 导入系统模块
import os # 导入操作系统模块
import logging # 导入日志模块
import random # 导入随机数模块
import numpy as np # 导入NumPy库
import torch # 导入PyTorch库
import setproctitle # 导入进程命名模块
from pathlib import Path # 导入路径处理模块

# 添加项目根目录到Python路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.realpath(__file__)))) # 将项目根目录添加到系统路径中

from config import get_config # 导入配置获取函数
from runner.share_jsbsim_runner import ShareJSBSimRunner # 导入共享JSBSim运行器
from envs.JSBSim.envs import SingleCombatEnv, SingleControlEnv, MultipleCombatEnv # 导入各种战斗环境
from envs.env_wrappers import SubprocVecEnv, DummyVecEnv, ShareSubprocVecEnv, ShareDummyVecEnv # 导入环境包装器

def make_render_env(all_args): # 定义创建渲染环境的函数
    def get_env_fn(rank): # 定义获取环境实例的内部函数
        def init_env(): # 定义初始化环境的内部函数
            if all_args.env_name == "SingleCombat": # 如果环境名称是SingleCombat
                env = SingleCombatEnv(all_args.scenario_name) # 创建单机战斗环境
            elif all_args.env_name == "SingleControl": # 如果环境名称是SingleControl
                env = SingleControlEnv(all_args.scenario_name) # 创建单机控制环境
            elif all_args.env_name == "MultipleCombat": # 如果环境名称是MultipleCombat
                env = MultipleCombatEnv(all_args.scenario_name) # 创建多机战斗环境
            else: # 如果环境名称不支持
                logging.error("Can not support the " + all_args.env_name + "environment.") # 记录错误日志
                raise NotImplementedError # 抛出未实现异常
            env.seed(all_args.seed + rank * 1000) # 设置环境种子
            return env # 返回环境实例
        return init_env # 返回初始化环境函数
    if all_args.env_name == "MultipleCombat": # 如果是多机战斗环境
        return ShareDummyVecEnv([get_env_fn(0)]) # 返回共享虚拟向量环境
    else: # 否则
        return DummyVecEnv([get_env_fn(0)]) # 返回虚拟向量环境

def parse_args(parser): # 定义参数解析函数
    env = "SingleCombat" # 设置环境名称变量
    scenario = "1v1/ShootMissile/HierarchySelfplay" # 设置场景名称变量
    algo = "ppo" # 设置算法名称变量
    exp = "v1" # 设置实验名称变量
    seed = 1 # 设置随机种子变量

    # 设置默认参数，与训练脚本保持一致
    parser.set_defaults(**{ # 设置解析器的默认参数
        "env_name": env, # 设置环境名称
        "algorithm_name": algo, # 设置算法名称
        "scenario_name": scenario, # 设置场景名称
        "experiment_name": exp, # 设置实验名称
        "seed": seed, # 设置随机种子
        "n_training_threads": 1, # 设置训练线程数
        "n_rollout_threads": 1, # 渲染时通常为1 # 设置回放线程数
        "cuda": True, # 设置是否使用CUDA
        "use_selfplay": True, # 设置是否使用自博弈
        "selfplay_algorithm": "fsp", # 设置自博弈算法
        "n_choose_opponents": 1, # 设置选择对手的数量
        "use_eval": False, # 渲染模式不需要评估 # 设置是否使用评估
        "num_mini_batch": 5, # 设置小批量数量
        "buffer_size": 3000, # 设置缓冲区大小
        "num_env_steps": 100000000, # 设置环境步数
        "lr": 3e-4, # 设置学习率
        "gamma": 0.99, # 设置折扣因子
        "ppo_epoch": 4, # 设置PPO时期数
        "clip_param": 0.2, # 设置裁剪参数
        "max_grad_norm": 2, # 设置最大梯度范数
        "entropy_coef": 1e-3, # 设置熵系数
        "hidden_size": "128 128", # 设置隐藏层大小
        "act_hidden_size": "128 128", # 设置动作隐藏层大小
        "recurrent_hidden_size": 128, # 设置循环隐藏层大小
        "recurrent_hidden_layers": 1, # 设置循环隐藏层层数
        "data_chunk_length": 8, # 设置数据块长度
        "user_name": "jyh", # 设置用户名
        "use_prior": True, # 设置是否使用先验
        # Render specific defaults
        "render_opponent_index": "latest", # 设置渲染对手索引
        "render_index": "latest", # 设置渲染索引
        "use_wandb": False, # 渲染脚本不需要 wandb # 设置不使用WandB
        "use_eval": True, # 设置为True以初始化eval_opponent_policy # 设置使用评估模式以初始化对手策略
    }) # 结束默认参数设置
    
    all_args = parser.parse_args() # 解析参数
    return all_args # 返回所有参数

def main(): # 定义主函数
    parser = get_config() # 获取配置解析器
    all_args = parse_args(parser) # 解析参数
    
    # 如果没有指定模型目录，尝试自动查找最新的训练结果
    if all_args.model_dir is None: # 如果未指定模型目录
        base_dir = Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/results") / all_args.env_name / all_args.scenario_name / all_args.algorithm_name / all_args.experiment_name # 构建基础目录路径
        if base_dir.exists(): # 如果基础目录存在
            runs = [d for d in base_dir.iterdir() if d.is_dir() and d.name.startswith('run')] # 获取所有以run开头的目录
            if runs: # 如果存在run目录
                # 找到数字最大的 run 目录
                try: # 尝试执行
                    latest_run = max(runs, key=lambda p: int(p.name.replace('run', ''))) # 找到最新的run目录
                    all_args.model_dir = str(latest_run) # 设置模型目录为最新run目录
                    print(f"Auto-detected latest model directory: {all_args.model_dir}") # 打印检测到的模型目录
                except ValueError: # 如果发生值错误
                    print("Found run directories but could not parse numbers. Please specify --model_dir") # 打印错误信息
                    return # 返回退出
            else: # 如果没有找到run目录
                 print(f"No run directory found in {base_dir}. Please specify --model_dir") # 打印错误信息
                 return # 返回退出
        else: # 如果基础目录不存在
            print(f"Base directory {base_dir} does not exist. Please specify --model_dir") # 打印错误信息
            return # 返回退出

    # Seed
    np.random.seed(all_args.seed) # 设置NumPy随机种子
    random.seed(all_args.seed) # 设置Random随机种子
    torch.manual_seed(all_args.seed) # 设置PyTorch随机种子
    torch.cuda.manual_seed_all(all_args.seed) # 设置PyTorch CUDA随机种子
    
    # CUDA
    if all_args.cuda and torch.cuda.is_available(): # 如果开启CUDA且CUDA可用
        logging.info("choose to use gpu...") # 记录使用GPU的信息
        device = torch.device("cuda:0") # 设置设备为CUDA:0
        torch.set_num_threads(all_args.n_training_threads) # 设置PyTorch线程数
        torch.backends.cudnn.deterministic = True # 设置CUDNN为确定性模式
        torch.backends.cudnn.benchmark = True # 设置CUDNN为基准模式
    else: # 否则
        logging.info("choose to use cpu...") # 记录使用CPU的信息
        device = torch.device("cpu") # 设置设备为CPU
        torch.set_num_threads(all_args.n_training_threads) # 设置PyTorch线程数
    
    # Run dir (这里复用模型目录作为输出目录)
    run_dir = Path(all_args.model_dir) # 将模型目录作为运行目录
    
    setproctitle.setproctitle(str(all_args.algorithm_name) + "-" + str(all_args.env_name) + "-" + str(all_args.experiment_name) + "@" + str(all_args.user_name)) # 设置进程标题
    
    # Env
    envs = make_render_env(all_args) # 创建渲染环境
    eval_envs = None # 初始化评估环境为None
    
    # 设置渲染模式为txt
    all_args.render_mode = "txt" # 设置渲染模式为txt
    
    config = { # 创建配置字典
        "all_args": all_args, # 包含所有参数
        "envs": envs, # 包含环境
        "eval_envs": eval_envs, # 包含评估环境
        "num_agents": envs.num_agents, # 使用环境中的 num_agents # 设置智能体数量
        "device": device, # 设置设备
        "run_dir": run_dir, # 设置运行目录
        "render_mode": "txt" # 显式添加到 config 中 # 设置渲染模式
    } # 结束配置字典
    
    # 补充 num_agents 到 all_args 以防其他地方需要
    all_args.num_agents = envs.num_agents # 将智能体数量添加到all_args中

    # Runner
    if all_args.env_name == "MultipleCombat": # 如果是多机战斗
        runner = ShareJSBSimRunner(config) # 使用ShareJSBSimRunner
    else: # 否则
        if all_args.use_selfplay: # 如果使用自博弈
            from runner.selfplay_jsbsim_runner import SelfplayJSBSimRunner as Runner # 导入SelfplayJSBSimRunner
        else: # 否则
            from runner.jsbsim_runner import JSBSimRunner as Runner # 导入JSBSimRunner
        runner = Runner(config) # 实例化运行器
    
    logging.info("Start rendering...") # 记录开始渲染的信息
    try: # 尝试执行
        runner.render() # 调用渲染方法
    except Exception as e: # 如果发生异常
        logging.error(f"Error during rendering: {e}") # 记录渲染错误
        import traceback # 导入traceback模块
        traceback.print_exc() # 打印异常堆栈
    finally: # 最终执行
        envs.close() # 关闭环境
    
    print("\n渲染完成！") # 打印渲染完成信息
    print(f"Tacview文件已保存至: {run_dir}") # 打印Tacview文件保存路径
    print(f"文件名通常为: {all_args.experiment_name}.txt.acmi") # 打印文件名提示

if __name__ == "__main__": # 如果是主程序运行
    logging.basicConfig(level=logging.INFO, format="%(message)s") # 配置日志格式
    main() # 调用主函数
