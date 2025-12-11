"""
# @Author: ywwsnowboy@outlook.com
# @Date: 2025-10-20 18:51:49
# @LastEditors: ywwsnowboy@outlook.com
# @LastEditTime: 2025-10-20 21:07:11
# @FilePath: /CloseAirCombat/tests/test_jsbsim.py
# @Description: 
# @Input: 
# @Output: 
# @
# @Copyright (c) 2025 by ywwsnowboy@outlook.com, All Rights Reserved. 
"""
import sys  # 导入sys模块，用于系统相关的操作
import os  # 导入os模块，用于操作系统相关的操作
import pytest  # 导入pytest模块，用于测试框架
import torch  # 导入torch模块，用于深度学习框架
import random  # 导入random模块，用于生成随机数
import numpy as np  # 导入numpy模块，用于数值计算
from pathlib import Path  # 导入Path类，用于路径操作
from itertools import product  # 导入product函数，用于生成笛卡尔积
sys.path.append(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))  # 添加项目根目录到sys.path
from envs.JSBSim.envs.singlecontrol_env import SingleControlEnv  # 导入SingleControlEnv类，用于单控制环境
from envs.JSBSim.envs.singlecombat_env import SingleCombatEnv  # 导入SingleCombatEnv类，用于单战斗环境
from envs.JSBSim.envs.multiplecombat_env import MultipleCombatEnv  # 导入MultipleCombatEnv类，用于多战斗环境
from envs.env_wrappers import DummyVecEnv, SubprocVecEnv, ShareDummyVecEnv, ShareSubprocVecEnv  # 导入环境包装器类


class TestSingleControlEnv:  # 定义测试单控制环境的类

    def test_env(self):  # 定义测试环境的方法
        # Env Settings test
        env = SingleControlEnv("1/heading")  # 创建单控制环境实例
        assert env.num_agents == 1  # 断言环境中代理数量为1
        for agent in env.agents.values():  # 遍历环境中的所有代理
            assert len(agent.partners) == 0  # 断言代理的合作伙伴数量为0
            assert len(agent.enemies) == 0  # 断言代理的敌人数量为0
        action_space = env.action_space  # 获取环境的动作空间

        # DataType test
        obs_shape = (env.num_agents, *env.observation_space.shape)  # 定义观测形状
        act_shape = (env.num_agents, *env.action_space.shape)  # 定义动作形状
        reward_shape = (env.num_agents, 1)  # 定义奖励形状
        done_shape = (env.num_agents, 1)  # 定义完成标志形状

        env.seed(0)  # 设置环境随机种子
        action_space.seed(0)  # 设置动作空间随机种子
        obs = env.reset()  # 重置环境并获取初始观测
        assert obs.shape == obs_shape  # 断言观测形状正确

        obs_buf = [obs]  # 初始化观测缓冲区
        act_buf = []  # 初始化动作缓冲区
        rew_buf = []  # 初始化奖励缓冲区
        done_buff = []  # 初始化完成标志缓冲区
        while True:  # 开始环境交互循环
            actions = np.array([action_space.sample() for _ in range(env.num_agents)])  # 采样动作
            obs, reward, done, info = env.step(actions)  # 执行动作并获取结果
            assert obs.shape == obs_shape and actions.shape == act_shape \
                and reward.shape == reward_shape and done.shape == done_shape  # 断言数据形状正确
            act_buf.append(actions)  # 将动作添加到缓冲区
            obs_buf.append(obs)  # 将观测添加到缓冲区
            rew_buf.append(reward)  # 将奖励添加到缓冲区
            done_buff.append(done)  # 将完成标志添加到缓冲区
            if done:  # 如果环境已完成
                assert env.current_step <= env.max_steps  # 断言当前步数不超过最大步数
                break  # 退出循环

        # Repetition test (same seed => same data)
        env.seed(0)  # 重新设置环境随机种子
        obs = env.reset()  # 重置环境并获取初始观测
        t = 0  # 初始化时间步
        assert np.linalg.norm(obs - obs_buf[t]) < 1e-8  # 断言观测与缓冲区中数据一致
        while t < len(done_buff):  # 遍历缓冲区中的数据
            obs, reward, done, info = env.step(act_buf[t])  # 执行动作并获取结果
            assert np.linalg.norm(obs - obs_buf[t + 1]) < 1e-8 \
                and np.all(reward == rew_buf[t]) and np.all(done == done_buff[t])  # 断言结果与缓冲区中数据一致
            t += 1  # 增加时间步

    @pytest.mark.parametrize("vecenv", [DummyVecEnv, SubprocVecEnv])  # 参数化装饰器，测试不同的向量环境
    def test_vec_env(self, vecenv):  # 定义测试向量环境的方法
        parallel_num = 4  # 定义并行环境数量
        envs = vecenv([lambda: SingleControlEnv("1/heading") for _ in range(parallel_num)])  # 创建向量环境实例

        # DataType test
        obs_shape = (parallel_num, envs.num_agents, *envs.observation_space.shape)  # 定义观测形状
        act_shape = (parallel_num, envs.num_agents, *envs.action_space.shape)  # 定义动作形状
        reward_shape = (parallel_num, envs.num_agents, 1)  # 定义奖励形状
        done_shape = (parallel_num, envs.num_agents, 1)  # 定义完成标志形状

        obss = envs.reset()  # 重置向量环境并获取初始观测
        assert obss.shape == obs_shape  # 断言观测形状正确

        actions = np.array([[envs.action_space.sample() for _ in range(envs.num_agents)] for _ in range(parallel_num)])  # 采样动作
        while True:  # 开始环境交互循环
            obss, rewards, dones, infos = envs.step(actions)  # 执行动作并获取结果
            assert obss.shape == obs_shape and actions.shape == act_shape \
                and rewards.shape == reward_shape and dones.shape == done_shape \
                and infos.shape[0] == parallel_num and isinstance(infos[0], dict)  # 断言数据形状正确
            # terminate if any of the parallel envs has been done
            if np.any(dones):  # 如果有任何环境已完成
                break  # 退出循环
        envs.close()  # 关闭向量环境


class TestSingleCombatEnv:  # 定义测试单战斗环境的类

    @pytest.mark.parametrize("config", ["1v1/NoWeapon/vsBaseline", "1v1/NoWeapon/Selfplay",
                                        "1v1/DodgeMissile/vsBaseline", "1v1/DodgeMissile/Selfplay",
                                        "1v1/DodgeMissile/HierarchyVsBaseline", "1v1/DodgeMissile/HierarchySelfplay"])  # 参数化装饰器，测试不同的配置
    def test_env(self, config):  # 定义测试环境的方法
        # Env Settings test
        env = SingleCombatEnv(config)  # 创建单战斗环境实例
        for agent in env.agents.values():  # 遍历环境中的所有代理
            assert len(agent.partners) == 0  # 断言代理的合作伙伴数量为0
            assert len(agent.enemies) == 1  # 断言代理的敌人数量为1
        action_space = env.action_space  # 获取环境的动作空间

        # DataType test
        obs_shape = (env.num_agents, *env.observation_space.shape)  # 定义观测形状
        reward_shape = (env.num_agents, 1)  # 定义奖励形状
        done_shape = (env.num_agents, 1)  # 定义完成标志形状

        env.seed(0)  # 设置环境随机种子
        action_space.seed(0)  # 设置动作空间随机种子
        obs = env.reset()  # 重置环境并获取初始观测
        assert obs.shape == obs_shape  # 断言观测形状正确

        obs_buf = [obs]  # 初始化观测缓冲区
        act_buf = []  # 初始化动作缓冲区
        rew_buf = []  # 初始化奖励缓冲区
        done_buff = []  # 初始化完成标志缓冲区
        while True:  # 开始环境交互循环
            # Legal action inputs: List / np.ndarray
            if env.current_step % 2 == 0:  # 如果当前步数为偶数
                actions = [action_space.sample() for _ in range(env.num_agents)]  # 采样动作列表
            else:  # 如果当前步数为奇数
                actions = np.array([action_space.sample() for _ in range(env.num_agents)])  # 采样动作数组
            obs, rewards, dones, info = env.step(actions)  # 执行动作并获取结果
            assert obs.shape == obs_shape and rewards.shape == reward_shape and dones.shape == done_shape  # 断言数据形状正确
            # save previous data
            act_buf.append(actions)  # 将动作添加到缓冲区
            obs_buf.append(obs)  # 将观测添加到缓冲区
            rew_buf.append(rewards)  # 将奖励添加到缓冲区
            done_buff.append(dones)  # 将完成标志添加到缓冲区
            if np.all(dones):  # 如果所有环境都已完成
                assert env.current_step <= env.max_steps  # 断言当前步数不超过最大步数
                break  # 退出循环

        # Repetition test (same seed => same data)
        env.seed(0)  # 重新设置环境随机种子
        obs = env.reset()  # 重置环境并获取初始观测
        t = 0  # 初始化时间步
        assert np.linalg.norm(obs - obs_buf[t]) < 1e-8  # 断言观测与缓冲区中数据一致
        while t < len(done_buff):  # 遍历缓冲区中的数据
            obs, rewards, dones, info = env.step(act_buf[t])  # 执行动作并获取结果
            assert np.linalg.norm(obs - obs_buf[t + 1]) < 1e-8 \
                and np.all(rewards == rew_buf[t]) and np.all(dones == done_buff[t])  # 断言结果与缓冲区中数据一致
            t += 1  # 增加时间步

    @pytest.mark.parametrize("config", ["1v1/NoWeapon/vsBaseline", "1v1/NoWeapon/Selfplay"])  # 参数化装饰器，测试不同的配置
    def test_agent_crash(self, config):  # 定义测试代理坠毁的方法
        # if no weapon, once enemy die, env terminate!
        env = SingleCombatEnv(config)  # 创建单战斗环境实例
        env.seed(0)  # 设置环境随机种子
        obs = env.reset()  # 重置环境并获取初始观测
        env.agents[env.ego_ids[0]].crash()  # 使代理坠毁
        actions = np.array([env.action_space.sample() for _ in range(env.num_agents)])  # 采样动作
        obs, rewards, dones, info = env.step(actions)  # 执行动作并获取结果
        assert np.min(rewards) < -100  # crash reward!  # 断言奖励小于-100（坠毁奖励）
        assert np.all(dones)  # 断言所有环境都已完成

    @pytest.mark.parametrize("config", ["1v1/DodgeMissile/vsBaseline", "1v1/DodgeMissile/Selfplay"])  # 参数化装饰器，测试不同的配置
    def test_agent_shotdown(self, config):  # 定义测试代理被击落的方法
        # if has weapon, once enemy die, env terminate until no missile warning!
        env = SingleCombatEnv(config)  # 创建单战斗环境实例
        env.seed(0)  # 设置环境随机种子
        obs = env.reset()  # 重置环境并获取初始观测
        crash_id = env.ego_ids[0]   # ego shotdown  # 获取代理ID
        while True:  # 开始环境交互循环
            # mannual crash
            if env.current_step == 1:  # 如果当前步数为1
                from envs.JSBSim.core.simulatior import MissileSimulator  # 导入导弹模拟器
                env.add_temp_simulator(MissileSimulator.create(env.agents[crash_id], env.agents[crash_id].enemies[0], 'C0000'))  # 添加临时模拟器
                env.agents[crash_id].shotdown()  # 使代理被击落
                crash_obs = obs[0]  # 保存坠毁观测
            actions = np.array([env.action_space.sample() for _ in range(env.num_agents)])  # 采样动作

            obs, rewards, dones, info = env.step(actions)  # 执行动作并获取结果

            if np.all(dones):  # 如果所有环境都已完成
                break  # 退出循环
            elif env.current_step == 2:  # 如果当前步数为2
                assert np.min(rewards) < -50  # shot down reward!  # 断言奖励小于-50（被击落奖励）
            elif env.current_step > 2:  # 如果当前步数大于2
                # ego obs is not changed!
                assert dones[0][0] == True \
                    and np.linalg.norm(obs[0, :9] - crash_obs[:9]) < 1e-8 \
                    and rewards[0][0] == 0.0 \
                    and any([missile.is_alive for missile in env.agents[crash_id].launch_missiles])  # 断言观测未改变且奖励为0

    @pytest.mark.parametrize("vecenv, config", list(product(
        [DummyVecEnv, SubprocVecEnv], ["1v1/DodgeMissile/Selfplay", "1v1/DodgeMissile/HierarchyVsBaseline"])))  # 参数化装饰器，测试不同的配置
    def test_vec_env(self, vecenv, config):  # 定义测试向量环境的方法
        parallel_num = 4  # 定义并行环境数量
        envs = vecenv([lambda: SingleCombatEnv(config) for _ in range(parallel_num)])  # 创建向量环境实例

        # DataType test
        obs_shape = (parallel_num, envs.num_agents, *envs.observation_space.shape)  # 定义观测形状
        reward_shape = (parallel_num, envs.num_agents, 1)  # 定义奖励形状
        done_shape = (parallel_num, envs.num_agents, 1)  # 定义完成标志形状

        obss = envs.reset()  # 重置向量环境并获取初始观测
        assert obss.shape == obs_shape  # 断言观测形状正确

        # Legal action inputs: List / np.ndarray (first ego, then enm)
        actions = [[envs.action_space.sample() for _ in range(envs.num_agents)] for _ in range(parallel_num)]  # 采样动作
        while True:  # 开始环境交互循环
            obss, rewards, dones, infos = envs.step(actions)  # 执行动作并获取结果
            # check parallel env's data type
            assert obss.shape == obs_shape and rewards.shape == reward_shape and dones.shape == done_shape \
                and infos.shape[0] == parallel_num and isinstance(infos[0], dict)  # 断言数据形状正确
            # terminate if any of the parallel envs has been done
            if np.any(np.all(dones, axis=1)):  # 如果有任何环境已完成
                break  # 退出循环
        envs.close()  # 关闭向量环境


class TestJSBSimRunner:  # 定义测试JSBSim运行器的类

    @pytest.mark.parametrize("args", [
        "--env-name SingleControl --algorithm-name ppo --scenario-name 1/heading",
        "--env-name SingleCombat --algorithm-name ppo --scenario-name 1v1/DodgeMissile/Selfplay --use-selfplay --selfplay-algorithm fsp",
        "--env-name SingleCombat --algorithm-name ppo --scenario-name 1v1/DodgeMissile/vsBaseline",
        "--env-name SingleCombat --algorithm-name ppo --scenario-name 1v1/DodgeMissile/HierarchySelfplay",  # whether to use selfplay is optional
        "--env-name SingleCombat --algorithm-name ppo --scenario-name 1v1/DodgeMissile/HierarchyVsBaseline"])  # 参数化装饰器，测试不同的参数
    def test_training(self, args):  # 定义测试训练的方法
        from scripts.train.train_jsbsim import make_train_env, make_eval_env, parse_args, get_config, Runner  # 导入训练相关函数
        args += ' --experiment-name pytest --seed 1 --n-training-threads 1 --n-rollout-threads 5 --cuda' \
                ' --log-interval 1 --save-interval 1 --use-eval --eval-interval 1 --eval-episodes 10' \
                ' --num-mini-batch 5 --buffer-size 1000 --num-env-steps 1e4' \
                ' --lr 3e-4 --gamma 0.99 --ppo-epoch 4 --clip-params 0.2 --max-grad-norm 2 --entropy-coef 1e-3' \
                ' --hidden-size 32 --act-hidden-size 32 --recurrent-hidden-size 32 --recurrent-hidden-layers 1 --data-chunk-length 8'  # 添加训练参数
        args = args.split(' ')  # 分割参数字符串
        parser = get_config()  # 获取配置解析器
        all_args = parse_args(args, parser)  # 解析参数

        # seed
        np.random.seed(all_args.seed)  # 设置numpy随机种子
        random.seed(all_args.seed)  # 设置random随机种子
        torch.manual_seed(all_args.seed)  # 设置torch随机种子
        torch.cuda.manual_seed_all(all_args.seed)  # 设置cuda随机种子

        # cuda
        if all_args.cuda and torch.cuda.is_available():  # 如果使用cuda且可用
            device = torch.device("cuda:0")  # use cude mask to control using which GPU  # 设置设备为cuda
            torch.set_num_threads(all_args.n_training_threads)  # 设置线程数
            torch.backends.cudnn.deterministic = True  # 设置cudnn为确定性模式
            torch.backends.cudnn.benchmark = True  # 设置cudnn为基准模式
        else:  # 如果不使用cuda或不可用
            device = torch.device("cpu")  # 设置设备为cpu
            torch.set_num_threads(all_args.n_training_threads)  # 设置线程数

        # run dir
        run_dir = Path(os.path.dirname(os.path.abspath(__file__)) + "/results") \
            / all_args.env_name / all_args.scenario_name / all_args.algorithm_name / all_args.experiment_name  # 定义运行目录
        assert not all_args.use_wandb  # 断言不使用wandb
        if not run_dir.exists():  # 如果运行目录不存在
            os.makedirs(str(run_dir))  # 创建运行目录
        # env init
        assert all_args.use_eval  # 断言使用评估环境
        envs = make_train_env(all_args)  # 创建训练环境
        eval_envs = make_eval_env(all_args)  # 创建评估环境

        config = {
            "all_args": all_args,
            "envs": envs,
            "eval_envs": eval_envs,
            "device": device,
            "run_dir": run_dir
        }  # 定义配置字典

        # run experiments
        runner = Runner(config)  # 创建运行器实例
        runner.run()  # 运行实验

        # post process
        envs.close()  # 关闭环境


class TestMultipleCombatEnv:  # 定义测试多战斗环境的类

    @pytest.mark.parametrize("config", ["2v2/NoWeapon/Selfplay", "2v2/NoWeapon/HierarchySelfplay",
                                        "2v2/ShootMissile/HierarchySelfplay"])  # 参数化装饰器，测试不同的配置
    def test_env(self, config):  # 定义测试环境的方法
        # Env Settings test
        env = MultipleCombatEnv(config)  # 创建多战斗环境实例
        assert env.num_agents == 4  # 断言环境中代理数量为4
        for agent in env.agents.values():  # 遍历环境中的所有代理
            assert len(agent.partners) == 1  # 断言代理的合作伙伴数量为1
            assert len(agent.enemies) == 2  # 断言代理的敌人数量为2

        obs_shape = (env.num_agents, *env.observation_space.shape)  # 定义观测形状
        share_obs_shape = (env.num_agents, *env.share_observation_space.shape)  # 定义共享观测形状
        reward_shape = (env.num_agents, 1)  # 定义奖励形状
        done_shape = (env.num_agents, 1)  # 定义完成标志形状

        # DataType test
        env.seed(0)  # 设置环境随机种子
        env.action_space.seed(0)  # 设置动作空间随机种子
        obs, share_obs = env.reset()  # 重置环境并获取初始观测和共享观测
        assert obs.shape == obs_shape and share_obs.shape == share_obs_shape  # 断言观测形状正确

        obs_buf = [obs]  # 初始化观测缓冲区
        share_buf = [share_obs]  # 初始化共享观测缓冲区
        act_buf = []  # 初始化动作缓冲区
        rew_buf = []  # 初始化奖励缓冲区
        done_buff = []  # 初始化完成标志缓冲区
        while True:  # 开始环境交互循环
            actions = [env.action_space.sample() for _ in range(env.num_agents)]  # 采样动作
            obs, share_obs, rewards, dones, info = env.step(actions)  # 执行动作并获取结果
            assert obs.shape == obs_shape and rewards.shape == reward_shape and dones.shape == done_shape and share_obs_shape  # 断言数据形状正确
            # save previous data
            obs_buf.append(obs)  # 将观测添加到缓冲区
            share_buf.append(share_obs)  # 将共享观测添加到缓冲区
            act_buf.append(actions)  # 将动作添加到缓冲区
            rew_buf.append(rewards)  # 将奖励添加到缓冲区
            done_buff.append(dones)  # 将完成标志添加到缓冲区
            if np.any(dones[0]):  # 如果有任何环境已完成
                assert env.current_step <= env.max_steps  # 断言当前步数不超过最大步数
                break  # 退出循环

        # Repetition test (same seed => same data)
        env.seed(0)  # 重新设置环境随机种子
        obs, share_obs = env.reset()  # 重置环境并获取初始观测和共享观测
        t = 0  # 初始化时间步
        assert np.linalg.norm(obs - obs_buf[t]) < 1e-8 \
            and np.linalg.norm(share_obs - share_buf[t]) < 1e-8  # 断言观测与缓冲区中数据一致
        while t < len(done_buff):  # 遍历缓冲区中的数据
            obs, share_obs, rewards, dones, info = env.step(act_buf[t])  # 执行动作并获取结果
            assert np.linalg.norm(obs - obs_buf[t + 1]) < 1e-8 \
                and np.linalg.norm(share_obs - share_buf[t+1]) < 1e-8 \
                and np.all(rewards == rew_buf[t]) and np.all(dones == done_buff[t])  # 断言结果与缓冲区中数据一致
            t += 1  # 增加时间步

    def test_agent_die(self):  # 定义测试代理死亡的方法
        env = MultipleCombatEnv("2v2/NoWeapon/Selfplay")  # 创建多战斗环境实例
        uid = list(env.agents.keys())[0]  # 获取代理ID
        partner_id = env.agents[uid].partners[0].uid  # 获取合作伙伴ID
        enemy0_id = env.agents[uid].enemies[0].uid  # 获取敌人0的ID
        enemy1_id = env.agents[uid].enemies[1].uid  # 获取敌人1的ID
        env.seed(0)  # 设置环境随机种子
        env.reset()  # 重置环境
        while True:  # 开始环境交互循环
            actions = [np.array([20, 18.6, 20, 0]) for _ in range(env.num_agents)]  # 定义动作
            if env.current_step == 20:  # 如果当前步数为20
                env.agents[partner_id].crash()  # 使合作伙伴坠毁
            if env.current_step == 40:  # 如果当前步数为40
                env.agents[enemy0_id].crash()  # 使敌人0坠毁
            if env.current_step == 60:  # 如果当前步数为60
                env.agents[enemy1_id].crash()  # 使敌人1坠毁

            obs, share_obs, rewards, dones, info = env.step(actions)  # 执行动作并获取结果
            rewards = env._unpack(rewards)  # 解包奖励
            dones = env._unpack(dones)  # 解包完成标志
            if env.current_step > 20:  # 如果当前步数大于20
                assert dones[partner_id] == True and rewards[partner_id] == 0.0  # 断言合作伙伴已完成且奖励为0
                if env.current_step > 40:  # 如果当前步数大于40
                    assert dones[enemy0_id] == True and rewards[enemy0_id] == 0.0  # 断言敌人0已完成且奖励为0
            if env.current_step == 61:  # 如果当前步数为61
                assert np.all(list(dones.values()))  # 断言所有代理都已完成
                break  # 退出循环

        # if has weapon, once all enemies die, env terminate until no missile warning!
        env.seed(0)  # 重新设置环境随机种子
        env.reset()  # 重置环境
        while True:  # 开始环境交互循环
            actions = [np.array([20, 18.6, 20, 0]) for _ in range(env.num_agents)]  # 定义动作

            if env.current_step == 20:  # 如果当前步数为20
                env.agents[enemy0_id].crash()  # 使敌人0坠毁
            if env.current_step == 40:  # 如果当前步数为40
                env.agents[enemy1_id].crash()  # 使敌人1坠毁
                from envs.JSBSim.core.simulatior import MissileSimulator  # 导入导弹模拟器
                env.add_temp_simulator(MissileSimulator.create(env.agents[enemy1_id], env.agents[uid], uid="C0000"))  # 添加临时模拟器

            obs, share_obs, rewards, dones, info = env.step(actions)  # 执行动作并获取结果
            rewards = env._unpack(rewards)  # 解包奖励
            dones = env._unpack(dones)  # 解包完成标志
            if env.current_step > 20:  # 如果当前步数大于20
                assert dones[enemy0_id] == True and rewards[enemy0_id] == 0.0  # 断言敌人0已完成且奖励为0
                if env.current_step > 40:  # 如果当前步数大于40
                    assert dones[enemy1_id] == True and rewards[enemy1_id] == 0.0  # 断言敌人1已完成且奖励为0
            if np.all(list(dones.values())):  # 如果所有代理都已完成
                assert not env._tempsims["C0000"].is_alive  # 断言临时模拟器不活跃
                break  # 退出循环

    @pytest.mark.parametrize("vecenv, config", list(product(
        [ShareDummyVecEnv, ShareSubprocVecEnv], ["2v2/NoWeapon/Selfplay", "2v2/NoWeapon/HierarchySelfplay",
                                        "2v2/ShootMissile/HierarchySelfplay"])))  # 参数化装饰器，测试不同的配置
    def test_vec_env(self, vecenv, config):  # 定义测试向量环境的方法
        parallel_num = 4  # 定义并行环境数量
        envs = vecenv([lambda: MultipleCombatEnv(config) for _ in range(parallel_num)])  # 创建向量环境实例
        assert envs.num_agents == 4  # 断言环境中代理数量为4
        obs_shape = (parallel_num, envs.num_agents, *envs.observation_space.shape)  # 定义观测形状
        share_obs_shape = (parallel_num, envs.num_agents, *envs.share_observation_space.shape)  # 定义共享观测形状
        reward_shape = (parallel_num, envs.num_agents, 1)  # 定义奖励形状
        done_shape = (parallel_num, envs.num_agents, 1)  # 定义完成标志形状

        # DataType test
        obs, share_obs = envs.reset()  # 重置向量环境并获取初始观测和共享观测
        assert obs.shape == obs_shape and share_obs.shape == share_obs_shape  # 断言观测形状正确
        while True:  # 开始环境交互循环
            actions = np.array([[envs.action_space.sample() for _ in range(envs.num_agents)] for _ in range(parallel_num)])  # 采样动作
            obs, share_obs, rewards, dones, info = envs.step(actions)  # 执行动作并获取结果
            assert obs.shape == obs_shape and rewards.shape == reward_shape and dones.shape == done_shape and share_obs_shape  # 断言数据形状正确
            break  # 退出循环
        envs.close()  # 关闭向量环境
