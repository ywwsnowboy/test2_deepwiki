"""
# @Author: ywwsnowboy@outlook.com
# @Date: 2025-10-20 18:51:49
# @LastEditors: ywwsnowboy@outlook.com
# @LastEditTime: 2025-10-20 23:30:28
# @FilePath: /CloseAirCombat/algorithms/utils/selfplay.py
# @Description: 
# @Input: 
# @Output: 
# @
# @Copyright (c) 2025 by ywwsnowboy@outlook.com, All Rights Reserved. 
"""
import numpy as np  # 导入numpy库，用于数值计算
from typing import Dict, List  # 从typing模块导入Dict和List类型提示
from abc import ABC, abstractstaticmethod  # 从abc模块导入ABC抽象基类和abstractstaticmethod装饰器


def get_algorithm(algo_name):  # 定义获取算法类的函数，接收算法名称参数
    if algo_name == 'sp':  # 如果算法名称是'sp'
        return SP  # 返回SP类
    elif algo_name == 'fsp':  # 如果算法名称是'fsp'
        return FSP  # 返回FSP类
    elif algo_name == 'pfsp':  # 如果算法名称是'pfsp'
        return PFSP  # 返回PFSP类
    else:  # 其他情况
        raise NotImplementedError("Unknown algorithm {}".format(algo_name))  # 抛出未实现错误，提示未知算法


class SelfplayAlgorithm(ABC):  # 定义自博弈算法抽象基类，继承自ABC

    @abstractstaticmethod  # 使用抽象静态方法装饰器
    def choose(agents_elo: Dict[str, float], **kwargs) -> str:  # 定义选择对手的抽象静态方法，接收智能体elo字典和可变关键字参数，返回字符串类型
        pass  # 占位符

    @abstractstaticmethod  # 使用抽象静态方法装饰器
    def update(agents_elo: Dict[str, float], eval_results: Dict[str, List[float]], **kwargs) -> None:  # 定义更新elo评分的抽象静态方法，接收智能体elo字典、评估结果字典和可变关键字参数，无返回值
        pass  # 占位符


class SP(SelfplayAlgorithm):  # 定义SP类，继承自SelfplayAlgorithm

    @staticmethod  # 使用静态方法装饰器
    def choose(agents_elo: Dict[str, float], **kwargs) -> str:  # 定义选择对手的静态方法，返回最新的智能体
        return list(agents_elo.keys())[-1]  # 返回智能体列表中的最后一个（最新）智能体

    @staticmethod  # 使用静态方法装饰器
    def update(agents_elo: Dict[str, float], eval_results: Dict[str, List[float]], **kwargs) -> None:  # 定义更新elo评分的静态方法，但不实现具体逻辑
        pass  # 占位符，不执行任何操作


class FSP(SelfplayAlgorithm):  # 定义FSP类，继承自SelfplayAlgorithm

    @staticmethod  # 使用静态方法装饰器
    def choose(agents_elo: Dict[str, float], **kwargs) -> str:  # 定义选择对手的静态方法，随机选择一个智能体
        return np.random.choice(list(agents_elo.keys()))  # 从智能体列表中随机选择一个

    @staticmethod  # 使用静态方法装饰器
    def update(agents_elo: Dict[str, float], eval_results: Dict[str, List[float]], **kwargs) -> None:  # 定义更新elo评分的静态方法，但不实现具体逻辑
        pass  # 占位符，不执行任何操作


class PFSP(SelfplayAlgorithm):  # 定义PFSP类，继承自SelfplayAlgorithm

    @staticmethod  # 使用静态方法装饰器
    def choose(agents_elo: Dict[str, float], lam=1, s=100, **kwargs) -> str:  # 定义选择对手的静态方法，使用优先级FSP算法，lam和s为超参数
        history_elo = np.array(list(agents_elo.values()))  # 将历史elo评分转换为numpy数组
        sample_probs = 1. / (1. + 10. ** (-(history_elo - np.median(history_elo)) / 400.)) * s  # 根据elo评分计算采样概率
        """ meta-solver """  # 注释：元求解器
        k = float(len(sample_probs) + 1)  # 计算k值，用于调节概率分布
        meta_solver_probs = np.exp(lam / k * sample_probs) / np.sum(np.exp(lam / k * sample_probs))  # 计算元求解器的概率分布
        opponent_idx = np.random.choice(a=list(agents_elo.keys()), size=1, p=meta_solver_probs).item()  # 根据概率分布选择对手
        return opponent_idx  # 返回选中的对手索引

    @staticmethod  # 使用静态方法装饰器
    def update(agents_elo: Dict[str, float], eval_results: Dict[str, List[float]]) -> None:  # 定义更新elo评分的静态方法，但不实现具体逻辑
        pass  # 占位符，不执行任何操作
