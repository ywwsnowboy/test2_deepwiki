"""
# @Author: ywwsnowboy@outlook.com
# @Date: 2025-10-20 18:51:49
# @LastEditors: ywwsnowboy@outlook.com
# @LastEditTime: 2025-10-20 23:22:19
# @FilePath: /CloseAirCombat/algorithms/utils/flatten.py
# @Description: 
# @Input: 
# @Output: 
# @
# @Copyright (c) 2025 by ywwsnowboy@outlook.com, All Rights Reserved. 
"""
import gymnasium.spaces  # 导入gymnasium的spaces模块，用于定义动作和观测空间
import numpy as np  # 导入numpy库，用于数值计算
import gymnasium as gym  # 导入gymnasium库，用于强化学习环境
from collections import OrderedDict  # 从collections模块导入OrderedDict，用于创建有序字典


def build_flattener(space):  # 定义构建展平器的函数，接收空间参数
    if isinstance(space, gymnasium.spaces.Dict):  # 如果空间是字典类型
        return DictFlattener(space)  # 返回字典展平器实例
    elif isinstance(space, gymnasium.spaces.Box) \
            or isinstance(space, gymnasium.spaces.MultiDiscrete):  # 如果空间是Box类型或多离散类型
        return BoxFlattener(space)  # 返回Box展平器实例
    elif isinstance(space, gymnasium.spaces.Discrete):  # 如果空间是离散类型
        return DiscreteFlattener(space)  # 返回离散展平器实例
    else:  # 其他类型
        raise NotImplementedError  # 抛出未实现错误


class DictFlattener():  # 定义字典展平器类
    """Dict和Vector直接的转换
    """  # 类文档字符串，说明该类用于字典和向量之间的转换

    def __init__(self, ori_space):  # 初始化方法，接收原始空间参数
        self.space = ori_space  # 保存原始空间
        assert isinstance(ori_space, gymnasium.spaces.Dict)  # 断言原始空间是字典类型
        self.size = 0  # 初始化大小为0
        self.flatteners = OrderedDict()  # 初始化展平器字典
        for name, space in self.space.spaces.items():  # 遍历空间中的每个子空间
            if isinstance(space, gymnasium.spaces.Box):  # 如果子空间是Box类型
                flattener = BoxFlattener(space)  # 创建Box展平器
            elif isinstance(space, gymnasium.spaces.Discrete):  # 如果子空间是离散类型
                flattener = DiscreteFlattener(space)  # 创建离散展平器
            elif isinstance(space, gymnasium.spaces.Dict):  # 如果子空间是字典类型
                flattener = DictFlattener(space)  # 创建字典展平器
            self.flatteners[name] = flattener  # 将展平器添加到字典中
            self.size += flattener.size  # 累加展平器的大小

    def __call__(self, observation):  # 定义调用方法，接收观测参数
        """把Dict转换成Vector
        """  # 方法文档字符串，说明该方法用于将字典转换为向量
        assert isinstance(observation, OrderedDict)  # 断言观测是有序字典类型
        batch = self.get_batch(observation, self)  # 获取批次大小
        if batch == 1:  # 如果批次大小为1
            array = np.zeros(self.size,)  # 创建一维零数组
        else:  # 如果批次大小不为1
            array = np.zeros(self.size)  # 创建一维零数组

        self.write(observation, array, 0)  # 写入观测数据到数组
        return array  # 返回数组

    def inv(self, observation):  # 定义逆转换方法，接收观测参数
        """把Vector解码成Dict
        """  # 方法文档字符串，说明该方法用于将向量解码为字典
        offset_start, offset_end = 0, 0  # 初始化偏移量起始和结束位置
        output = OrderedDict()  # 创建有序字典用于输出
        for n, f in self.flatteners.items():  # 遍历展平器字典
            offset_end += f.size  # 更新偏移量结束位置
            output[n] = f.inv(observation[..., offset_start:offset_end])  # 逆转换部分观测数据
            offset_start = offset_end  # 更新偏移量起始位置
        return output  # 返回输出字典

    def write(self, observation, array, offset):  # 定义写入方法，接收观测、数组和偏移量参数
        for o, f in zip(observation.values(), self.flatteners.values()):  # 同时遍历观测值和展平器值
            f.write(o, array, offset)  # 调用展平器的写入方法
            offset += f.size  # 更新偏移量

    def get_batch(self, observation, flattener):  # 定义获取批次大小方法，接收观测和展平器参数
        if isinstance(observation, dict):  # 如果观测是字典类型
            # 如果是字典的话返回第一个的batch  # 注释：如果是字典则返回第一个的批次大小
            for o, f in zip(observation.values(), flattener.flatteners.values()):  # 同时遍历观测值和展平器值
                return self.get_batch(o, f)  # 递归调用获取批次大小
        else:  # 如果观测不是字典类型
            return np.asarray(observation).size // flattener.size  # 返回观测大小除以展平器大小的商


class BoxFlattener():  # 定义Box展平器类
    """把Box/MultiDiscrete类型的空间变成一个Vector
    """  # 类文档字符串，说明该类用于将Box/MultiDiscrete类型空间转换为向量

    def __init__(self, ori_space):  # 初始化方法，接收原始空间参数
        self.space = ori_space  # 保存原始空间
        assert isinstance(ori_space, gym.spaces.Box) \
            or isinstance(ori_space, gym.spaces.MultiDiscrete)  # 断言原始空间是Box类型或多离散类型
        self.size = np.prod(ori_space.shape)  # 计算空间形状的乘积作为大小

    def __call__(self, observation):  # 定义调用方法，接收观测参数
        array = np.array(observation, copy=False)  # 将观测转换为numpy数组
        if array.size // self.size == 1:  # 如果数组大小除以展平器大小等于1
            return array.ravel()  # 返回展平后的一维数组
        else:  # 如果数组大小除以展平器大小不等于1
            return array.reshape(-1, self.size)  # 返回重塑后的二维数组

    def inv(self, observation):  # 定义逆转换方法，接收观测参数
        array = np.array(observation, copy=False)  # 将观测转换为numpy数组
        if array.size // self.size == 1:  # 如果数组大小除以展平器大小等于1
            return array.reshape(self.space.shape)  # 返回重塑后的原始形状数组
        else:  # 如果数组大小除以展平器大小不等于1
            return array.reshape((-1,) + self.space.shape)  # 返回重塑后的批量数组

    def write(self, observation, array, offset):  # 定义写入方法，接收观测、数组和偏移量参数
        array[..., offset:offset + self.size] = self(observation)  # 将观测数据写入数组的指定位置


class DiscreteFlattener():  # 定义离散展平器类
    """把Discrete类型的空间变成一个Vector
    """  # 类文档字符串，说明该类用于将离散类型空间转换为向量

    def __init__(self, ori_space):  # 初始化方法，接收原始空间参数
        self.space = ori_space  # 保存原始空间
        assert isinstance(ori_space, gym.spaces.Discrete)  # 断言原始空间是离散类型
        self.size = 1  # 设置大小为1

    def __call__(self, observation):  # 定义调用方法，接收观测参数
        array = np.array(observation, copy=False)  # 将观测转换为numpy数组
        if array.size == 1:  # 如果数组大小为1
            return array.item()  # 返回数组元素
        else:  # 如果数组大小不为1
            return array.reshape(-1, 1)  # 返回重塑后的二维数组

    def inv(self, observation):  # 定义逆转换方法，接收观测参数
        array = np.array(observation, dtype=np.int, copy=False)  # 将观测转换为整数类型的numpy数组
        if array.size == 1:  # 如果数组大小为1
            return array.item()  # 返回数组元素值
        else:  # 如果数组大小不为1（批量数据）
            return array.reshape(-1, 1)  # 将数组重塑为(-1, 1)形状并返回

    def write(self, observation, array, offset):  # 定义写入方法，接收观测、目标数组和偏移量参数
        array[..., offset:offset + 1] = self(observation)  # 将当前观测通过调用自身__call__方法处理后写入目标数组的指定位置
