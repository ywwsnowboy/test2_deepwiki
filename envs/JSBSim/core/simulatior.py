"""
# @Author: ywwsnowboy@outlook.com
# @Date: 2025-10-20 18:51:49
# @LastEditors: ywwsnowboy@outlook.com
# @LastEditTime: 2025-10-23 16:12:36
# @FilePath: /CloseAirCombat/envs/JSBSim/core/simulatior.py
# @Description: 
# @Input: 
# @Output: 
# @
# @Copyright (c) 2025 by ywwsnowboy@outlook.com, All Rights Reserved. 
"""
import os  # 导入操作系统接口模块，用于与操作系统进行交互
import logging  # 导入日志记录模块，用于记录程序运行日志
import warnings  # 导入警告模块
import numpy as np  # 导入numpy库，用于科学计算和数组操作
from collections import deque  # 从collections模块导入deque，用于创建双端队列
from abc import ABC, abstractmethod  # 从abc模块导入ABC和abstractmethod，用于定义抽象基类
from typing import Literal, Union, List  # 从typing模块导入类型注解工具

import jsbsim  # 导入JSBSim飞行模拟器库
from .catalog import Property, Catalog  # 从当前包的catalog模块导入Property和Catalog类
from ..utils.utils import get_root_dir, LLA2NEU, NEU2LLA  # 从上级包的utils模块导入工具函数

TeamColors = Literal["Red", "Blue", "Green", "Violet", "Orange"]  # 定义团队颜色的字面量类型


class BaseSimulator(ABC):  # 定义基础模拟器抽象基类

    def __init__(self, uid: str, color: TeamColors, dt: float):  # 初始化方法，创建模拟器实例并初始化所有可用属性
        """Constructor. Creates an instance of simulator, initialize all the available properties.

        Args:
            uid (str): 5-digits hexadecimal numbers for unique identification.  # 唯一标识符，5位十六进制数字
            color (TeamColors): use different color strings to represent diferent teams  # 使用不同颜色字符串表示不同团队
            dt (float): simulation timestep. Default = `1 / 60`.  # 模拟时间步长，默认为1/60秒
        """
        self.__uid = uid  # 设置唯一标识符
        self.__color = color  # 设置颜色
        self.__dt = dt  # 设置时间步长
        self.model = ""  # 初始化模型名称为空字符串
        self._geodetic = np.zeros(3)  # 初始化大地坐标数组（经度、纬度、高度）
        self._position = np.zeros(3)  # 初始化位置数组（北向、东向、上向）
        self._posture = np.zeros(3)  # 初始化姿态数组（滚转、俯仰、偏航）
        self._velocity = np.zeros(3)  # 初始化速度数组（北向速度、东向速度、上向速度）
        logging.debug(f"{self.__class__.__name__}:{self.__uid} is created!")  # 记录调试日志，表示模拟器已创建

    @property
    def uid(self) -> str:  # 定义uid属性的getter方法
        return self.__uid  # 返回唯一标识符

    @property
    def color(self) -> str:  # 定义color属性的getter方法
        return self.__color  # 返回颜色

    @property
    def dt(self) -> float:  # 定义dt属性的getter方法
        return self.__dt  # 返回时间步长

    def get_geodetic(self):  # 获取大地坐标的方法
        """(lontitude, latitude, altitude), unit: °, m"""  # 返回经度、纬度、高度，单位为度和米
        return self._geodetic  # 返回大地坐标数组

    def get_position(self):  # 获取位置坐标的方法
        """(north, east, up), unit: m"""  # 返回北向、东向、上向坐标，单位为米
        return self._position  # 返回位置数组

    def get_rpy(self):  # 获取姿态角的方法
        """(roll, pitch, yaw), unit: rad"""  # 返回滚转、俯仰、偏航角，单位为弧度
        return self._posture  # 返回姿态数组

    def get_velocity(self):  # 获取速度的方法
        """(v_north, v_east, v_up), unit: m/s"""  # 返回北向、东向、上向速度，单位为米/秒
        return self._velocity  # 返回速度数组

    def reload(self):  # 重新加载方法
        self._geodetic = np.zeros(3)  # 重置大地坐标数组
        self._position = np.zeros(3)  # 重置位置数组
        self._posture = np.zeros(3)  # 重置姿态数组
        self._velocity = np.zeros(3)  # 重置速度数组

    @abstractmethod
    def run(self, **kwargs):  # 定义抽象方法run
        pass  # 抽象方法占位符

    def log(self):  # 日志记录方法
        lon, lat, alt = self.get_geodetic()  # 获取经度、纬度、高度
        roll, pitch, yaw = self.get_rpy() * 180 / np.pi  # 获取姿态角并转换为度
        log_msg = f"{self.uid},T={lon}|{lat}|{alt}|{roll}|{pitch}|{yaw},"  # 构造日志消息
        log_msg += f"Name={self.model.upper()},"  # 添加模型名称（大写）
        log_msg += f"Color={self.color}"  # 添加颜色
        return log_msg  # 返回日志消息

    @abstractmethod
    def close(self):  # 定义抽象方法close
        pass  # 抽象方法占位符

    def __del__(self):  # 析构方法
        logging.debug(f"{self.__class__.__name__}:{self.uid} is deleted!")  # 记录调试日志，表示模拟器已删除


class AircraftSimulator(BaseSimulator):  # 定义飞机模拟器类，继承自BaseSimulator
    """A class which wraps an instance of JSBSim and manages communication with it.
    """  # 飞机模拟器类的文档字符串，说明该类封装了JSBSim实例并管理与它的通信

    ALIVE = 0  # 定义存活状态常量
    CRASH = 1       # 定义坠毁状态常量（低高度/极端状态/过载）
    SHOTDOWN = 2    # 定义被击落状态常量（导弹攻击）

    def __init__(self,
                 uid: str = "A0100",  # 唯一标识符，默认为"A0100"
                 color: TeamColors = "Red",  # 颜色，默认为"Red"
                 model: str = 'f16',  # 模型名称，默认为'f16'
                 init_state: dict = {},  # 初始状态字典，默认为空字典
                 origin: tuple = (120.0, 60.0, 0.0),  # 原点坐标（经度、纬度、高度），默认为(120.0, 60.0, 0.0)
                 sim_freq: int = 60, **kwargs):  # 模拟频率，默认为60Hz
        """Constructor. Creates an instance of JSBSim, loads an aircraft and sets initial conditions.

        Args:
            uid (str): 5-digits hexadecimal numbers for unique identification. Default = `"A0100"`.  # 唯一标识符，默认为"A0100"
            color (TeamColors): use different color strings to represent diferent teams  # 使用不同颜色字符串表示不同团队
            model (str): name of aircraft to be loaded. Default = `"f16"`.  # 要加载的飞机名称，默认为"f16"
                model path: './data/aircraft_name/aircraft_name.xml'  # 模型路径
            init_state (dict): dict mapping properties to their initial values. Input empty dict to use a default set of initial props.  # 映射属性到初始值的字典，输入空字典使用默认初始属性集
            origin (tuple): origin point (longitude, latitude, altitude) of the Global Combat Field. Default = `(120.0, 60.0, 0.0)`  # 全球战场的原点坐标，默认为(120.0, 60.0, 0.0)
            sim_freq (int): JSBSim integration frequency. Default = `60`.  # JSBSim集成频率，默认为60Hz
        """
        super().__init__(uid, color, 1 / sim_freq)  # 调用父类初始化方法
        self.model = model  # 设置模型名称
        self.init_state = init_state  # 设置初始状态
        self.lon0, self.lat0, self.alt0 = origin  # 设置原点坐标
        self.bloods = 100  # 设置血量为100
        self.__status = AircraftSimulator.ALIVE  # 设置初始状态为存活
        for key, value in kwargs.items():  # 遍历额外的关键字参数
            if key == 'num_missiles':  # 如果键为'num_missiles'
                self.num_missiles = value  # type: int  # 设置导弹数量
                self.num_left_missiles = self.num_missiles  # type: int  # 设置剩余导弹数量
        # 固定模拟器链接
        self.partners = []  # type: List[AircraftSimulator]  # 初始化伙伴列表
        self.enemies = []   # type: List[AircraftSimulator]  # 初始化敌人列表
        # 临时模拟器链接
        self.launch_missiles = []   # type: List[MissileSimulator]  # 初始化发射导弹列表
        self.under_missiles = []    # type: List[MissileSimulator]  # 初始化被攻击导弹列表
        # 初始化模拟器
        self.reload()  # 调用重新加载方法

    @property
    def is_alive(self):  # 定义是否存活的属性方法
        return self.__status == AircraftSimulator.ALIVE  # 返回状态是否为存活

    @property
    def is_crash(self):  # 定义是否坠毁的属性方法
        return self.__status == AircraftSimulator.CRASH  # 返回状态是否为坠毁

    @property
    def is_shotdown(self):  # 定义是否被击落的属性方法
        return self.__status == AircraftSimulator.SHOTDOWN  # 返回状态是否为被击落

    def crash(self):  # 坠毁方法
        self.__status = AircraftSimulator.CRASH  # 设置状态为坠毁

    def shotdown(self):  # 被击落方法
        self.__status = AircraftSimulator.SHOTDOWN  # 设置状态为被击落

    def reload(self, new_state: Union[dict, None] = None, new_origin: Union[tuple, None] = None):  # 重新加载飞机模拟器方法
        """Reload aircraft simulator
        """
        super().reload()  # 调用父类重新加载方法

        # 重置临时模拟器链接
        self.bloods = 100  # 重置血量为100
        self.__status = AircraftSimulator.ALIVE  # 重置状态为存活
        self.launch_missiles.clear()  # 清空发射导弹列表
        self.under_missiles.clear()  # 清空被攻击导弹列表
        self.num_left_missiles = self.num_missiles  # 重置剩余导弹数量

        # 设置环境变量以抑制JSBSim输出
        os.environ['JSBSIM_DEBUG'] = '0'  # 设置JSBSIM_DEBUG环境变量为0，完全禁用调试输出
        
        # 禁用Python警告
        warnings.filterwarnings('ignore')
        
        # 设置Python日志级别为WARNING，避免过多调试信息
        logging.getLogger().setLevel(logging.WARNING)
        
        # 加载JSBSim FDM
        jsbsim.FGJSBBase().debug_lvl = 0  # 设置全局JSBSim调试级别为0，抑制所有警告
        self.jsbsim_exec = jsbsim.FGFDMExec(os.path.join(get_root_dir(), 'data'))  # 创建JSBSim执行器实例
        self.jsbsim_exec.set_debug_level(0)  # 设置调试级别为0
        
        # 禁用JSBSim的标准输出
        self.jsbsim_exec.disable_output()  # 禁用JSBSim的输出
        self.jsbsim_exec.load_model(self.model)  # 加载飞机模型
        Catalog.add_jsbsim_props(self.jsbsim_exec.query_property_catalog(""))  # 添加JSBSim属性到目录
        self.jsbsim_exec.set_dt(self.dt)  # 设置时间步长
        self.clear_defalut_condition()  # 清除默认条件

        # 分配新属性
        if new_state is not None:  # 如果提供了新状态
            self.init_state = new_state  # 更新初始状态
        if new_origin is not None:  # 如果提供了新原点
            self.lon0, self.lat0, self.alt0 = new_origin  # 更新原点坐标
        for key, value in self.init_state.items():  # 遍历初始状态字典
            self.set_property_value(Catalog[key], value)  # 设置属性值
        success = self.jsbsim_exec.run_ic()  # 运行初始条件
        if not success:  # 如果运行失败
            raise RuntimeError("JSBSim failed to init simulation conditions.")  # 抛出运行时错误

        # 推进系统初始化运行
        propulsion = self.jsbsim_exec.get_propulsion()  # 获取推进系统
        n = propulsion.get_num_engines()  # 获取发动机数量
        for j in range(n):  # 遍历所有发动机
            propulsion.get_engine(j).init_running()  # 初始化发动机运行
        propulsion.get_steady_state()  # 获取稳态
        # 更新内部属性
        self._update_properties()  # 更新属性

    def clear_defalut_condition(self):  # 清除默认条件方法
        default_condition = {
            Catalog.ic_long_gc_deg: 120.0,  # 大地经度[度]
            Catalog.ic_lat_geod_deg: 60.0,  # 大地纬度[度]
            Catalog.ic_h_sl_ft: 20000,      # 平均海平面高度[英尺]
            Catalog.ic_psi_true_deg: 0.0,   # 初始（真）航向[度]（0, 360）
            Catalog.ic_u_fps: 800.0,        # 机体坐标系x轴速度[英尺/秒]（-2200, 2200）
            Catalog.ic_v_fps: 0.0,          # 机体坐标系y轴速度[英尺/秒]（-2200, 2200）
            Catalog.ic_w_fps: 0.0,          # 机体坐标系z轴速度[英尺/秒]（-2200, 2200）
            Catalog.ic_p_rad_sec: 0.0,      # 滚转率[弧度/秒]（-2 * pi, 2 * pi）
            Catalog.ic_q_rad_sec: 0.0,      # 俯仰率[弧度/秒]（-2 * pi, 2 * pi）
            Catalog.ic_r_rad_sec: 0.0,      # 偏航率[弧度/秒]（-2 * pi, 2 * pi）
            Catalog.ic_roc_fpm: 0.0,        # 初始爬升率[英尺/分钟]
            Catalog.ic_terrain_elevation_ft: 0,  # 地形高度[英尺]
        }
        for prop, value in default_condition.items():  # 遍历默认条件字典
            self.set_property_value(prop, value)  # 设置属性值

    def run(self):  # 运行模拟方法
        """Runs JSBSim simulation until the agent interacts and update custom properties.

        JSBSim monitors the simulation and detects whether it thinks it should
        end, e.g. because a simulation time was specified. False is returned
        if JSBSim termination criteria are met.

        Returns:
            (bool): False if sim has met JSBSim termination criteria else True.  # 如果模拟满足JSBSim终止条件则返回False，否则返回True
        """
        if self.is_alive:  # 如果飞机存活
            if self.bloods <= 0:  # 如果血量小于等于0
                self.shotdown()  # 设置为被击落状态
            result = self.jsbsim_exec.run()  # 运行JSBSim模拟
            if not result:  # 如果运行失败
                raise RuntimeError("JSBSim failed.")  # 抛出运行时错误
            self._update_properties()  # 更新属性
            return result  # 返回运行结果
        else:  # 如果飞机不存活
            return True  # 返回True

    def close(self):  # 关闭模拟方法
        """ Closes the simulation and any plots. """  # 关闭模拟和所有图表
        if self.jsbsim_exec:  # 如果JSBSim执行器存在
            self.jsbsim_exec = None  # 将JSBSim执行器设为None
        self.partners = []  # 清空伙伴列表
        self.enemies = []  # 清空敌人列表

    def _update_properties(self):  # 更新属性方法
        # 更新位置
        self._geodetic[:] = self.get_property_values([
            Catalog.position_long_gc_deg,  # 大地经度
            Catalog.position_lat_geod_deg,  # 大地纬度
            Catalog.position_h_sl_m  # 海平面高度
        ])
        self._position[:] = LLA2NEU(*self._geodetic, self.lon0, self.lat0, self.alt0)  # 将大地坐标转换为北东天坐标
        # 更新姿态
        self._posture[:] = self.get_property_values([
            Catalog.attitude_roll_rad,  # 滚转角
            Catalog.attitude_pitch_rad,  # 俯仰角
            Catalog.attitude_heading_true_rad,  # 真航向角
        ])
        # 更新速度
        self._velocity[:] = self.get_property_values([
            Catalog.velocities_v_north_mps,  # 北向速度
            Catalog.velocities_v_east_mps,  # 东向速度
            Catalog.velocities_v_down_mps,  # 下向速度
        ])
        # 下向速度转为上向速度
        self._velocity[2] = -self._velocity[2]  # 将下向速度转为上向速度

    def get_sim_time(self):  # 获取模拟时间方法
        """ Gets the simulation time from JSBSim, a float. """  # 从JSBSim获取模拟时间，返回浮点数
        return self.jsbsim_exec.get_sim_time()  # 返回JSBSim模拟时间

    def get_property_values(self, props):  # 获取属性值列表方法
        """Get the values of the specified properties

        :param props: list of Properties  # 属性列表

        : return: NamedTupl e with properties name and their values  # 返回包含属性名称和值的命名元组
        """
        return [self.get_property_value(prop) for prop in props]  # 返回属性值列表

    def set_property_values(self, props, values):  # 设置属性值列表方法
        """Set the values of the specified properties

        :param props: list of Properties  # 属性列表

        :param values: list of float  # 浮点数值列表
        """
        if not len(props) == len(values):  # 如果属性列表和值列表长度不匹配
            raise ValueError("mismatch between properties and values size")  # 抛出值错误
        for prop, value in zip(props, values):  # 同时遍历属性列表和值列表
            self.set_property_value(prop, value)  # 设置属性值

    def get_property_value(self, prop):  # 获取单个属性值方法
        """Get the value of the specified property from the JSBSim simulation

        :param prop: Property  # 属性对象

        :return : float  # 返回浮点数值
        """
        if isinstance(prop, Property):  # 如果属性是Property类型
            if prop.access == "R":  # 如果属性访问权限为只读
                if prop.update:  # 如果属性有更新方法
                    prop.update(self)  # 调用更新方法
            return self.jsbsim_exec.get_property_value(prop.name_jsbsim)  # 返回JSBSim属性值
        else:  # 如果属性不是Property类型
            raise ValueError(f"prop type unhandled: {type(prop)} ({prop})")  # 抛出值错误

    def set_property_value(self, prop, value):  # 设置单个属性值方法
        """Set the values of the specified property

        :param prop: Property  # 属性对象

        :param value: float  # 浮点数值
        """
        # 在属性边界内设置值
        if isinstance(prop, Property):  # 如果属性是Property类型
            if value < prop.min:  # 如果值小于属性最小值
                value = prop.min  # 将值设为属性最小值
            elif value > prop.max:  # 如果值大于属性最大值
                value = prop.max  # 将值设为属性最大值

            self.jsbsim_exec.set_property_value(prop.name_jsbsim, value)  # 在JSBSim中设置属性值

            if "W" in prop.access:  # 如果属性访问权限包含写入
                if prop.update:  # 如果属性有更新方法
                    prop.update(self)  # 调用更新方法
        else:  # 如果属性不是Property类型
            raise ValueError(f"prop type unhandled: {type(prop)} ({prop})")  # 抛出值错误

    def check_missile_warning(self):  # 检查导弹警告方法
        for missile in self.under_missiles:  # 遍历被攻击导弹列表
            if missile.is_alive:  # 如果导弹存活
                return missile  # 返回导弹
        return None  # 返回None


class MissileSimulator(BaseSimulator):  # 定义导弹模拟器类，继承自BaseSimulator

    INACTIVE = -1  # 定义未激活状态常量
    LAUNCHED = 0  # 定义已发射状态常量
    HIT = 1  # 定义命中状态常量
    MISS = 2  # 定义未命中状态常量

    @classmethod
    def create(cls, parent: AircraftSimulator, target: AircraftSimulator, uid: str, missile_model: str = "AIM-9L"):  # 创建导弹的类方法
        assert parent.dt == target.dt, "integration timestep must be same!"  # 断言父飞机和目标飞机的时间步长必须相同
        missile = MissileSimulator(uid, parent.color, missile_model, parent.dt)  # 创建导弹实例
        missile.launch(parent)  # 发射导弹
        missile.target(target)  # 设置目标
        return missile  # 返回导弹实例

    def __init__(self,
                 uid="A0101",  # 唯一标识符，默认为"A0101"
                 color="Red",  # 颜色，默认为"Red"
                 model="AIM-9L",  # 模型名称，默认为"AIM-9L"
                 dt=1 / 12):  # 时间步长，默认为1/12秒
        super().__init__(uid, color, dt)  # 调用父类初始化方法
        self.__status = MissileSimulator.INACTIVE  # 设置初始状态为未激活
        self.model = model  # 设置模型名称
        self.parent_aircraft = None  # type: AircraftSimulator  # 初始化父飞机为None
        self.target_aircraft = None  # type: AircraftSimulator  # 初始化目标飞机为None
        self.render_explosion = False  # 初始化爆炸渲染标志为False

        # 导弹参数（针对AIM-9L）
        self._g = 9.81      # 重力加速度
        self._t_max = 60    # 导弹寿命时间限制
        self._t_thrust = 3  # 发动机时间限制
        self._Isp = 120     # 平均比冲
        self._Length = 2.87  # 导弹长度
        self._Diameter = 0.127  # 导弹直径
        self._cD = 0.4      # 空气动力阻力因子
        self._m0 = 84       # 质量，单位：kg
        self._dm = 6        # 质量损失率，单位：kg/s
        self._K = 3         # 比例导航的比例常数
        self._nyz_max = 30  # 最大过载
        self._Rc = 300      # 爆炸半径，单位：m
        self._v_min = 150   # 最小速度，单位：m/s

    @property
    def is_alive(self):  # 定义是否存活的属性方法
        """Missile is still flying"""  # 导弹仍在飞行
        return self.__status == MissileSimulator.LAUNCHED  # 返回状态是否为已发射

    @property
    def is_success(self):  # 定义是否成功的属性方法
        """Missile has hit the target"""  # 导弹已命中目标
        return self.__status == MissileSimulator.HIT  # 返回状态是否为命中

    @property
    def is_done(self):  # 定义是否完成的属性方法
        """Missile is already exploded"""  # 导弹已爆炸
        return self.__status == MissileSimulator.HIT \
            or self.__status == MissileSimulator.MISS  # 返回状态是否为命中或未命中

    @property
    def Isp(self):  # 定义比冲属性方法
        return self._Isp if self._t < self._t_thrust else 0  # 如果时间小于推力时间则返回比冲，否则返回0

    @property
    def K(self):  # 定义比例导航系数属性方法
        """Proportional Guidance Coefficient"""  # 比例制导系数
        # return self._K
        return max(self._K * (self._t_max - self._t) / self._t_max, 0)  # 返回最大比例导航系数

    @property
    def S(self):  # 定义横截面积属性方法
        """Cross-Sectional area, unit m^2"""  # 横截面积，单位m^2
        S0 = np.pi * (self._Diameter / 2)**2  # 计算基础横截面积
        S0 += np.linalg.norm([np.sin(self._dtheta), np.sin(self._dphi)]) * self._Diameter * self._Length  # 添加姿态相关面积
        return S0  # 返回横截面积

    @property
    def rho(self):  # 定义空气密度属性方法
        """Air Density, unit: kg/m^3"""  # 空气密度，单位：kg/m^3
        # 近似表达式
        return 1.225 * np.exp(-self._geodetic[-1] / 9300)  # 返回近似空气密度
        # 精确表达式（参考：https://www.cnblogs.com/pathjh/p/9127352.html）
        rho0, T0, h = 1.225, 288.15, self._geodetic[-1]  # 设置初始空气密度、温度和高度
        if h <= 11000:  # 对流层
            T = T0 - 0.0065 * h  # 计算温度
            return rho0 * (T / T0)**4.25588  # 返回空气密度
        elif h <= 20000:  # 平流层下部
            T = 216.65  # 设置温度
            return 0.36392 * np.exp((11000 - h) / 6341.62)  # 返回空气密度
        else:  # 平流层上部
            T = 216.65 + 0.001 * (h - 20000)  # 计算温度
            return 0.088035 * (T / 216.65)**(-35.1632)  # 返回空气密度

    @property
    def target_distance(self) -> float:  # 定义目标距离属性方法
        return np.linalg.norm(self.target_aircraft.get_position() - self.get_position())  # 返回目标飞机与导弹之间的距离

    def launch(self, parent: AircraftSimulator):  # 发射方法
        # 从父飞机继承运动参数
        self.parent_aircraft = parent  # 设置父飞机
        self.parent_aircraft.launch_missiles.append(self)  # 将导弹添加到父飞机的发射导弹列表
        self._geodetic[:] = parent.get_geodetic()  # 继承父飞机的大地坐标
        self._position[:] = parent.get_position()  # 继承父飞机的位置
        self._velocity[:] = parent.get_velocity()  # 继承父飞机的速度
        self._posture[:] = parent.get_rpy()  # 继承父飞机的姿态
        self._posture[0] = 0  # 导弹的滚转角保持为零
        self.lon0, self.lat0, self.alt0 = parent.lon0, parent.lat0, parent.alt0  # 继承父飞机的原点坐标
        # 初始化状态
        self._t = 0  # 初始化时间为0
        self._m = self._m0  # 初始化质量
        self._dtheta, self._dphi = 0, 0  # 初始化姿态角变化率
        self.__status = MissileSimulator.LAUNCHED  # 设置状态为已发射
        self._distance_pre = np.inf  # 初始化前一时刻距离为无穷大
        self._distance_increment = deque(maxlen=int(5 / self.dt))  # 5秒的距离增量--无法命中
        self._left_t = int(1 / self.dt)  # 导弹销毁后1秒移除

    def target(self, target: AircraftSimulator):  # 设置目标方法
        self.target_aircraft = target  # TODO: 更换目标？
        self.target_aircraft.under_missiles.append(self)  # 将导弹添加到目标飞机的被攻击导弹列表

    def run(self):  # 运行方法
        self._t += self.dt  # 更新时间
        action, distance = self._guidance()  # 获取制导动作和距离
        self._distance_increment.append(distance > self._distance_pre)  # 添加距离增量
        self._distance_pre = distance  # 更新前一时刻距离
        if distance < self._Rc and self.target_aircraft.is_alive:  # 如果距离小于爆炸半径且目标飞机存活
            self.__status = MissileSimulator.HIT  # 设置状态为命中
            self.target_aircraft.shotdown()  # 击落目标飞机
        elif (self._t > self._t_max) or (np.linalg.norm(self.get_velocity()) < self._v_min) \
                or np.sum(self._distance_increment) >= self._distance_increment.maxlen or not self.target_aircraft.is_alive:  # 如果时间超过限制或速度过小或距离持续增加或目标飞机不存活
            self.__status = MissileSimulator.MISS  # 设置状态为未命中
        else:  # 否则
            self._state_trans(action)  # 执行状态转移

    def log(self):  # 日志记录方法
        if self.is_alive:  # 如果导弹存活
            log_msg = super().log()  # 调用父类日志方法
        elif self.is_done and (not self.render_explosion):  # 如果导弹已完成且未渲染爆炸
            self.render_explosion = True  # 设置爆炸渲染标志为True
            # 移除导弹模型
            log_msg = f"-{self.uid}\n"  # 构造移除导弹模型的日志消息
            # 添加爆炸
            lon, lat, alt = self.get_geodetic()  # 获取大地坐标
            roll, pitch, yaw = self.get_rpy() * 180 / np.pi  # 获取姿态角并转换为度
            log_msg += f"{self.uid}F,T={lon}|{lat}|{alt}|{roll}|{pitch}|{yaw},"  # 构造爆炸日志消息
            log_msg += f"Type=Misc+Explosion,Color={self.color},Radius={self._Rc}"  # 添加爆炸类型、颜色和半径
        else:  # 否则
            log_msg = None  # 日志消息为None
        return log_msg  # 返回日志消息

    def close(self):  # 关闭方法
        self.target_aircraft = None  # 将目标飞机设为None

    def _guidance(self):  # 制导方法
        """
        Guidance law, proportional navigation  # 制导律，比例导航
        """
        x_m, y_m, z_m = self.get_position()  # 获取导弹位置
        dx_m, dy_m, dz_m = self.get_velocity()  # 获取导弹速度
        v_m = np.linalg.norm([dx_m, dy_m, dz_m])  # 计算导弹速度大小
        theta_m = np.arcsin(dz_m / v_m)  # 计算导弹俯仰角
        x_t, y_t, z_t = self.target_aircraft.get_position()  # 获取目标飞机位置
        dx_t, dy_t, dz_t = self.target_aircraft.get_velocity()  # 获取目标飞机速度
        Rxy = np.linalg.norm([x_m - x_t, y_m - y_t])  # 导弹到目标在X-Y平面的投影距离
        Rxyz = np.linalg.norm([x_m - x_t, y_m - y_t, z_t - z_m])  # 导弹到目标的三维距离
        # 计算beta和eps，但实际上不需要...
        # beta = np.arctan2(y_m - y_t, x_m - x_t)  # 相对偏航角
        # eps = np.arctan2(z_m - z_t, np.linalg.norm([x_m - x_t, y_m - y_t]))  # 相对俯仰角
        dbeta = ((dy_t - dy_m) * (x_t - x_m) - (dx_t - dx_m) * (y_t - y_m)) / Rxy**2  # 计算相对偏航角变化率
        deps = ((dz_t - dz_m) * Rxy**2 - (z_t - z_m) * (
            (x_t - x_m) * (dx_t - dx_m) + (y_t - y_m) * (dy_t - dy_m))) / (Rxyz**2 * Rxy)  # 计算相对俯仰角变化率
        ny = self.K * v_m / self._g * np.cos(theta_m) * dbeta  # 计算法向过载
        nz = self.K * v_m / self._g * deps + np.cos(theta_m)  # 计算法向过载
        return np.clip([ny, nz], -self._nyz_max, self._nyz_max), Rxyz  # 返回限制后的法向过载和距离

    def _state_trans(self, action):  # 状态转移方法
        """
        State transition function  # 状态转移函数
        """
        # 更新位置和大地坐标
        self._position[:] += self.dt * self.get_velocity()  # 更新位置
        self._geodetic[:] = NEU2LLA(*self.get_position(), self.lon0, self.lat0, self.alt0)  # 将北东天坐标转换为大地坐标
        # 更新速度和姿态
        v = np.linalg.norm(self.get_velocity())  # 计算速度大小
        theta, phi = self.get_rpy()[1:]  # 获取俯仰角和偏航角
        T = self._g * self.Isp * self._dm  # 计算推力
        D = 0.5 * self._cD * self.S * self.rho * v**2  # 计算阻力
        nx = (T - D) / (self._m * self._g)  # 计算法向力
        ny, nz = action  # 获取法向过载

        dv = self._g * (nx - np.sin(theta))  # 计算速度变化率
        self._dphi = self._g / v * (ny / np.cos(theta))  # 计算偏航角变化率
        self._dtheta = self._g / v * (nz - np.cos(theta))  # 计算俯仰角变化率

        v += self.dt * dv  # 更新速度大小
        phi += self.dt * self._dphi  # 更新偏航角
        theta += self.dt * self._dtheta  # 更新俯仰角
        self._velocity[:] = np.array([
            v * np.cos(theta) * np.cos(phi),  # 计算北向速度
            v * np.cos(theta) * np.sin(phi),  # 计算东向速度
            v * np.sin(theta)  # 计算上向速度
        ])
        self._posture[:] = np.array([0, theta, phi])  # 更新姿态（滚转角保持为0）
        # 更新质量
        if self._t < self._t_thrust:  # 如果时间小于推力时间
            self._m = self._m - self.dt * self._dm  # 更新质量
