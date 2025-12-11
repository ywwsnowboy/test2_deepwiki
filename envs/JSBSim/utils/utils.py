"""
# @Author: ywwsnowboy@outlook.com
# @Date: 2025-10-20 18:51:49
# @LastEditors: ywwsnowboy@outlook.com
# @LastEditTime: 2025-12-09 10:18:06
# @FilePath: /AirCombat/envs/JSBSim/utils/utils.py
# @Description: 
# @Input: 
# @Output: 
# @
# @Copyright (c) 2025 by ywwsnowboy@outlook.com, All Rights Reserved. 
"""
import os  # 导入操作系统接口模块
import yaml  # 导入YAML文件解析模块
import pymap3d  # 导入地图坐标转换模块
import numpy as np  # 导入NumPy数值计算库


def parse_config(filename):  # 定义解析配置文件函数，接收文件名参数
    """解析 JSBSim 配置文件。
    Parse JSBSim config file.

    参数:
        config (str): 配置文件名
    Args:
        config (str): config file name

    返回:
        (EnvConfig): 一个将字典解析为对象的自定义类。
    Returns:
        (EnvConfig): a custom class which parsing dict into object.
    """
    filepath = os.path.join(get_root_dir(), 'configs', f'{filename}.yaml')  # 构建配置文件完整路径
    assert os.path.exists(filepath), f'config path {filepath} does not exist. Please pass in a string that represents the file path to the config yaml.'  # 检查配置文件是否存在
    with open(filepath, 'r', encoding='utf-8') as f:  # 以只读模式打开配置文件
        config_data = yaml.load(f, Loader=yaml.FullLoader)  # 加载YAML配置数据

    return type('EnvConfig', (object,), config_data)  # 将配置数据转换为对象并返回


def get_root_dir():  # 定义获取项目根目录函数
    return os.path.join(os.path.split(os.path.realpath(__file__))[0], '..')  # 返回当前文件所在目录的上级目录


def LLA2NEU(lon, lat, alt, lon0=120.0, lat0=60.0, alt0=0):  # 定义从大地坐标系转换到东北天坐标系函数
    """将大地坐标系转换为东北天 (NEU) 坐标系。
    Convert from Geodetic Coordinate System to NEU Coordinate System.

    参数:
        lon, lat, alt (float): 目标的大地经度(°)、纬度(°)、高度(m)
        lon, lat, alt (float): 观察者的大地经度(°)、纬度(°)、高度(m)；默认=`(120°E, 60°N, 0m)`
    Args:
        lon, lat, alt (float): target geodetic lontitude(°), latitude(°), altitude(m)
        lon, lat, alt (float): observer geodetic lontitude(°), latitude(°), altitude(m); Default=`(120°E, 60°N, 0m)`

    返回:
        (np.array): (北, 东, 上)，单位：m
    Returns:
        (np.array): (North, East, Up), unit: m
    """
    n, e, d = pymap3d.geodetic2ned(lat, lon, alt, lat0, lon0, alt0)  # 使用pymap3d库进行坐标转换
    return np.array([n, e, -d])  # 返回东北天坐标（注意d转为u）


def NEU2LLA(n, e, u, lon0=120.0, lat0=60.0, alt0=0):  # 定义从东北天坐标系转换到大地坐标系函数
    """将东北天 (NEU) 坐标系转换为大地坐标系。
    Convert from NEU Coordinate System to Geodetic Coordinate System.

    参数:
        n, e, u (float): 目标相对于北、东、下的相对位置（注意：原文注释可能有误，u应对应Up，但代码逻辑中输入的是n, e, u，转换时用了-u作为down）
        lon, lat, alt (float): 观察者的大地经度(°)、纬度(°)、高度(m)；默认=`(120°E, 60°N, 0m)`
    Args:
        n, e, u (float): target relative position w.r.t. North, East, Down
        lon, lat, alt (float): observer geodetic lontitude(°), latitude(°), altitude(m); Default=`(120°E, 60°N, 0m)`

    返回:
        (np.array): (经度, 纬度, 高度)，单位：°，°，m
    Returns:
        (np.array): (lon, lat, alt), unit: °, °, m
    """
    lat, lon, h = pymap3d.ned2geodetic(n, e, -u, lat0, lon0, alt0)  # 使用pymap3d库进行坐标转换（注意u转为d）
    return np.array([lon, lat, h])  # 返回大地坐标（经度、纬度、高度）


def get_AO_TA_R(ego_feature, enm_feature, return_side=False):  # 定义计算攻击角、目标角和相对距离函数
    """获取两个智能体之间的 AO（攻击角）和 TA（目标角）角度以及相对距离。
    Get AO & TA angles and relative distance between two agent.

    参数:
        ego_feature & enemy_feature (tuple): (北, 东, 下, 北向速度, 东向速度, 下向速度)
    Args:
        ego_feature & enemy_feature (tuple): (north, east, down, vn, ve, vd)

    返回:
        (tuple): ego_AO, ego_TA, R
    Returns:
        (tuple): ego_AO, ego_TA, R
    """
    ego_x, ego_y, ego_z, ego_vx, ego_vy, ego_vz = ego_feature  # 解包自机特征数据
    ego_v = np.linalg.norm([ego_vx, ego_vy, ego_vz])  # 计算自机速度大小
    enm_x, enm_y, enm_z, enm_vx, enm_vy, enm_vz = enm_feature  # 解包敌机特征数据
    enm_v = np.linalg.norm([enm_vx, enm_vy, enm_vz])  # 计算敌机速度大小
    delta_x, delta_y, delta_z = enm_x - ego_x, enm_y - ego_y, enm_z - ego_z  # 计算相对位置
    R = np.linalg.norm([delta_x, delta_y, delta_z])  # 计算相对距离

    proj_dist = delta_x * ego_vx + delta_y * ego_vy + delta_z * ego_vz  # 计算自机速度在相对位置上的投影
    ego_AO = np.arccos(np.clip(proj_dist / (R * ego_v + 1e-8), -1, 1))  # 计算自机攻击角
    proj_dist = delta_x * enm_vx + delta_y * enm_vy + delta_z * enm_vz  # 计算敌机速度在相对位置上的投影
    ego_TA = np.arccos(np.clip(proj_dist / (R * enm_v + 1e-8), -1, 1))  # 计算自机目标角

    if not return_side:  # 如果不返回侧向标志
        return ego_AO, ego_TA, R  # 返回攻击角、目标角和相对距离
    else:
        side_flag = np.sign(np.cross([ego_vx, ego_vy], [delta_x, delta_y]))  # 计算侧向标志
        return ego_AO, ego_TA, R, side_flag  # 返回攻击角、目标角、相对距离和侧向标志


def get2d_AO_TA_R(ego_feature, enm_feature, return_side=False):  # 定义计算二维攻击角、目标角和相对距离函数
    ego_x, ego_y, ego_z, ego_vx, ego_vy, ego_vz = ego_feature  # 解包自机特征数据
    ego_v = np.linalg.norm([ego_vx, ego_vy])  # 计算自机水平速度大小
    enm_x, enm_y, enm_z, enm_vx, enm_vy, enm_vz = enm_feature  # 解包敌机特征数据
    enm_v = np.linalg.norm([enm_vx, enm_vy])  # 计算敌机水平速度大小
    delta_x, delta_y, delta_z = enm_x - ego_x, enm_y - ego_y, enm_z - ego_z  # 计算相对位置
    R = np.linalg.norm([delta_x, delta_y])  # 计算水平相对距离

    proj_dist = delta_x * ego_vx + delta_y * ego_vy  # 计算自机速度在水平相对位置上的投影
    ego_AO = np.arccos(np.clip(proj_dist / (R * ego_v + 1e-8), -1, 1))  # 计算自机攻击角
    proj_dist = delta_x * enm_vx + delta_y * enm_vy  # 计算敌机速度在水平相对位置上的投影
    ego_TA = np.arccos(np.clip(proj_dist / (R * enm_v + 1e-8), -1, 1))  # 计算自机目标角

    if not return_side:  # 如果不返回侧向标志
        return ego_AO, ego_TA, R  # 返回攻击角、目标角和相对距离
    else:
        side_flag = np.sign(np.cross([ego_vx, ego_vy], [delta_x, delta_y]))  # 计算侧向标志
        return ego_AO, ego_TA, R, side_flag  # 返回攻击角、目标角、相对距离和侧向标志


def in_range_deg(angle):  # 定义角度范围归一化函数（度）
    """ 给定一个度数表示的角度，将其归一化到 (-180, 180] 范围内
    Given an angle in degrees, normalises in (-180, 180] """
    angle = angle % 360  # 对360取模
    if angle > 180:  # 如果角度大于180度
        angle -= 360  # 减去360度
    return angle  # 返回归一化后的角度


def in_range_rad(angle):  # 定义角度范围归一化函数（弧度）
    """ 给定一个弧度表示的角度，将其归一化到 (-pi, pi] 范围内
    Given an angle in rads, normalises in (-pi, pi] """
    angle = angle % (2 * np.pi)  # 对2π取模
    if angle > np.pi:  # 如果角度大于π
        angle -= 2 * np.pi  # 减去2π
    return angle  # 返回归一化后的角度
