"""
# @Author: ywwsnowboy@outlook.com
# @Date: 2025-10-20 18:51:49
# @LastEditors: m0_66238629@noreply.gitcode.com
# @LastEditTime: 2025-12-10 15:56:08
# @FilePath: /AirCombat/envs/JSBSim/core/catalog.py
# @Description: 
# @Input: 
# @Output: 
# @
# @Copyright (c) 2025 by ywwsnowboy@outlook.com, All Rights Reserved. 
"""
import re  # 导入正则表达式模块，用于字符串匹配和处理
import math  # 导入数学模块，提供数学常数和函数
from enum import Enum  # 从enum模块导入Enum类，用于创建枚举类型
from collections import namedtuple  # 从collections模块导入namedtuple，用于创建具名元组
from numpy.linalg import norm  # 从numpy.linalg导入norm函数，用于计算向量范数
from gymnasium.spaces import Box, Discrete  # 从gymnasium.spaces导入Box和Discrete空间类型
from ..utils.utils import in_range_deg  # 从上级目录的utils模块导入in_range_deg函数

"""
A class to wrap and extend the Property object implemented in JSBSim
"""  # 定义模块文档字符串，说明该模块用于包装和扩展JSBSim中实现的Property对象
Property = namedtuple("Property", "name_jsbsim description min max access spaces clipped update")  # 创建名为Property的具名元组类型，包含JSBSim属性名、描述、最小值、最大值、访问权限、空间类型、是否裁剪、更新函数等字段
Property.__new__.__defaults__ = (None, None, float("-inf"), float("+inf"), "RW", Box, True, None)  # 设置Property具名元组的默认值：名称和描述为None，最小值负无穷，最大值正无穷，访问权限为读写(RW)，空间类型为Box，裁剪为True，更新函数为None


class JsbsimCatalog(Property, Enum):  # 定义JsbsimCatalog类，继承Property具名元组和Enum枚举类
    """
    A class to store and customize jsbsim properties
    """  # 类文档字符串，说明该类用于存储和自定义jsbsim属性

    # position and attitude  # 位置和姿态相关属性

    position_h_sl_ft = Property("position/h-sl-ft", "altitude above mean sea level [ft]", -1400, 85000)  # 海平面高度属性：名称、描述、最小值(-1400英尺)、最大值(85000英尺)
    position_h_agl_ft = Property(
        "position/h-agl-ft", "altitude above ground level [ft]", position_h_sl_ft.min, position_h_sl_ft.max
    )  # 地面以上高度属性：名称、描述、最小值和最大值继承自海平面高度属性
    attitude_pitch_rad = Property("attitude/pitch-rad", "pitch [rad]", -0.5 * math.pi, 0.5 * math.pi, access="R")  # 俯仰角属性：名称、描述、最小值(-π/2弧度)、最大值(π/2弧度)、只读访问权限
    attitude_theta_rad = Property("attitude/theta-rad", "rad", access="R")  # 俯仰角theta属性：名称、描述(rad)、只读访问权限
    attitude_theta_deg = Property("attitude/theta-deg", "deg", access="R")  # 俯仰角theta角度属性：名称、描述(deg)、只读访问权限
    attitude_roll_rad = Property("attitude/roll-rad", "roll [rad]", -math.pi, math.pi, access="R")  # 滚转角属性：名称、描述、最小值(-π弧度)、最大值(π弧度)、只读访问权限
    attitude_phi_rad = Property("attitude/phi-rad", "rad", access="R")  # 滚转角phi属性：名称、描述(rad)、只读访问权限
    attitude_phi_deg = Property("attitude/phi-deg", "deg", access="R")  # 滚转角phi角度属性：名称、描述(deg)、只读访问权限
    attitude_heading_true_rad = Property("attitude/heading-true-rad", "rad", access="R")  # 真航向角属性：名称、描述(rad)、只读访问权限
    attitude_psi_deg = Property("attitude/psi-deg", "heading [deg]", 0, 360, access="R")  # 航向角psi角度属性：名称、描述(heading deg)、最小值(0度)、最大值(360度)、只读访问权限
    attitude_psi_rad = Property("attitude/psi-rad", "rad", access="R")  # 航向角psi弧度属性：名称、描述(rad)、只读访问权限
    aero_beta_deg = Property("aero/beta-deg", "sideslip [deg]", -180, +180, access="R")  # 侧滑角属性：名称、描述(sideslip deg)、最小值(-180度)、最大值(+180度)、只读访问权限
    position_lat_geod_deg = Property("position/lat-geod-deg", "geocentric latitude [deg]", -90, 90, access="R")  # 大地纬度属性：名称、描述(geocentric latitude deg)、最小值(-90度)、最大值(90度)、只读访问权限
    position_lat_geod_rad = Property("position/lat-geod-rad", "rad", access="R")  # 大地纬度弧度属性：名称、描述(rad)、只读访问权限
    position_lat_gc_deg = Property("position/lat-gc-deg", "deg")  # 地心纬度角度属性：名称、描述(deg)
    position_lat_gc_rad = Property("position/lat-gc-rad", "rad")  # 地心纬度弧度属性：名称、描述(rad)
    position_long_gc_deg = Property("position/long-gc-deg", "geodesic longitude [deg]", -180, 180)  # 大地经度属性：名称、描述(geodesic longitude deg)、最小值(-180度)、最大值(180度)
    position_long_gc_rad = Property("position/long-gc-rad", "rad")  # 大地经度弧度属性：名称、描述(rad)
    position_distance_from_start_mag_mt = Property(
        "position/distance-from-start-mag-mt", "distance travelled from starting position [m]", access="R"
    )  # 距离起始位置的直线距离属性：名称、描述(distance travelled from starting position m)、只读访问权限
    position_distance_from_start_lat_mt = Property("position/distance-from-start-lat-mt", "mt", access="R")  # 距离起始位置的纬度方向距离属性：名称、描述(mt)、只读访问权限
    position_distance_from_start_lon_mt = Property("position/distance-from-start-lon-mt", "mt", access="R")  # 距离起始位置的经度方向距离属性：名称、描述(mt)、只读访问权限
    position_epa_rad = Property("position/epa-rad", "rad", access="R")  # 位置epa弧度属性：名称、描述(rad)、只读访问权限
    position_geod_alt_ft = Property("position/geod-alt-ft", "ft", access="R")  # 大地高度英尺属性：名称、描述(ft)、只读访问权限
    position_radius_to_vehicle_ft = Property("position/radius-to-vehicle-ft", "ft", access="R")  # 到载具半径英尺属性：名称、描述(ft)、只读访问权限
    position_terrain_elevation_asl_ft = Property("position/terrain-elevation-asl-ft", "ft")  # 地形海拔高度英尺属性：名称、描述(ft)

    # velocities  # 速度相关属性

    velocities_u_fps = Property("velocities/u-fps", "body frame x-axis velocity [ft/s]", -2200, 2200, access="R")  # 机体坐标系x轴速度属性：名称、描述(body frame x-axis velocity ft/s)、最小值(-2200 ft/s)、最大值(2200 ft/s)、只读访问权限
    velocities_v_fps = Property("velocities/v-fps", "body frame y-axis velocity [ft/s]", -2200, 2200, access="R")  # 机体坐标系y轴速度属性：名称、描述(body frame y-axis velocity ft/s)、最小值(-2200 ft/s)、最大值(2200 ft/s)、只读访问权限
    velocities_w_fps = Property("velocities/w-fps", "body frame z-axis velocity [ft/s]", -2200, 2200, access="R")  # 机体坐标系z轴速度属性：名称、描述(body frame z-axis velocity ft/s)、最小值(-2200 ft/s)、最大值(2200 ft/s)、只读访问权限
    velocities_v_north_fps = Property("velocities/v-north-fps", "velocity true north [ft/s]", -2200, 2200, access="R")  # 真北方向速度属性：名称、描述(velocity true north ft/s)、最小值(-2200 ft/s)、最大值(2200 ft/s)、只读访问权限
    velocities_v_east_fps = Property("velocities/v-east-fps", "velocity east [ft/s]", -2200, 2200, access="R")  # 东向速度属性：名称、描述(velocity east ft/s)、最小值(-2200 ft/s)、最大值(2200 ft/s)、只读访问权限
    velocities_v_down_fps = Property("velocities/v-down-fps", "velocity downwards [ft/s]", -2200, 2200, access="R")  # 垂直向下速度属性：名称、描述(velocity downwards ft/s)、最小值(-2200 ft/s)、最大值(2200 ft/s)、只读访问权限
    velocities_vc_fps = Property("velocities/vc-fps", "airspeed in knots", 0, 4400, access="R")  # 真空速属性：名称、描述(airspeed in knots)、最小值(0)、最大值(4400)、只读访问权限
    velocities_h_dot_fps = Property("velocities/h-dot-fps", "rate of altitude change [ft/s]", access="R")  # 高度变化率属性：名称、描述(rate of altitude change ft/s)、只读访问权限
    velocities_u_aero_fps = Property("velocities/u-aero-fps", "fps", access="R")  # 气动坐标系u轴速度属性：名称、描述(fps)、只读访问权限
    velocities_v_aero_fps = Property("velocities/v-aero-fps", "fps", access="R")  # 气动坐标系v轴速度属性：名称、描述(fps)、只读访问权限
    velocities_w_aero_fps = Property("velocities/w-aero-fps", "fps", access="R")  # 气动坐标系w轴速度属性：名称、描述(fps)、只读访问权限
    velocities_mach = Property("velocities/mach", "", access="R")  # 马赫数属性：名称、描述(空)、只读访问权限
    velocities_machU = Property("velocities/machU", "", access="R")  # 马赫数U属性：名称、描述(空)、只读访问权限
    velocities_eci_velocity_mag_fps = Property("velocities/eci-velocity-mag-fps", "fps", access="R")  # ECI速度幅值属性：名称、描述(fps)、只读访问权限
    velocities_vc_kts = Property("velocities/vc-kts", "kts", access="R")  # 真空速节属性：名称、描述(kts)、只读访问权限
    velocities_ve_fps = Property("velocities/ve-fps", "fps", access="R")  # 有效速度英尺/秒属性：名称、描述(fps)、只读访问权限
    velocities_ve_kts = Property("velocities/ve-kts", "kts", access="R")  # 有效速度节属性：名称、描述(kts)、只读访问权限
    velocities_vg_fps = Property("velocities/vg-fps", "fps", access="R")  # 地面速度英尺/秒属性：名称、描述(fps)、只读访问权限
    velocities_vt_fps = Property("velocities/vt-fps", "fps", access="R")  # 总速度英尺/秒属性：名称、描述(fps)、只读访问权限
    velocities_p_rad_sec = Property("velocities/p-rad_sec", "roll rate [rad/s]", -2 * math.pi, 2 * math.pi, access="R")  # 滚转角速度属性：名称、描述(roll rate rad/s)、最小值(-2π rad/s)、最大值(2π rad/s)、只读访问权限
    velocities_q_rad_sec = Property(
        "velocities/q-rad_sec", "pitch rate [rad/s]", -2 * math.pi, 2 * math.pi, access="R"
    )  # 俯仰角速度属性：名称、描述(pitch rate rad/s)、最小值(-2π rad/s)、最大值(2π rad/s)、只读访问权限
    velocities_r_rad_sec = Property("velocities/r-rad_sec", "yaw rate [rad/s]", -2 * math.pi, 2 * math.pi, access="R")  # 偏航角速度属性：名称、描述(yaw rate rad/s)、最小值(-2π rad/s)、最大值(2π rad/s)、只读访问权限
    velocities_p_aero_rad_sec = Property("velocities/p-aero-rad_sec", "rad/sec", access="R")  # 气动坐标系滚转角速度属性：名称、描述(rad/sec)、只读访问权限
    velocities_q_aero_rad_sec = Property("velocities/q-aero-rad_sec", "rad/sec", access="R")  # 气动坐标系俯仰角速度属性：名称、描述(rad/sec)、只读访问权限
    velocities_r_aero_rad_sec = Property("velocities/r-aero-rad_sec", "rad/sec", access="R")  # 气动坐标系偏航角速度属性：名称、描述(rad/sec)、只读访问权限
    velocities_phidot_rad_sec = Property("velocities/phidot-rad_sec", "rad/s", -2 * math.pi, 2 * math.pi, access="R")  # phi角变化率属性：名称、描述(rad/s)、最小值(-2π rad/s)、最大值(2π rad/s)、只读访问权限
    velocities_thetadot_rad_sec = Property(
        "velocities/thetadot-rad_sec", "rad/s", -2 * math.pi, 2 * math.pi, access="R"
    )  # theta角变化率属性：名称、描述(rad/s)、最小值(-2π rad/s)、最大值(2π rad/s)、只读访问权限
    velocities_psidot_rad_sec = Property("velocities/psidot-rad_sec", "rad/sec", -2 * math.pi, 2 * math.pi, access="R")  # psi角变化率属性：名称、描述(rad/sec)、最小值(-2π rad/s)、最大值(2π rad/s)、只读访问权限

    # Acceleration  # 加速度相关属性

    accelerations_pdot_rad_sec2 = Property(
        "accelerations/pdot-rad_sec2", "rad/sÂ²", -(8 / 180) * math.pi, (8 / 180) * math.pi, access="R"
    )  # 滚转角加速度属性：名称、描述(rad/s²)、最小值(-(8/180)*π rad/s²)、最大值((8/180)*π rad/s²)、只读访问权限
    accelerations_qdot_rad_sec2 = Property(
        "accelerations/qdot-rad_sec2", "rad/sÂ²", -(8 / 180) * math.pi, (8 / 180) * math.pi, access="R"
    )  # 俯仰角加速度属性：名称、描述(rad/s²)、最小值(-(8/180)*π rad/s²)、最大值((8/180)*π rad/s²)、只读访问权限
    accelerations_rdot_rad_sec2 = Property(
        "accelerations/rdot-rad_sec2", "rad/sÂ²", -(8 / 180) * math.pi, (8 / 180) * math.pi, access="R"
    )  # 偏航角加速度属性：名称、描述(rad/s²)、最小值(-(8/180)*π rad/s²)、最大值((8/180)*π rad/s²)、只读访问权限
    accelerations_vdot_ft_sec2 = Property("accelerations/vdot-ft_sec2", "ft/sÂ²", -4.0, 4.0, access="R")  # 速度加速度属性：名称、描述(ft/s²)、最小值(-4.0 ft/s²)、最大值(4.0 ft/s²)、只读访问权限
    accelerations_wdot_ft_sec2 = Property("accelerations/wdot-ft_sec2", "ft/sÂ²", -4.0, 4.0, access="R")  # w轴加速度属性：名称、描述(ft/s²)、最小值(-4.0 ft/s²)、最大值(4.0 ft/s²)、只读访问权限
    accelerations_udot_ft_sec2 = Property("accelerations/udot-ft_sec2", "ft/sÂ²", -4.0, 4.0, access="R")  # u轴加速度属性：名称、描述(ft/s²)、最小值(-4.0 ft/s²)、最大值(4.0 ft/s²)、只读访问权限
    accelerations_a_pilot_x_ft_sec2 = Property(
        "accelerations/a-pilot-x-ft_sec2", "pilot body x-axis acceleration [ft/sÂ²]", access="R"
    )  # 飞行员机体坐标系x轴加速度属性：名称、描述(pilot body x-axis acceleration ft/s²)、只读访问权限
    accelerations_a_pilot_y_ft_sec2 = Property(
        "accelerations/a-pilot-y-ft_sec2", "pilot body y-axis acceleration [ft/sÂ²]", access="R"
    )  # 飞行员机体坐标系y轴加速度属性：名称、描述(pilot body y-axis acceleration ft/s²)、只读访问权限
    accelerations_a_pilot_z_ft_sec2 = Property(
        "accelerations/a-pilot-z-ft_sec2", "pilot body z-axis acceleration [ft/sÂ²]", access="R"
    )  # 飞行员机体坐标系z轴加速度属性：名称、描述(pilot body z-axis acceleration ft/s²)、只读访问权限
    accelerations_n_pilot_x_norm = Property(
        "accelerations/n-pilot-x-norm", "pilot body x-axis acceleration, normalised", access="R"
    )  # 飞行员机体坐标系x轴归一化加速度属性：名称、描述(pilot body x-axis acceleration, normalised)、只读访问权限
    accelerations_n_pilot_y_norm = Property(
        "accelerations/n-pilot-y-norm", "pilot body y-axis acceleration, normalised", access="R"
    )  # 飞行员机体坐标系y轴归一化加速度属性：名称、描述(pilot body y-axis acceleration, normalised)、只读访问权限
    accelerations_n_pilot_z_norm = Property(
        "accelerations/n-pilot-z-norm", "pilot body z-axis acceleration, normalised", access="R"
    )  # 飞行员机体坐标系z轴归一化加速度属性：名称、描述(pilot body z-axis acceleration, normalised)、只读访问权限

    # aero  # 气动相关属性

    aero_alpha_deg = Property("aero/alpha-deg", "deg", access="R")  # 攻角角度属性：名称、描述(deg)、只读访问权限
    aero_beta_rad = Property("aero/beta-rad", "rad", access="R")  # 侧滑角弧度属性：名称、描述(rad)、只读访问权限

    # 控制状态部分，定义飞行器控制面和发动机的状态属性

    @staticmethod
    def update_equal_engine_props(sim, prop):  # 静态方法，用于更新所有发动机的指定属性
        """
        Update the given property for all engines
        :param sim: simulation to use
        :param prop: property to update
        """
        value = sim.get_property_value(prop)  # 获取当前属性值
        n = sim.jsbsim_exec.get_propulsion().get_num_engines()  # 获取发动机数量
        for i in range(1, n):  # 遍历除第一个发动机外的所有发动机
            sim.jsbsim_exec.set_property_value(prop.name_jsbsim + "[" + str(i) + "]", value)  # 设置每个发动机的属性值

    def update_equal_throttle_pos(sim):  # 更新所有发动机的油门位置
        JsbsimCatalog.update_equal_engine_props(sim, JsbsimCatalog.fcs_throttle_pos_norm)  # 调用静态方法更新油门位置

    def update_equal_mixture_pos(sim):  # 更新所有发动机的混合气位置
        JsbsimCatalog.update_equal_engine_props(sim, JsbsimCatalog.fcs_mixture_pos_norm)  # 调用静态方法更新混合气位置

    def update_equal_feather_pos(sim):  # 更新所有发动机的螺旋桨顺桨位置
        JsbsimCatalog.update_equal_engine_props(sim, JsbsimCatalog.fcs_feather_pos_norm)  # 调用静态方法更新顺桨位置

    def update_equal_advance_pos(sim):  # 更新所有发动机的螺旋桨变距位置
        JsbsimCatalog.update_equal_engine_props(sim, JsbsimCatalog.fcs_advance_pos_norm)  # 调用静态方法更新变距位置

    fcs_left_aileron_pos_norm = Property("fcs/left-aileron-pos-norm", "left aileron position, normalised", -1, 1)  # 左副翼位置属性，归一化值范围[-1,1]
    fcs_right_aileron_pos_norm = Property("fcs/right-aileron-pos-norm", "right aileron position, normalised", -1, 1)  # 右副翼位置属性，归一化值范围[-1,1]
    fcs_elevator_pos_norm = Property("fcs/elevator-pos-norm", "elevator position, normalised", -1, 1)  # 升降舵位置属性，归一化值范围[-1,1]
    fcs_rudder_pos_norm = Property("fcs/rudder-pos-norm", "rudder position, normalised", -1, 1)  # 方向舵位置属性，归一化值范围[-1,1]
    fcs_flap_pos_norm = Property("fcs/flap-pos-norm", "flap position, normalised", 0, 1)  # 襟翼位置属性，归一化值范围[0,1]
    fcs_speedbrake_pos_norm = Property("fcs/speedbrake-pos-norm", "speedbrake position, normalised", 0, 1)  # 减速板位置属性，归一化值范围[0,1]
    fcs_spoiler_pos_norm = Property("fcs/spoiler-pos-norm", "normalised")  # 扰流板位置属性，归一化值
    fcs_steer_pos_deg = Property("fcs/steer-pos-deg", "deg")  # 前轮转弯位置属性，单位为度
    fcs_throttle_pos_norm = Property(  # 油门位置属性定义
        "fcs/throttle-pos-norm", "throttle position, normalised", 0, 1, update=update_equal_throttle_pos  # 油门位置属性，归一化值范围[0,1]，带有更新函数
    )
    fcs_mixture_pos_norm = Property("fcs/mixture-pos-norm", "normalised", update=update_equal_mixture_pos)  # 混合气位置属性，归一化值，带有更新函数
    gear_gear_pos_norm = Property("gear/gear-pos-norm", "landing gear position, normalised", 0, 1)  # 起落架位置属性，归一化值范围[0,1]
    gear_num_units = Property("gear/num-units", "number of gears", access="R")  # 起落架数量属性，只读访问
    fcs_feather_pos_norm = Property("fcs/feather-pos-norm", "normalised", update=update_equal_feather_pos)  # 螺旋桨顺桨位置属性，归一化值，带有更新函数
    fcs_advance_pos_norm = Property("fcs/advance-pos-norm", "normalised", update=update_equal_advance_pos)  # 螺旋桨变距位置属性，归一化值，带有更新函数

    # 控制命令部分，定义飞行器控制面和发动机的命令属性

    def update_equal_throttle_cmd(sim):  # 更新所有发动机的油门命令
        JsbsimCatalog.update_equal_engine_props(sim, JsbsimCatalog.fcs_throttle_cmd_norm)  # 调用静态方法更新油门命令

    def update_equal_mixture_cmd(sim):  # 更新所有发动机的混合气命令
        JsbsimCatalog.update_equal_engine_props(sim, JsbsimCatalog.fcs_mixture_cmd_norm)  # 调用静态方法更新混合气命令

    def update_equal_advance_cmd(sim):  # 更新所有发动机的螺旋桨变距命令
        JsbsimCatalog.update_equal_engine_props(sim, JsbsimCatalog.fcs_advance_cmd_norm)  # 调用静态方法更新变距命令

    def update_equal_feather_cmd(sim):  # 更新所有发动机的螺旋桨顺桨命令
        JsbsimCatalog.update_equal_engine_props(sim, JsbsimCatalog.fcs_feather_cmd_norm)  # 调用静态方法更新顺桨命令

    @staticmethod
    def update_equal_brake_props(sim):  # 静态方法，用于更新左右刹车命令使其等于中刹车命令
        value = sim.get_property_value(JsbsimCatalog.fcs_center_brake_cmd_norm)  # 获取中刹车命令值
        sim.jsbsim_exec.set_property_value(JsbsimCatalog.fcs_left_brake_cmd_norm.name_jsbsim, value)  # 设置左刹车命令值
        sim.jsbsim_exec.set_property_value(JsbsimCatalog.fcs_right_brake_cmd_norm.name_jsbsim, value)  # 设置右刹车命令值

    def update_equal_brake_cmd(sim):  # 更新所有刹车命令
        JsbsimCatalog.update_equal_brake_props(sim)  # 调用静态方法更新刹车命令

    fcs_aileron_cmd_norm = Property("fcs/aileron-cmd-norm", "aileron commanded position, normalised", -1.0, 1.0)  # 副翼命令位置属性，归一化值范围[-1,1]
    fcs_elevator_cmd_norm = Property("fcs/elevator-cmd-norm", "elevator commanded position, normalised", -1.0, 1.0)  # 升降舵命令位置属性，归一化值范围[-1,1]
    fcs_rudder_cmd_norm = Property("fcs/rudder-cmd-norm", "rudder commanded position, normalised", -1.0, 1.0)  # 方向舵命令位置属性，归一化值范围[-1,1]
    fcs_throttle_cmd_norm = Property(  # 油门命令位置属性定义
        "fcs/throttle-cmd-norm", "throttle commanded position, normalised", 0.0, 0.9, update=update_equal_throttle_cmd  # 油门命令位置属性，归一化值范围[0,0.9]，带有更新函数
    )
    fcs_mixture_cmd_norm = Property(  # 混合气命令设置属性定义
        "fcs/mixture-cmd-norm", "engine mixture setting, normalised", 0.0, 1.0, update=update_equal_mixture_cmd  # 混合气命令设置属性，归一化值范围[0,1]，带有更新函数
    )
    gear_gear_cmd_norm = Property("gear/gear-cmd-norm", "all landing gear commanded position, normalised", 0.0, 1.0)  # 所有起落架命令位置属性，归一化值范围[0,1]
    fcs_speedbrake_cmd_norm = Property("fcs/speedbrake-cmd-norm", "normalised")  # 减速板命令位置属性，归一化值
    fcs_left_brake_cmd_norm = Property("fcs/left-brake-cmd-norm", "Left brake command(normalized)", 0.0, 1.0)  # 左刹车命令属性，归一化值范围[0,1]
    fcs_center_brake_cmd_norm = Property(  # 中刹车命令属性定义
        "fcs/center-brake-cmd-norm", "normalised", 0.0, 1.0, update=update_equal_brake_cmd  # 中刹车命令属性，归一化值范围[0,1]，带有更新函数
    )
    fcs_right_brake_cmd_norm = Property("fcs/right-brake-cmd-norm", "Right brake command(normalized)", 0.0, 1.0)  # 右刹车命令属性，归一化值范围[0,1]
    fcs_spoiler_cmd_norm = Property("fcs/spoiler-cmd-norm", "normalised")  # 扰流板命令位置属性，归一化值
    fcs_flap_cmd_norm = Property("fcs/flap-cmd-norm", "normalised")  # 襟翼命令位置属性，归一化值
    fcs_steer_cmd_norm = Property("fcs/steer-cmd-norm", "Steer command(normalized)", -1.0, 1.0)  # 前轮转弯命令属性，归一化值范围[-1,1]
    fcs_advance_cmd_norm = Property("fcs/advance-cmd-norm", "normalised", update=update_equal_advance_cmd)  # 螺旋桨变距命令属性，归一化值，带有更新函数
    fcs_feather_cmd_norm = Property("fcs/feather-cmd-norm", "normalised", update=update_equal_feather_cmd)  # 螺旋桨顺桨命令属性，归一化值，带有更新函数

    # 初始条件部分，定义飞行器初始状态属性

    ic_h_sl_ft = Property("ic/h-sl-ft", "initial altitude MSL [ft]", position_h_sl_ft.min, position_h_sl_ft.max)  # 初始海拔高度属性，单位英尺
    ic_h_agl_ft = Property("ic/h-agl-ft", "", position_h_sl_ft.min, position_h_sl_ft.max)  # 初始地面以上高度属性，单位英尺
    ic_geod_alt_ft = Property("ic/geod-alt-ft", "ft")  # 地理纬度高度属性，单位英尺
    ic_sea_level_radius_ft = Property("ic/sea-level-radius-ft", "ft")  # 海平面半径属性，单位英尺
    ic_terrain_elevation_ft = Property("ic/terrain-elevation-ft", "ft")  # 地形高度属性，单位英尺
    ic_long_gc_deg = Property("ic/long-gc-deg", "initial geocentric longitude [deg]")  # 初始地心经度属性，单位度
    ic_long_gc_rad = Property("ic/long-gc-rad", "rad")  # 初始地心经度属性，单位弧度
    ic_lat_gc_deg = Property("ic/lat-gc-deg", "deg")  # 初始地心纬度属性，单位度
    ic_lat_gc_rad = Property("ic/lat-gc-rad", "rad")  # 初始地心纬度属性，单位弧度
    ic_lat_geod_deg = Property("ic/lat-geod-deg", "initial geodesic latitude [deg]")  # 初始大地纬度属性，单位度
    ic_lat_geod_rad = Property("ic/lat-geod-rad", "rad")  # 初始大地纬度属性，单位弧度
    ic_psi_true_deg = Property(  # 初始真实航向属性定义
        "ic/psi-true-deg", "initial (true) heading [deg]", attitude_psi_deg.min, attitude_psi_deg.max  # 初始真实航向属性，单位度
    )
    ic_psi_true_rad = Property("ic/psi-true-rad", "rad")  # 初始真实航向属性，单位弧度
    ic_theta_deg = Property("ic/theta-deg", "deg")  # 俯仰角属性，单位度
    ic_theta_rad = Property("ic/theta-rad", "rad")  # 俯仰角属性，单位弧度
    ic_phi_deg = Property("ic/phi-deg", "deg")  # 滚转角属性，单位度
    ic_phi_rad = Property("ic/phi-rad", "rad")  # 滚转角属性，单位弧度
    ic_alpha_deg = Property("ic/alpha-deg", "deg")  # 攻角属性，单位度
    ic_alpha_rad = Property("ic/alpha-rad", "rad")  # 攻角属性，单位弧度
    ic_beta_deg = Property("ic/beta-deg", "deg")  # 侧滑角属性，单位度
    ic_beta_rad = Property("ic/beta-rad", "rad")  # 侧滑角属性，单位弧度
    ic_gamma_deg = Property("ic/gamma-deg", "deg")  # 航迹角属性，单位度
    ic_gamma_rad = Property("ic/gamma-rad", "rad")  # 航迹角属性，单位弧度
    ic_mach = Property("ic/mach", "")  # 马赫数属性
    ic_u_fps = Property("ic/u-fps", "body frame x-axis velocity; positive forward [ft/s]")  # 机体坐标系x轴速度属性，正值表示向前，单位英尺/秒
    ic_v_fps = Property("ic/v-fps", "body frame y-axis velocity; positive right [ft/s]")  # 机体坐标系y轴速度属性，正值表示向右，单位英尺/秒
    ic_w_fps = Property("ic/w-fps", "body frame z-axis velocity; positive down [ft/s]")  # 机体坐标系z轴速度属性，正值表示向下，单位英尺/秒
    ic_p_rad_sec = Property("ic/p-rad_sec", "roll rate [rad/s]")  # 滚转角速度属性，单位弧度/秒
    ic_q_rad_sec = Property("ic/q-rad_sec", "pitch rate [rad/s]")  # 俯仰角速度属性，单位弧度/秒
    ic_r_rad_sec = Property("ic/r-rad_sec", "yaw rate [rad/s]")  # 偏航角速度属性，单位弧度/秒
    ic_roc_fpm = Property("ic/roc-fpm", "initial rate of climb [ft/min]")  # 初始爬升率属性，单位英尺/分钟
    ic_roc_fps = Property("ic/roc-fps", "fps")  # 初始爬升率属性，单位英尺/秒
    ic_vc_kts = Property("ic/vc-kts", "kts")  # 校正空速属性，单位节
    ic_vd_fps = Property("ic/vd-fps", "fps")  # 下降速度属性，单位英尺/秒
    ic_ve_fps = Property("ic/ve-fps", "fps")  # 东向速度属性，单位英尺/秒
    ic_ve_kts = Property("ic/ve-kts", "kts")  # 东向速度属性，单位节
    ic_vg_fps = Property("ic/vg-fps", "fps")  # 地速属性，单位英尺/秒
    ic_vg_kts = Property("ic/vg-kts", "kts")  # 地速属性，单位节
    ic_vn_fps = Property("ic/vn-fps", "fps")  # 北向速度属性，单位英尺/秒
    ic_vt_fps = Property("ic/vt-fps", "fps")  # 真实空速属性，单位英尺/秒
    ic_vt_kts = Property("ic/vt-kts", "kts")  # 真实空速属性，单位节
    ic_vw_bx_fps = Property("ic/vw-bx-fps", "fps")  # 风速在机体坐标系x轴分量属性，单位英尺/秒
    ic_vw_by_fps = Property("ic/vw-by-fps", "fps")  # 风速在机体坐标系y轴分量属性，单位英尺/秒
    ic_vw_bz_fps = Property("ic/vw-bz-fps", "fps")  # 风速在机体坐标系z轴分量属性，单位英尺/秒
    ic_vw_dir_deg = Property("ic/vw-dir-deg", "deg")  # 风向属性，单位度
    ic_vw_down_fps = Property("ic/vw-down-fps", "fps")  # 下降风速分量属性，单位英尺/秒
    ic_vw_east_fps = Property("ic/vw-east-fps", "fps")  # 东风速分量属性，单位英尺/秒
    ic_vw_mag_fps = Property("ic/vw-mag-fps", "fps")  # 风速大小属性，单位英尺/秒
    ic_vw_north_fps = Property("ic/vw-north-fps", "fps")  # 北风速分量属性，单位英尺/秒
    ic_targetNlf = Property("ic/targetNlf", "")  # 目标法向负载因子属性

    # engines

    propulsion_engine_set_running = Property("propulsion/engine/set-running", "engine running (0/1 bool)")
    propulsion_set_running = Property("propulsion/set-running", "set engine running (-1 for all engines)", access="W")
    propulsion_tank_contents_lbs = Property("propulsion/tank/contents-lbs", "")

    # simulation

    simulation_dt = Property("simulation/dt", "JSBSim simulation timestep [s]", access="R")
    simulation_sim_time_sec = Property("simulation/sim-time-sec", "Simulation time [s]", access="R")
    simulation_do_simple_trim = Property("simulation/do_simple_trim", "", access="W")

    # Auto Pilot
    ap_vg_hold = Property("ap/vg-hold", "Auto Pilot ON OFF")


class ExtraCatalog(Property, Enum):
    """
    A class to define and store new properties not implemented in JSBSim
    """

    # state in other formats

    position_h_sl_m = Property(
        "position/h-sl-m", "altitude above mean sea level [m]", -500, 26000, access="R",
        update=lambda sim: sim.set_property_value(
            ExtraCatalog.position_h_sl_m,
            sim.get_property_value(JsbsimCatalog.position_h_sl_ft) * 0.3048))

    velocities_v_north_mps = Property(
        "velocities/v-north-mps", "velocity true north [m/s]", -700, 700, access="R",
        update=lambda sim: sim.set_property_value(
            ExtraCatalog.velocities_v_north_mps,
            sim.get_property_value(JsbsimCatalog.velocities_v_north_fps) * 0.3048))

    velocities_v_east_mps = Property(
        "velocities/v-east-mps", "velocity east [m/s]", -700, 700, access="R",
        update=lambda sim: sim.set_property_value(
            ExtraCatalog.velocities_v_east_mps,
            sim.get_property_value(JsbsimCatalog.velocities_v_east_fps) * 0.3048))

    velocities_v_down_mps = Property(
        "velocities/v-down-mps", "velocity downwards [m/s]", -700, 700, access="R",
        update=lambda sim: sim.set_property_value(
            ExtraCatalog.velocities_v_down_mps,
            sim.get_property_value(JsbsimCatalog.velocities_v_down_fps) * 0.3048))

    velocities_vc_mps = Property(
        "velocities/vc-mps", "airspeed in knots [m/s]", 0, 1400, access="R",
        update=lambda sim: sim.set_property_value(
            ExtraCatalog.velocities_vc_mps,
            sim.get_property_value(JsbsimCatalog.velocities_vc_fps) * 0.3048))

    velocities_u_mps = Property(
        "velocities/u-mps", "body frame x-axis velocity [m/s]", -700, 700, access="R",
        update=lambda sim: sim.set_property_value(
            ExtraCatalog.velocities_u_mps,
            sim.get_property_value(JsbsimCatalog.velocities_u_fps) * 0.3048))

    velocities_v_mps = Property(
        "velocities/v-mps", "body frame y-axis velocity [m/s]", -700, 700, access="R",
        update=lambda sim: sim.set_property_value(
            ExtraCatalog.velocities_v_mps,
            sim.get_property_value(JsbsimCatalog.velocities_v_fps) * 0.3048))

    velocities_w_mps = Property(
        "velocities/w-mps", "body frame z-axis velocity [m/s]", -700, 700, access="R",
        update=lambda sim: sim.set_property_value(
            ExtraCatalog.velocities_w_mps,
            sim.get_property_value(JsbsimCatalog.velocities_w_fps) * 0.3048))

    def update_delta_altitude(sim):
        value = (sim.get_property_value(ExtraCatalog.target_altitude_ft) - sim.get_property_value(JsbsimCatalog.position_h_sl_ft)) * 0.3048
        sim.set_property_value(ExtraCatalog.delta_altitude, value)

    def update_delta_heading(sim):
        value = in_range_deg(
            sim.get_property_value(ExtraCatalog.target_heading_deg) - sim.get_property_value(JsbsimCatalog.attitude_psi_deg)
        )
        sim.set_property_value(ExtraCatalog.delta_heading, value)

    def update_delta_velocities(sim):
        value = (sim.get_property_value(ExtraCatalog.target_velocities_u_mps) - sim.get_property_value(ExtraCatalog.velocities_u_mps))
        sim.set_property_value(ExtraCatalog.delta_velocities_u, value)

    @staticmethod
    def update_property_incr(sim, discrete_prop, prop, incr_prop):
        value = sim.get_property_value(discrete_prop)
        if value == 0:
            pass  # 如果离散属性值为0，则不执行任何操作
        else:
            if value == 1:
                sim.set_property_value(prop, sim.get_property_value(prop) - sim.get_property_value(incr_prop))  # 如果离散属性值为1，则将属性值减去增量值
            elif value == 2:
                sim.set_property_value(prop, sim.get_property_value(prop) + sim.get_property_value(incr_prop))  # 如果离散属性值为2，则将属性值加上增量值
            sim.set_property_value(discrete_prop, 0)  # 将离散属性值重置为0

    def update_throttle_cmd_dir(sim):
        ExtraCatalog.update_property_incr(
            sim, ExtraCatalog.throttle_cmd_dir, JsbsimCatalog.fcs_throttle_cmd_norm, ExtraCatalog.incr_throttle
        )  # 更新油门指令方向，通过调用update_property_incr方法调整油门指令值

    def update_aileron_cmd_dir(sim):
        ExtraCatalog.update_property_incr(
            sim, ExtraCatalog.aileron_cmd_dir, JsbsimCatalog.fcs_aileron_cmd_norm, ExtraCatalog.incr_aileron
        )  # 更新副翼指令方向，通过调用update_property_incr方法调整副翼指令值

    def update_elevator_cmd_dir(sim):
        ExtraCatalog.update_property_incr(
            sim, ExtraCatalog.elevator_cmd_dir, JsbsimCatalog.fcs_elevator_cmd_norm, ExtraCatalog.incr_elevator
        )  # 更新升降舵指令方向，通过调用update_property_incr方法调整升降舵指令值

    def update_rudder_cmd_dir(sim):
        ExtraCatalog.update_property_incr(
            sim, ExtraCatalog.rudder_cmd_dir, JsbsimCatalog.fcs_rudder_cmd_norm, ExtraCatalog.incr_rudder
        )  # 更新方向舵指令方向，通过调用update_property_incr方法调整方向舵指令值

    def update_detect_extreme_state(sim):
        """
        Check whether the simulation is going through excessive values before it returns NaN values.
        Store the result in detect_extreme_state property.
        检查仿真是否出现极端值，以避免返回NaN值。
        将结果存储在detect_extreme_state属性中。
        """
        extreme_velocity = sim.get_property_value(JsbsimCatalog.velocities_eci_velocity_mag_fps) >= 1e10  # 检查地心惯性坐标系速度是否超过极限值
        extreme_rotation = (
            norm(
                sim.get_property_values(
                    [
                        JsbsimCatalog.velocities_p_rad_sec,
                        JsbsimCatalog.velocities_q_rad_sec,
                        JsbsimCatalog.velocities_r_rad_sec,
                    ]
                )
            ) >= 1000
        )  # 检查旋转角速度是否超过极限值
        extreme_altitude = sim.get_property_value(JsbsimCatalog.position_h_sl_ft) >= 1e10  # 检查海拔高度是否超过极限值
        extreme_acceleration = (
            max(
                [
                    abs(sim.get_property_value(JsbsimCatalog.accelerations_n_pilot_x_norm)),
                    abs(sim.get_property_value(JsbsimCatalog.accelerations_n_pilot_y_norm)),
                    abs(sim.get_property_value(JsbsimCatalog.accelerations_n_pilot_z_norm)),
                ]
            ) > 1e1
        )  # acceleration larger than 10G  # 检查加速度是否超过10G极限值
        sim.set_property_value(
            ExtraCatalog.detect_extreme_state,
            extreme_altitude or extreme_rotation or extreme_velocity or extreme_acceleration,
        )  # 如果任何一项超过极限值，则设置detect_extreme_state属性为True

    # position and attitude  位置和姿态属性定义

    delta_altitude = Property(
        "position/delta-altitude-to-target-m",
        "delta altitude to target [m]",
        -40000,
        40000,
        access="R",
        update=update_delta_altitude,
    )  # 目标高度差属性，单位为米(m)，取值范围-40000到40000，只读访问，通过update_delta_altitude方法更新值
    delta_heading = Property(
        "position/delta-heading-to-target-deg",
        "delta heading to target [deg]",
        -180,
        180,
        access="R",
        update=update_delta_heading,
    )  # 目标航向差属性，单位为度(deg)，取值范围-180到180，只读访问，通过update_delta_heading方法更新值
    delta_velocities_u = Property(
        "position/delta-velocities_u-to-target-mps",
        "delta velocities_u to target",
        -1400,
        1400,
        access="R",
        update=update_delta_velocities,
    )  # 目标u轴速度差属性，单位为米/秒(m/s)，取值范围-1400到1400，只读访问，通过update_delta_velocities方法更新值
    # controls command  控制命令属性定义

    throttle_cmd_dir = Property(
        "fcs/throttle-cmd-dir",
        "direction to move the throttle",
        0,
        2,
        spaces=Discrete,
        access="W",
        update=update_throttle_cmd_dir,
    )  # 油门指令方向属性，0表示无操作，1表示减少，2表示增加，离散空间，写入访问，通过update_throttle_cmd_dir方法更新值
    incr_throttle = Property("fcs/incr-throttle", "incrementation throttle", 0, 1)  # 油门增量属性，取值范围0到1
    aileron_cmd_dir = Property(
        "fcs/aileron-cmd-dir",
        "direction to move the aileron",
        0,
        2,
        spaces=Discrete,
        access="W",
        update=update_aileron_cmd_dir,
    )  # 副翼指令方向属性，0表示无操作，1表示减少，2表示增加，离散空间，写入访问，通过update_aileron_cmd_dir方法更新值
    incr_aileron = Property("fcs/incr-aileron", "incrementation aileron", 0, 1)  # 副翼增量属性，取值范围0到1
    elevator_cmd_dir = Property(
        "fcs/elevator-cmd-dir",
        "direction to move the elevator",
        0,
        2,
        spaces=Discrete,
        access="W",
        update=update_elevator_cmd_dir,
    )  # 升降舵指令方向属性，0表示无操作，1表示减少，2表示增加，离散空间，写入访问，通过update_elevator_cmd_dir方法更新值
    incr_elevator = Property("fcs/incr-elevator", "incrementation elevator", 0, 1)  # 升降舵增量属性，取值范围0到1
    rudder_cmd_dir = Property(
        "fcs/rudder-cmd-dir",
        "direction to move the rudder",
        0,
        2,
        spaces=Discrete,
        access="W",
        update=update_rudder_cmd_dir,
    )  # 方向舵指令方向属性，0表示无操作，1表示减少，2表示增加，离散空间，写入访问，通过update_rudder_cmd_dir方法更新值
    incr_rudder = Property("fcs/incr-rudder", "incrementation rudder", 0, 1)  # 方向舵增量属性，取值范围0到1

    # detect functions  检测功能属性定义

    detect_extreme_state = Property(
        "detect/extreme-state",
        "detect extreme rotation, velocity and altitude",
        0,
        1,
        spaces=Discrete,
        access="R",
        update=update_detect_extreme_state,
    )  # 极端状态检测属性，0表示正常，1表示检测到极端状态，离散空间，只读访问，通过update_detect_extreme_state方法更新值

    # target conditions  目标条件属性定义

    target_altitude_ft = Property(
        "tc/h-sl-ft",
        "target altitude MSL [ft]",
        JsbsimCatalog.position_h_sl_ft.min,
        JsbsimCatalog.position_h_sl_ft.max,
    )  # 目标海拔高度属性，单位为英尺(ft)，取值范围与JSBSim中的位置高度属性相同
    target_heading_deg = Property(
        "tc/target-heading-deg",
        "target heading [deg]",
        JsbsimCatalog.attitude_psi_deg.min,
        JsbsimCatalog.attitude_psi_deg.max,
    )  # 目标航向属性，单位为度(deg)，取值范围与JSBSim中的航向角属性相同
    target_velocities_u_mps = Property(
        "tc/target-velocity-u-mps",
        "target heading [mps]",
        -700,
        700
    )  # 目标u轴速度属性，单位为米/秒(m/s)，取值范围-700到700
    target_vg = Property("tc/target-vg", "target ground velocity [ft/s]")  # 目标地面速度属性，单位为英尺/秒(ft/s)
    target_time = Property("tc/target-time-sec", "target time [sec]", 0)  # 目标时间属性，单位为秒(sec)，最小值为0
    target_latitude_geod_deg = Property("tc/target-latitude-geod-deg", "target geocentric latitude [deg]", -90, 90)  # 目标大地纬度属性，单位为度(deg)，取值范围-90到90
    target_longitude_geod_deg = Property(
        "tc/target-longitude-geod-deg", "target geocentric longitude [deg]", -180, 180
    )  # 目标大地经度属性，单位为度(deg)，取值范围-180到180
    heading_check_time = Property("heading_check_time", "time to check whether current time reaches heading time", 0, 1000000)  # 航向检查时间属性，用于检查当前时间是否达到航向时间，取值范围0到1000000


class MixedCatalog(dict):
    """
    一个用于存储在 JSBSim 仿真期间初始化和使用的 jsbsim 属性和额外属性的类。
    A class to store both jsbsim & extra properties initiated and used during jsbsim simulation.
    """  # 类文档字符串，说明该类用于存储JSBSim和额外属性的类，这些属性在JSBSim仿真过程中被初始化和使用。

    def __getitem__(self, name):
        try:
            return super().__getitem__(name)
        except KeyError:  # look for the property in ExtraCatalog and JsbsimCatalog  在ExtraCatalog和JsbsimCatalog中查找属性
            try:
                self[name] = ExtraCatalog[name].value
            except KeyError:
                self[name] = JsbsimCatalog[name].value
        return super().__getitem__(name)

    def __getattr__(self, name):
        return self[name]  # 返回指定名称的属性值

    def add_jsbsim_props(self, jsbsim_props):
        """Add to Catalog jsbsim properties from jbsbsim_props

        Args:
            jsbsim_props (list): list of 'name_jsbsim (access)' of jsbsim properties
        从jbsbsim_props中添加JSBSim属性到目录中
        
        参数:
            jsbsim_props (list): JSBSim属性列表，格式为'name_jsbsim (access)'
        """
        for jsbsim_prop in jsbsim_props:
            if jsbsim_prop.strip() == "":
                continue  # skip empty line  跳过空行
            
            # Split the property string and handle different formats
            parts = jsbsim_prop.split(" ", 1)  # Split only on the first space
            if len(parts) < 1:
                continue  # Skip if no parts found
                
            name_jsbsim = parts[0]
            access = "RW"  # Default access if not specified
            
            # If access is specified, parse it
            if len(parts) > 1:
                access = re.sub(r"[\(\)]", "", parts[1])  # remove parenthesis from the flag  移除访问标志中的括号
            
            name = re.sub(r"_$", "", re.sub(r"[\-/\]\[]+", "_", name_jsbsim))  # get property name from jsbsim name  从JSBSim名称中获取属性名称
            if name not in self:
                assert name not in ExtraCatalog.__members__, \
                    f"{name} has been defined in JSBSim, use another name in ExtraCatalog"  # 断言：如果名称已在ExtraCatalog中定义，则抛出异常
                try:
                    self[name] = JsbsimCatalog[name].value
                except KeyError:
                    self[name] = Property(name_jsbsim=name_jsbsim, access=access)  # 如果在JsbsimCatalog中找不到属性，则创建新的Property对象


# an instantiation of MixedCatalog used for simulation
Catalog = MixedCatalog()  # 创建MixedCatalog类的实例，用于仿真
