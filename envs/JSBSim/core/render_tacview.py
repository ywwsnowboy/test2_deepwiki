"""
# @Author: ywwsnowboy@outlook.com
# @Date: 2025-10-20 18:51:49
# @LastEditors: ywwsnowboy@outlook.com
# @LastEditTime: 2025-10-20 23:36:01
# @FilePath: /CloseAirCombat/envs/JSBSim/core/render_tacview.py
# @Description: 
# @Input: 
# @Output: 
# @
# @Copyright (c) 2025 by ywwsnowboy@outlook.com, All Rights Reserved. 
"""
import time  # 导入time模块，用于时间相关操作
from socket import *  # 从socket模块导入所有内容，用于网络通信
import numpy as np  # 导入numpy库，用于数值计算

'''
These functions are used for absolute lat and lon  # 注释：这些函数用于绝对经纬度
port and my_id are according to example in https://www.tacview.net/documentation/acmi/en/  # 注释：端口和my_id根据https://www.tacview.net/documentation/acmi/en/中的示例

NOTE:  # 注释：注意事项
1. Download Tacview  # 注释：1. 下载Tacview
2. Run several episodes and save the trajectories  # 注释：2. 运行几个回合并保存轨迹
3. Open the application, start listening  # 注释：3. 打开应用程序，开始监听
4. Call the `data_replay` as shown in __main__  # 注释：4. 按照__main__中所示调用`data_replay`
Custom config:  # 注释：自定义配置
- PORT, default=21567  # 注释：- 端口，默认值为21567
- password, default='f16sim'  # 注释：- 密码，默认值为'f16sim'
'''

class TacviewClient:  # 定义Tacview客户端类
    def __init__(self):  # 初始化方法
        HOST = ''  # 定义主机地址为空字符串，表示监听所有可用接口
        PORT = 21567  # 定义端口号为21567
        ADDR = (HOST, PORT)  # 定义地址元组

        self.server_socket = socket(AF_INET, SOCK_STREAM)  # 创建TCP套接字
        self.server_socket.bind(ADDR)  # 绑定地址到套接字
        self.server_socket.listen(10) # max 10 tacview client  # 开始监听连接，最大连接数为10

        print('waiting for connection to Tacview...')  # 打印等待连接信息
        self.socket, address = self.server_socket.accept() # client socket  # 接受客户端连接
        print('...connected from: ', address)  # 打印连接成功信息

    def init_tcp(self, password='f16sim', reference_time='2020-04-01T00:00:00Z'):  # 初始化TCP连接方法，接收密码和参考时间参数
        BUFSIZE = 1024  # 定义缓冲区大小为1024字节
        # handshake info  # 注释：握手信息
        self.socket.send(bytes('XtraLib.Stream.0\n', 'utf-8'))  # 发送XtraLib流协议版本信息
        self.socket.send(bytes('Tacview.RealTimeTelemetry.0\n', 'utf-8'))  # 发送Tacview实时遥测协议版本信息
        self.socket.send(bytes('F16\n', 'utf-8'))  # 发送飞行器类型信息
        self.socket.send(bytes(password+'\0', 'utf-8'))  # 发送密码信息

        # print received data  # 注释：打印接收到的数据
        data = str(self.socket.recv(BUFSIZE), encoding='utf-8')  # 接收数据并转换为字符串
        try:  # 尝试执行以下代码
            data  # 检查数据是否存在
        except NameError:  # 如果发生NameError异常
            print("no data received")  # 打印未接收到数据信息
        else:  # 如果没有异常
            print(data)  # 打印接收到的数据

        # begin sending with acmi headers  # 注释：开始发送ACMI头部信息
        self.socket.send(bytes('FileType=text/acmi/tacview\n', 'utf-8'))  # 发送文件类型信息
        self.socket.send(bytes('FileVersion=2.1\n', 'utf-8'))  # 发送文件版本信息
        self.socket.send(bytes('0,ReferenceTime='+reference_time+'\n', 'utf-8'))  # 发送参考时间信息


    def send(self, time, state_in, my_id='3000102', name='F16', color='Blue'):  # 发送数据方法，接收时间、状态、ID、名称和颜色参数
        """
        Args:  # 注释：参数说明
            time(float): second, max precision: 0.001s (recommend 0.01s/frame)  # 注释：时间(浮点数)：秒，最大精度：0.001秒(建议0.01秒/帧)
            state_in(list): [lon, lat, alt, roll, pitch, yaw]  # 注释：输入状态列表：[经度, 纬度, 高度, 滚转, 俯仰, 偏航]
                lon/lat: degree, max precision: 0.0000001 degree  # 注释：经度/纬度：度，最大精度：0.0000001度
                alt: meter, max precision: 0.01m  # 注释：高度：米，最大精度：0.01米
                roll/pitch/yaw: degree, max precision: 0.1 degree  # 注释：滚转/俯仰/偏航：度，最大精度：0.1度
            color(str): 'Red' or 'Blue', distinguish different sides  # 注释：颜色(字符串)：'Red'或'Blue'，用于区分不同阵营
        NOTE:  # 注释：注意事项
            roll: left roll = negative  # 注释：滚转：左滚转为负值
            pitch: up head = positive  # 注释：俯仰：抬头为正值
            yaw: north=0, left(anti-clockwise) = negative  # 注释：偏航：北向为0，左转(逆时针)为负值
        """
        state_in = np.resize(state_in,(6,))  # 调整状态数组大小为6个元素
        [lon, lat, alt, roll, pitch, yaw] = state_in  # 解包状态数组为各个变量

        # send relative time  # 注释：发送相对时间
        self.socket.send(bytes('#' + str(time) + '\n', 'utf-8'))  # 发送时间信息

        # send flight state  # 注释：发送飞行状态
        send_str = my_id + ',T=' + str(lon) + '|' + str(lat) + '|' + str(alt) + '|' \
                                 + str(roll) +'|' + str(pitch) +'|' + str(yaw) + ',Name=' + str(name) + ',Color=' + str(color) + '\n'  # 构造发送字符串，包含ID和位置信息，继续构造发送字符串，包含姿态信息、名称和颜色
        self.socket.send(bytes(send_str, 'utf-8'))  # 发送飞行状态信息

    def close(self):  # 关闭连接方法
        self.socket.close()  # 关闭客户端套接字
        self.server_socket.close()  # 关闭服务器套接字


def show_tacview(display: TacviewClient, sim_time, state, my_id='3000001', name='F16', color='Blue'):  # 定义显示Tacview函数，接收显示客户端、仿真时间、状态等参数
    display.send(time=sim_time,  # 调用display的send方法发送数据
                 state_in=[state[0],                    # lon, unit: degree  # 经度，单位：度
                           state[1],                    # lat, unit: degree  # 纬度，单位：度
                           state[2],                    # alt, unit: meter  # 高度，单位：米
                           state[3] * 180 / np.pi,      # roll, unit: rad => degree  # 滚转，单位：弧度转度
                           state[4] * 180 / np.pi,      # pitch, unit: rad => degree  # 俯仰，单位：弧度转度
                           state[5] * 180 / np.pi],     # yaw, unit: rad => degree  # 偏航，单位：弧度转度
                 my_id=my_id, name=name, color=color)  # 传递ID、名称和颜色参数


def data_replay(data):  # 定义数据回放函数，接收数据参数
    display = TacviewClient()  # 创建Tacview客户端实例
    display.init_tcp()  # 初始化TCP连接
    for time_step in range(len(data) + 2):  # 遍历数据时间步，增加2是为了确保能显示到最后一个数据点
        time_step = min(time_step, len(data) - 1)  # 确保时间步不超过数据长度
        time.sleep(0.07)  # 暂停0.07秒，控制回放速度
        if len(data[time_step]) == 36:  # 如果数据长度为36（6个飞行器，每个6个状态参数）
            show_tacview(display, sim_time=time_step / 12, state=data[time_step][:6], my_id='300001', name='F16', color='Blue')  # 显示第一个F16战斗机
            show_tacview(display, sim_time=time_step / 12, state=data[time_step][6:12], my_id='300002', name='FIM92C', color='Blue')  # 显示第一个FIM92C导弹
            show_tacview(display, sim_time=time_step / 12, state=data[time_step][12:18], my_id='300003', name='FIM92C', color='Blue')  # 显示第二个FIM92C导弹
            show_tacview(display, sim_time=time_step / 12, state=data[time_step][18:24], my_id='300004', name='F16', color='Red')  # 显示第二个F16战斗机
            show_tacview(display, sim_time=time_step / 12, state=data[time_step][24:30], my_id='300005', name='FIM92C', color='Red')  # 显示第三个FIM92C导弹
            show_tacview(display, sim_time=time_step / 12, state=data[time_step][30:36], my_id='300006', name='FIM92C', color='Red')  # 显示第四个FIM92C导弹
        elif len(data[time_step]) == 24:  # 如果数据长度为24（4个飞行器，每个6个状态参数）
            show_tacview(display, sim_time=time_step / 12, state=data[time_step][:6], my_id='300001', name='F16', color='Blue')  # 显示第一个F16战斗机
            show_tacview(display, sim_time=time_step / 12, state=data[time_step][6:12], my_id='300002', name='FIM92C', color='Blue')  # 显示第一个FIM92C导弹
            show_tacview(display, sim_time=time_step / 12, state=data[time_step][12:18], my_id='300003', name='F16', color='Red')  # 显示第二个F16战斗机
            show_tacview(display, sim_time=time_step / 12, state=data[time_step][18:24], my_id='300004', name='FIM92C', color='Red')  # 显示第二个FIM92C导弹
        elif len(data[time_step]) == 12:  # 如果数据长度为12（2个飞行器，每个6个状态参数）
            show_tacview(display, sim_time=time_step / 12, state=data[time_step][:6], my_id='3000001', name='F16', color='Blue')  # 显示第一个F16战斗机
            show_tacview(display, sim_time=time_step / 12, state=data[time_step][6:], my_id='3000002', name='F16', color='Red')  # 显示第二个F16战斗机
        elif len(data[time_step]) == 6:  # 如果数据长度为6（1个飞行器，6个状态参数）
            show_tacview(display, sim_time=time_step / 12, state=data[time_step][:6], my_id='3000001', name='F16', color='Blue')  # 显示F16战斗机
        else:  # 其他情况
             raise ValueError("the length of data unit error")  # 抛出值错误，提示数据单元长度错误
    display.close()  # 关闭显示连接


if __name__ == '__main__':  # 主程序入口
    import argparse  # 导入argparse模块，用于命令行参数解析
    parser = argparse.ArgumentParser()  # 创建参数解析器
    parser.add_argument('--path', default='trajectory_data.npy')  # 添加路径参数，默认值为'trajectory_data.npy'
    args = parser.parse_args()  # 解析命令行参数
    data = np.load(args.path)  # 加载轨迹数据
    data_replay(data)  # 回放数据
