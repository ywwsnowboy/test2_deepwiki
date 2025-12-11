"""
# @Author: ywwsnowboy@outlook.com
# @Date: 2025-10-20 18:51:49
# @LastEditors: ywwsnowboy@outlook.com
# @LastEditTime: 2025-10-21 11:30:37
# @FilePath: /CloseAirCombat/runner/tacview.py
# @Description: 
# @Input: 
# @Output: 
# @
# @Copyright (c) 2025 by ywwsnowboy@outlook.com, All Rights Reserved. 
"""
import socket  # 导入socket模块，用于网络通信
import logging  # 导入logging模块，用于记录日志
import time  # 导入time模块，用于时间相关操作

class Tacview(object):  # 定义Tacview类，用于与Tacview软件进行实时遥测通信
    def __init__(self, host=None, port=12345, connection_timeout=30):  # 初始化方法，建立与Tacview的连接
        """
        初始化Tacview连接器
        :param host: 主机IP地址，如果为None则自动获取本机IP
        :param port: 端口号，默认为12345
        :param connection_timeout: 连接超时时间（秒），默认30秒
        """
        if host is None:
            host = socket.gethostbyname(socket.gethostname())  # 自动获取本机IP地址
        self.host = host
        self.port = port
        self.connection_timeout = connection_timeout
        self.client_socket = None
        self.address = None

        # Create a socket and store it as an instance variable  # 创建socket并将其存储为实例变量
        self.server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)  # 创建TCP socket对象

        # Allow reusing the address/port  # 允许地址/端口重用
        self.server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)  # 设置socket选项，允许地址重用

        # Try to bind port  # 尝试绑定端口
        while True:
            try:
                self.server_socket.bind((self.host, self.port))
                print(f"Server listening on {self.host}:{self.port}")
                break
            except OSError:
                self.port += 1
                if self.port > 12360:  # 避免无限循环
                    raise RuntimeError("Cannot find available port for Tacview")

        # Start listening  # 开始监听连接
        self.server_socket.listen(5)  # 设置监听队列最大为5
        # Output more prominent message  # 输出更醒目的提示信息
        print("\n" + "*" * 50)  # 打印分隔线
        print("! IMPORTANT: Please open Tacview Advanced, click Record -> Real-time Telemetry, and input the IP address and port !")  # 提示用户在Tacview中进行设置
        print("*" * 50 + "\n")  # 打印分隔线

        # Set socket timeout for accept  # 为accept设置socket超时
        self.server_socket.settimeout(1.0)  # 1秒检查间隔

        # Wait for client connection with timeout  # 带超时等待客户端连接
        start_time = time.time()
        while True:
            try:
                self.client_socket, self.address = self.server_socket.accept()  # 接受客户端连接
                print(f"Accepted connection from {self.address}")
                break
            except socket.timeout:
                # Check if timeout  # 检查是否超时
                if time.time() - start_time > self.connection_timeout:
                    print(f"Connection timeout after {self.connection_timeout} seconds")
                    self.client_socket = None
                    self.address = None
                    break
                # Continue waiting  # 继续等待
                continue
            except Exception as e:
                print(f"Error accepting connection: {e}")
                self.client_socket = None
                self.address = None
                break

        if self.client_socket:
            # Construct and send handshake data  # 构造并发送握手数据
            handshake_data = "XtraLib.Stream.0\nTacview.RealTimeTelemetry.0\nHostUsername\n\x00"
            try:
                self.client_socket.send(handshake_data.encode())

                # Receive data from the client  # 接收客户端数据
                data = self.client_socket.recv(1024)
                print(f"Received data from {self.address}: {data.decode()}")
                print("Connection established")

                # Send header data to the client  # 发送头部数据给客户端
                data_to_send = ("FileType=text/acmi/tacview\nFileVersion=2.1\n"
                                "0,ReferenceTime=2020-04-01T00:00:00Z\n#0.00\n")
                self.client_socket.send(data_to_send.encode())
            except Exception as e:
                print(f"Error during handshake: {e}")
                self.close_connection()

    def find_available_port(self, host, start_port):  # 查找可用端口的方法
        """
        Try to find an available port starting from start_port.  # 尝试从start_port开始查找可用端口
        If the port is in use, try the next one.  # 如果端口被占用，则尝试下一个端口
        """  # 
        port = start_port  # 初始化端口号为起始端口
        while True:  # 无限循环直到找到可用端口
            try:
                # Try to bind the server socket to the given host and port  # 尝试将服务器socket绑定到指定主机和端口
                with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as temp_socket:  # 创建临时TCP socket
                    temp_socket.bind((host, port))  # 绑定主机地址和端口
                    return port  # Return the first available port  # 返回第一个可用的端口
            except OSError:
                # Port is occupied, try the next one  # 端口被占用，尝试下一个端口
                print(f"Port {port} is in use. Trying next port...")  # 打印端口被占用信息
                port += 1  # 端口号递增
                
    def send_data_to_client(self, data):  # 发送数据给客户端的方法
        """Send data to the connected client"""  # 方法说明：发送数据到已连接的客户端
        if self.client_socket is None:
            logging.warning("No client socket available, skipping data send")
            return False
        
        try:
            self.client_socket.send(data.encode())  # 将数据编码后发送给客户端
            return True
        except socket.error as e:
            logging.error(f"Socket error when sending data: {e}")
            self.close_connection()
            return False
        except Exception as e:
            logging.error(f"Error sending data to client: {e}")
            return False

    def close_connection(self):  # 关闭连接的方法
        """Close client connection"""  # 方法说明：关闭客户端连接
        try:
            if self.client_socket:  # 如果客户端socket存在
                self.client_socket.close()  # 关闭客户端socket
                self.client_socket = None  # 重置客户端socket引用
                print("Client connection closed")
        except Exception as e:  # 捕获异常
            logging.error(f"Error closing client connection: {e}")  # 记录错误信息
    
    def __del__(self):  # 析构方法，确保对象被删除时关闭socket连接
        """Destructor: Ensure sockets are closed when the object is deleted."""  # 
        try:
            self.close_connection()  # 关闭客户端连接
            if self.server_socket:  # 如果服务器socket存在
                self.server_socket.close()  # 关闭服务器socket
                print("Server socket closed")
        except Exception as e:  # 捕获异常
            logging.error(f"Error during cleanup: {e}")  # 打印清理过程中出现的错误