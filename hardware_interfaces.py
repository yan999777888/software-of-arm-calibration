# hardware_interfaces.py
# coding=utf-8
import cv2
import numpy as np
import time
import random
from abc import ABC, abstractmethod
import socket
import struct
import socket

# 尝试导入 realsense 库，防止未安装时软件直接崩溃
try:
    import pyrealsense2 as rs
    RS_AVAILABLE = True
except ImportError:
    RS_AVAILABLE = False

# ==========================================
# 1. 相机抽象基类
# ==========================================
class BaseCamera(ABC):
    @abstractmethod
    def connect(self) -> bool:
        """连接相机，返回是否成功"""
        pass

    @abstractmethod
    def disconnect(self):
        """断开相机连接"""
        pass

    @abstractmethod
    def get_frame(self):
        """获取一帧图像，返回 numpy array (BGR格式)"""
        pass

# --- 具体实现：普通 USB 摄像头 ---
class USBCamera(BaseCamera):
    def __init__(self, camera_id=0):
        self.camera_id = camera_id
        self.cap = None

    def connect(self) -> bool:
        self.cap = cv2.VideoCapture(self.camera_id)
        # 尝试设置分辨率
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        return self.cap.isOpened()

    def disconnect(self):
        if self.cap is not None:
            self.cap.release()

    def get_frame(self):
        if self.cap is not None and self.cap.isOpened():
            ret, frame = self.cap.read()
            if ret:
                return frame
        return None

# ==========================================
# 具体实现：RealSense 深度相机 (支持 D405 / D435 等)
# ==========================================
class RealSenseCamera(BaseCamera):
    def __init__(self, width=1280, height=720, fps=30):
        self.width = width
        self.height = height
        self.fps = fps
        self.pipeline = None
        self.config = None

    def connect(self) -> bool:
        if not RS_AVAILABLE:
            print("未安装 pyrealsense2，请运行: pip install pyrealsense2")
            return False

        try:
            # 配置 RealSense 管道
            self.pipeline = rs.pipeline()
            self.config = rs.config()

            # 对于手眼标定，我们主要需要高质量的彩色图像 (RGB)
            # D405 的彩色和深度是同一个 ISP 出来的，这里获取 BGR8 格式刚好适配 OpenCV
            self.config.enable_stream(rs.stream.color, self.width, self.height, rs.format.bgr8, self.fps)

            # 启动数据流
            self.pipeline.start(self.config)

            # 丢弃前几帧（让相机的自动曝光稳定下来）
            for _ in range(10):
                self.pipeline.wait_for_frames()

            return True
        except Exception as e:
            print(f"RealSense 连接失败: {str(e)}")
            self.pipeline = None
            return False

    def disconnect(self):
        if self.pipeline is not None:
            self.pipeline.stop()
            self.pipeline = None

    def get_frame(self):
        if self.pipeline is None:
            return None

        try:
            # 等待一帧数据，超时时间默认为 5000ms
            frames = self.pipeline.wait_for_frames()
            color_frame = frames.get_color_frame()

            if not color_frame:
                return None

            # 将 RealSense 帧转换为 numpy 数组 (此时已经是 BGR 格式，可以直接给 cv2 用)
            color_image = np.asanyarray(color_frame.get_data())
            return color_image

        except Exception as e:
            print(f"获取 RealSense 图像失败: {str(e)}")
            return None

        # 尝试导入 ZED SDK
try:
    import pyzed.sl as sl
    ZED_AVAILABLE = True
except ImportError:
    ZED_AVAILABLE = False

# ==========================================
# 具体实现：ZED 深度相机
# ==========================================
class ZEDCamera(BaseCamera):
    def __init__(self):
        self.zed = None
        self.mat = None

    def connect(self) -> bool:
        if not ZED_AVAILABLE:
            print("未安装 pyzed，请确认 ZED SDK 及 Python API 已正确安装")
            return False

        self.zed = sl.Camera()
        init_params = sl.InitParameters()
        init_params.camera_resolution = sl.RESOLUTION.HD720 # 720P 分辨率
        init_params.camera_fps = 30
        init_params.depth_mode = sl.DEPTH_MODE.NONE # 手眼标定只需要 RGB 图像，关闭深度可降低性能消耗

        err = self.zed.open(init_params)
        if err != sl.ERROR_CODE.SUCCESS:
            print(f"ZED 相机打开失败: {repr(err)}")
            return False

        self.mat = sl.Mat()
        return True

    def disconnect(self):
        if self.zed is not None:
            self.zed.close()
            self.zed = None

    def get_frame(self):
        if self.zed is not None:
            err = self.zed.grab()
            if err == sl.ERROR_CODE.SUCCESS:
                # 获取左目图像
                self.zed.retrieve_image(self.mat, sl.VIEW.LEFT)
                # ZED 返回的是 BGRA 格式的 numpy 数组，去掉 Alpha 通道转为 BGR
                img_bgra = self.mat.get_data()
                img_bgr = cv2.cvtColor(img_bgra, cv2.COLOR_BGRA2BGR)
                return img_bgr
        return None


# ==========================================
# 2. 机械臂抽象基类
# ==========================================
class BaseRobot(ABC):
    @abstractmethod
    def connect(self, ip: str = "") -> bool:
        """连接机械臂"""
        pass

    @abstractmethod
    def disconnect(self):
        """断开连接"""
        pass

    @abstractmethod
    def get_current_pose(self) -> list:
        """获取当前位姿，必须返回固定格式: [x, y, z, rx, ry, rz]"""
        pass

    @abstractmethod
    def move_to_pose(self, pose: list) -> bool:
        """【新增】控制机械臂移动到指定位姿 [x, y, z, rx, ry, rz]"""
        pass

# --- 具体实现：虚拟机械臂 (用于无实物测试) ---
class DummyRobot(BaseRobot):
    def __init__(self):
        self.connected = False

    def connect(self, ip: str = "") -> bool:
        self.connected = True
        return True

    def disconnect(self):
        self.connected = False

    def get_current_pose(self) -> list:
        if not self.connected:
            return [0, 0, 0, 0, 0, 0]
        # 模拟生成一个看起来很真实的坐标 (毫米和弧度)
        return [
            round(random.uniform(200, 400), 3),
            round(random.uniform(-100, 100), 3),
            round(random.uniform(300, 500), 3),
            round(random.uniform(-3.14, 3.14), 3),
            round(random.uniform(-0.5, 0.5), 3),
            round(random.uniform(-3.14, 3.14), 3)
        ]

    def move_to_pose(self, pose: list) -> bool:
            """虚拟机械臂瞬间移动"""
            import time
            time.sleep(1.5) # 假装移动花了1.5秒
            return True
# # ==========================================
# # 具体实现：Rokae 机械臂 (通过 TCP Socket 中转)
# # ==========================================
# class RokaeRobot(BaseRobot):
#     def __init__(self):
#         self.client_socket = None
#         self.ip = ""
#         self.port = 8888 # 你可以自定义的端口

#     def connect(self, ip: str = "192.168.2.160") -> bool:
#         self.ip = ip
#         try:
#             self.client_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
#             self.client_socket.settimeout(3.0) # 3秒超时

#             # 注意：这里的 IP 应该是你运行 C++ 中转代码的那台 Ubuntu 电脑的 IP
#             # 如果中转程序直接跑在控制器里，就是机械臂的 IP
#             self.client_socket.connect((self.ip, self.port))
#             return True
#         except Exception as e:
#             print(f"机械臂 Socket 连接失败: {e}")
#             self.client_socket = None
#             return False

#     def disconnect(self):
#         if self.client_socket:
#             self.client_socket.close()
#             self.client_socket = None

#     def get_current_pose(self) -> list:
#         if not self.client_socket:
#             return [0, 0, 0, 0, 0, 0]

#         try:
#             # 发送获取坐标的请求指令 (例如发送字符串 "GET_POSE")
#             self.client_socket.sendall(b"GET_POSE")

#             # 接收返回的数据 (假设返回 6 个 float 浮点数，总共 24 字节)
#             # 或者如果是以逗号分隔的字符串，比如 "0.522,-0.113,0.484,-1.57,-0.05,-1.50"
#             data = self.client_socket.recv(1024).decode('utf-8')

#             if data:
#                 # 解析字符串为 float 列表
#                 pose = [float(x) for x in data.split(',')]
#                 if len(pose) == 6:
#                     return pose

#         except Exception as e:
#             print(f"获取机械臂位姿失败: {e}")

#         return [0, 0, 0, 0, 0, 0]



# ==========================================
# 具体实现：通用 TCP 机械臂接口 (适用于 Rokae, UR, Aubo 等一切支持 Socket 的设备)
# ==========================================
class UniversalTcpRobot(BaseRobot):
    def __init__(self, ip="127.0.0.1", port=8888):
        self.client_socket = None
        self.ip = ip
        self.port = port

    def connect(self, ip: str = "") -> bool:
        # 如果 connect 传入了新 IP，就覆盖初始化的 IP
        if ip:
            self.ip = ip

        try:
            self.client_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self.client_socket.settimeout(3.0) # 3秒超时防止界面卡死

            print(f"正在连接机械臂 TCP 服务 -> {self.ip}:{self.port} ...")
            self.client_socket.connect((self.ip, self.port))
            return True
        except Exception as e:
            print(f"机械臂 Socket 连接失败: {e}")
            self.client_socket = None
            return False

    def disconnect(self):
        if self.client_socket:
            self.client_socket.close()
            self.client_socket = None

    def get_current_pose(self) -> list:
        if not self.client_socket:
            return [0, 0, 0, 0, 0, 0]

        try:
            # 发送指令请求坐标
            self.client_socket.sendall(b"GET_POSE")

            # 接收返回的数据
            data = self.client_socket.recv(1024).decode('utf-8').strip()

            if data:
                # 解析字符串 "x,y,z,rx,ry,rz" 为 float 列表
                pose = [float(x) for x in data.split(',')]
                if len(pose) == 6:
                    return pose

        except Exception as e:
            print(f"获取机械臂位姿失败: {e}")
            return [0, 0, 0, 0, 0, 0]

    def move_to_pose(self, pose: list) -> bool:
        if not self.client_socket:
            return False

        try:
            # 将位姿打包成字符串，例如: "MOVE,250.0,-100.5,300.0,3.14,-0.5,1.57"
            pose_str = ",".join([f"{p:.3f}" for p in pose])
            cmd = f"MOVE,{pose_str}"

            # 发送移动指令
            self.client_socket.sendall(cmd.encode('utf-8'))

            # 阻塞等待底层 C++/ROS 返回 "REACHED" 或 "DONE" 信号
            # 这里设置一个较长的超时时间，因为机械臂移动需要几秒钟
            self.client_socket.settimeout(15.0)
            response = self.client_socket.recv(1024).decode('utf-8').strip()
            self.client_socket.settimeout(3.0) # 恢复正常超时

            if response == "REACHED" or response == "DONE":
                return True
            else:
                print(f"机械臂移动异常返回: {response}")
                return False

        except Exception as e:
            print(f"控制机械臂移动失败: {e}")
            self.client_socket.settimeout(3.0)
            return False


