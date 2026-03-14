# This Python file uses the following encoding: utf-8
import sys
import os
import numpy as np
from datetime import datetime
from PySide6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout,
                               QHBoxLayout, QGridLayout, QGroupBox, QRadioButton,
                               QPushButton, QLabel, QComboBox, QSpinBox,
                               QDoubleSpinBox, QTextEdit, QTabWidget, QTableWidget,
                               QTableWidgetItem, QFileDialog, QMessageBox,
                               QProgressBar, QSplitter, QLineEdit, QButtonGroup)
from PySide6.QtCore import Qt, Slot, QThread, Signal
from PySide6.QtGui import QFont,QIcon
from PySide6 import QtGui
from hardware_interfaces import USBCamera, ZEDCamera, DummyRobot, UniversalTcpRobot, RealSenseCamera
import cv2
import resources_rc
import time

# 检查OpenCV是否可用
try:
    import cv2
    CV2_AVAILABLE = True
except ImportError:
    CV2_AVAILABLE = False

# 导入标定算法
from calibration_eye_in_hand import poses_save_csv as poses_save_in_hand, compute_T as compute_in_hand
from calibration_eye_to_hand import poses_save_csv as poses_save_to_hand, compute_T as compute_to_hand

try:
    from ctypes import windll  # 仅在Windows上存在.
    myappid = 'mycompany.myproduct.subproduct.version'
    windll.shell32.SetCurrentProcessExplicitAppUserModelID(myappid)
except ImportError:
    pass                 #在任务栏上显示图标



class CalibrationThread(QThread):
    """标定线程"""
    progress = Signal(int)
    status = Signal(str)
    finished = Signal(dict)
    error = Signal(str)
    # 【新增】：定义一个信号，用来传输 numpy 图像矩阵、当前第几张、是否成功
    image_processed = Signal(np.ndarray,int,bool)

    def __init__(self, calibration_params):
        super().__init__()
        self.params = calibration_params

    def run(self):
        try:
            if not CV2_AVAILABLE:
                self.error.emit("OpenCV未安装，请运行: pip install opencv-python")
                return

            self.status.emit("正在准备标定数据...")
            self.progress.emit(10)

            # 根据标定类型处理数据
            if self.params['calib_type'] == 'eye_in_hand':
                self.status.emit("正在处理机器人末端位姿数据...")
                poses_save_in_hand(self.params['robot_pose_file'])
                calib_func = compute_in_hand
                calib_type_str = "眼在手"
            else:
                self.status.emit("正在处理机器人工具位姿数据...")
                poses_save_to_hand(self.params['robot_pose_file'])
                calib_func = compute_to_hand
                calib_type_str = "眼在外"

            self.progress.emit(30)

            # 执行标定
            method_names = ["Tsai", "Park", "HORAUD"]
            method_name = method_names[self.params['method']] if self.params['method'] < 3 else "Tsai"
            self.status.emit(f"正在执行{method_name}标定...")
            self.progress.emit(50)

            # 【新增】：定义一个回调函数，接收底层传来的图片并发给 UI
            def progress_callback(img, img_index, success):
                self.image_processed.emit(img, img_index, success)
                # 稍微暂停一下，让人眼能看清画面的闪过（1秒）
                import time
                time.sleep(1)

            # 调用标定函数
            # 调用标定函数，把 method 参数传进去！把 callback 传进去
            rotation_matrix, translation_vector = calib_func(
                images_path=self.params['image_path'],
                corner_point_long=self.params['corner_long'],
                corner_point_short=self.params['corner_short'],
                corner_point_size=self.params['corner_size'],
                method=self.params['method'],  # <--- 新增这行
                callback=progress_callback    # <--- 传入回调函数
                )

            self.progress.emit(80)

            # 计算误差
            self.status.emit("正在计算标定误差...")

            trace = np.trace(rotation_matrix)
            trace = np.clip(trace, -1, 3)
            angle_error = np.arccos((trace - 1) / 2) * 180 / np.pi
            det_error = abs(1 - np.linalg.det(rotation_matrix))

            self.progress.emit(90)

            # 转换为四元数
            from scipy.spatial.transform import Rotation as pyR
            rotation = pyR.from_matrix(rotation_matrix)
            quaternion = rotation.as_quat()  # [x, y, z, w]
            qx, qy, qz, qw = quaternion

            result = {
                'calib_type': calib_type_str,
                'method': method_name,
                'rotation_matrix': rotation_matrix,
                'translation_vector': translation_vector,
                'quaternion': [qw, qx, qy, qz],
                'position': translation_vector.flatten(),
                'rotation_error': angle_error,
                'translation_error': det_error,
                'image_count': self.params.get('image_count', 0)
            }

            self.progress.emit(100)
            self.status.emit("标定完成!")
            self.finished.emit(result)

        except Exception as e:
            self.error.emit(str(e))
            import traceback
            traceback.print_exc()

class CameraStreamThread(QThread):
    """实时视频流线程"""
    frame_ready = Signal(np.ndarray)

    def __init__(self, camera_instance):
        super().__init__()
        self.camera = camera_instance
        self.running = True

    def run(self):
        while self.running:
            frame = self.camera.get_frame()
            if frame is not None:
                self.frame_ready.emit(frame)
            self.msleep(30)  # 大约 30fps

    def stop(self):
        self.running = False
        self.wait()

class AutoCalibrationThread(QThread):
    """全自动标定采集线程"""
    # 信号：当前进度(int), 状态日志(str), 拍到的图片名和位姿(list)
    progress = Signal(int, int) # (当前第几个, 总共几个)
    log_msg = Signal(str)
    point_captured = Signal(str, list)
    finished = Signal(bool)

    def __init__(self, robot, camera, trajectory_poses, save_dir):
        super().__init__()
        self.robot = robot
        self.camera = camera
        self.trajectory_poses = trajectory_poses # 这是一个包含多个位姿的列表
        self.save_dir = save_dir
        self.running = True

    def run(self):
        self.log_msg.emit("🤖 全自动采集开始...")
        total_points = len(self.trajectory_poses)

        for idx, target_pose in enumerate(self.trajectory_poses):
            if not self.running:
                self.log_msg.emit("🛑 自动化已手动终止")
                break

            self.log_msg.emit(f"正在移动到目标点 {idx+1}/{total_points} ...")

            # 1. 指令机械臂移动，并阻塞等待它到位
            success = self.robot.move_to_pose(target_pose)
            if not success:
                self.log_msg.emit(f"❌ 移动到点 {idx+1} 失败，可能发生碰撞或奇异！")
                self.running = False
                break

            # 2. 机械臂到位后，等待 0.5 秒让机械臂彻底稳定（防抖）
            time.sleep(0.5)

            # 3. 抓取图像并获取实际精确位姿
            frame = self.camera.get_frame()
            actual_pose = self.robot.get_current_pose()

            if frame is not None:
                # 4. 保存数据
                img_name = f"auto_{idx}.jpg"
                img_path = os.path.join(self.save_dir, img_name)
                cv2.imwrite(img_path, frame)

                pose_path = os.path.join(self.save_dir, 'poses.txt')
                with open(pose_path, 'a') as f:
                    pose_str = ", ".join([str(p) for p in actual_pose])
                    f.write(pose_str + "\n")

                # 发送信号让 UI 更新表格
                self.point_captured.emit(img_name, actual_pose)
                self.log_msg.emit(f"✅ 点 {idx+1} 采集成功！")
            else:
                self.log_msg.emit(f"⚠️ 点 {idx+1} 获取图像失败！")

            self.progress.emit(idx + 1, total_points)

        self.log_msg.emit("🎉 全自动采集结束！")
        self.finished.emit(True)

    def stop(self):
        self.running = False




class CalibrationUI(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("机械臂手眼标定系统 - 支持眼在手/眼在外")
        self.setWindowIcon(QIcon(":/armcali.ico"))
        self.setMinimumSize(1300, 850)
        # --- 新增硬件相关的成员变量 ---
        self.current_camera = None
        self.current_robot = None
        self.video_thread = None
        self.captured_count = 0        # 已采集的图片数量
        self.save_dir = "./calib_data" # 默认保存路径
        self.current_frame = None      # 暂存当前帧
        # -----------------------------


        # 检查OpenCV
        if not CV2_AVAILABLE:
            QMessageBox.warning(self, "警告",
                "OpenCV未安装，请运行以下命令安装:\n"
                "F:\\apple\\caliapp\\arm\\.qtcreator\\Python_3_8_10venv\\Scripts\\pip install opencv-python")

        self.setStyleSheet("""
            QMainWindow { background-color: #f5f5f5; }
            QGroupBox {
                font-weight: bold;
                border: 2px solid #cccccc;
                border-radius: 5px;
                margin-top: 1ex;
                padding-top: 10px;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 5px 0 5px;
            }
            QPushButton {
                background-color: #4CAF50;
                color: white;
                border: none;
                padding: 8px 16px;
                border-radius: 4px;
                font-weight: bold;
            }
            QPushButton:hover { background-color: #45a049; }
            QPushButton:disabled { background-color: #cccccc; }
            QPushButton#stopButton { background-color: #f44336; }
            QPushButton#stopButton:hover { background-color: #da190b; }
            QPushButton#browseBtn { background-color: #2196F3; }
            QPushButton#browseBtn:hover { background-color: #1976D2; }
            QTextEdit, QPlainTextEdit {
                border: 1px solid #cccccc;
                border-radius: 4px;
                font-family: Consolas, monospace;
                background-color: white;
            }
            QProgressBar {
                border: 1px solid #cccccc;
                border-radius: 3px;
                text-align: center;
            }
            QProgressBar::chunk {
                background-color: #4CAF50;
                border-radius: 3px;
            }
        """)

        self.init_ui()
        self.calibration_thread = None

    def init_ui(self):
        # 1. 创建顶层的主标签页
        self.main_tabs = QTabWidget()
        self.main_tabs.setStyleSheet("""
            QTabBar::tab {
                font-size: 14px;
                font-weight: bold;
                padding: 10px 20px;
            }
        """)
        self.setCentralWidget(self.main_tabs)

        # 2. 创建第一个页面：数据采集
        self.collection_tab = QWidget()
        self.create_collection_tab(self.collection_tab)
        self.main_tabs.addTab(self.collection_tab, "步骤一：在线数据采集")

        # 3. 创建第二个页面：标定计算 (你现有的界面)
        self.computation_tab = QWidget()
        self.create_computation_tab(self.computation_tab)
        self.main_tabs.addTab(self.computation_tab, "步骤二：标定计算")

    def create_computation_tab(self, parent_widget):
        """这就是你原来的 init_ui 里的代码，只是把 central_widget 换成了 parent_widget"""
        main_layout = QHBoxLayout(parent_widget)
        main_layout.setContentsMargins(10, 10, 10, 10)

        splitter = QSplitter(Qt.Horizontal)
        main_layout.addWidget(splitter)

        # === 左侧面板 (原来的代码) ===
        left_widget = QWidget()
        left_layout = QVBoxLayout(left_widget)
        left_layout.setSpacing(10)

        self.create_calib_type_group(left_layout)
        self.create_method_group(left_layout)
        self.create_board_params_group(left_layout)
        self.create_data_path_group(left_layout)
        self.create_control_buttons(left_layout)
        left_layout.addStretch()

        # === 右侧面板 (原来的代码) ===
        right_widget = QWidget()
        right_layout = QVBoxLayout(right_widget)
        right_layout.setSpacing(10)

        self.create_status_group(right_layout)
        self.create_results_tabs(right_layout) # 记得这里面已经加了图像预览Tab
        self.create_progress_bar(right_layout)

        splitter.addWidget(left_widget)
        splitter.addWidget(right_widget)
        splitter.setSizes([500, 800])

    def create_collection_tab(self, parent_widget):
        """【全新新增】数据采集页面的 UI"""
        main_layout = QHBoxLayout(parent_widget)

        splitter = QSplitter(Qt.Horizontal)
        main_layout.addWidget(splitter)

        # ================= 左侧：硬件控制与采集按钮 =================
        left_widget = QWidget()
        left_layout = QVBoxLayout(left_widget)

        # 1. 硬件连接设置
        hw_group = QGroupBox("1. 硬件连接 (待接入)")
        hw_layout = QGridLayout()

        hw_layout.addWidget(QLabel("选择相机:"), 0, 0)
        self.camera_combo = QComboBox()
        self.camera_combo.addItems(["USB 摄像头 (默认)", "ZED 深度相机", "RealSense"])
        hw_layout.addWidget(self.camera_combo, 0, 1)

        # 【新增】：USB 相机 ID 选择框
        hw_layout.addWidget(QLabel("USB 索引号:"), 0, 2)
        self.camera_id_spin = QSpinBox()
        self.camera_id_spin.setRange(0, 5) # 通常普通电脑插的摄像头不会超过5个
        self.camera_id_spin.setValue(0)    # 默认选 0 号
        self.camera_id_spin.setToolTip("笔记本自带摄像头通常为 0，外接 USB 摄像头通常为 1 或 2")
        hw_layout.addWidget(self.camera_id_spin, 0, 3)

        # 联动控制：如果选的不是 USB 摄像头，就把索引框变灰（禁用）
        self.camera_combo.currentTextChanged.connect(
            lambda text: self.camera_id_spin.setEnabled("USB" in text)
        )

        hw_layout.addWidget(QLabel("选择机械臂:"), 1, 0)
        self.robot_combo = QComboBox()
        self.robot_combo.addItems(["通用TCP机械臂（推荐）", "虚拟机械臂测试"])
        hw_layout.addWidget(self.robot_combo, 1, 1, 1, 3)

        #IP与端口设置
        hw_layout.addWidget(QLabel("机械臂 IP:"), 2, 0)
        self.robot_ip_edit = QLineEdit("192.168.2.160") # 默认填你之前的 IP
        hw_layout.addWidget(self.robot_ip_edit, 2, 1)

        hw_layout.addWidget(QLabel("TCP 端口:"), 2, 2)
        self.robot_port_spin = QSpinBox()
        self.robot_port_spin.setRange(1000, 65535)
        self.robot_port_spin.setValue(8888) # 默认端口
        hw_layout.addWidget(self.robot_port_spin, 2, 3)

                # 联动控制：如果选了虚拟机械臂，就把 IP 和端口框禁用
        self.robot_combo.currentTextChanged.connect(
             lambda text: (self.robot_ip_edit.setEnabled("TCP" in text),
                           self.robot_port_spin.setEnabled("TCP" in text))
                )

        # --- 第 3 行：连接按钮 ---
        self.connect_hw_btn = QPushButton("连接设备")
        self.connect_hw_btn.setMinimumHeight(35)
        # 让按钮横跨 4 列 (row=3, col=0, rowSpan=1, colSpan=4)
        hw_layout.addWidget(self.connect_hw_btn, 3, 0, 1, 4)

        hw_group.setLayout(hw_layout)
        left_layout.addWidget(hw_group)

        # 2. 实时位姿显示
        pose_group = QGroupBox("2. 机械臂实时位姿")
        pose_layout = QGridLayout()
        labels = ["X (mm):", "Y (mm):", "Z (mm):", "Rx (rad):", "Ry (rad):", "Rz (rad):"]
        self.pose_inputs = []
        for i, label_text in enumerate(labels):
            pose_layout.addWidget(QLabel(label_text), i//2, (i%2)*2)
            line_edit = QLineEdit("0.000")
            line_edit.setReadOnly(True) # 目前是只读的，等接了真实机械臂再实时刷新
            self.pose_inputs.append(line_edit)
            pose_layout.addWidget(line_edit, i//2, (i%2)*2 + 1)

        pose_group.setLayout(pose_layout)
        left_layout.addWidget(pose_group)

        # 3. 数据采集控制
        action_group = QGroupBox("3. 采集控制")
        action_layout = QVBoxLayout()
        action_layout.setContentsMargins(10, 10, 10, 10)
        action_layout.setSpacing(5)

        self.capture_btn = QPushButton("采集当前点 (存图 + 记坐标)")
        self.capture_btn.setMinimumHeight(50)
        self.capture_btn.setStyleSheet("background-color: #FF9800; font-size: 14px;")
        self.capture_btn.clicked.connect(self.mock_capture_point)

        self.auto_capture_btn = QPushButton("全自动标定 (规划轨迹并采集)")
        #self.auto_capture_btn.setEnabled(True) # 先禁用，以后做
        self.auto_capture_btn.setMinimumHeight(50)
        self.auto_capture_btn.clicked.connect(self.start_auto_calibration) # <--- 【绑定】


        self.type_desc_label = QLabel("全自动标动时，需先将初始位置移至空旷处，并将标定板清楚的在相机中展现")
        self.type_desc_label.setStyleSheet("color: #666; font-style: italic; font-size: 10px; padding: 2px 0px;")
        self.type_desc_label.setWordWrap(True) #允许英行,防止文字过长
        self.type_desc_label.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)

        action_layout.addWidget(self.capture_btn,0)
        action_layout.addWidget(self.auto_capture_btn,0)
        action_layout.addWidget(self.type_desc_label,0)
        action_group.setLayout(action_layout)
        left_layout.addWidget(action_group)

        left_layout.addStretch()

        # ================= 右侧：画面预览与数据列表 =================
        right_widget = QWidget()
        right_layout = QVBoxLayout(right_widget)

        # 摄像头画面区
        self.live_camera_label = QLabel("摄像头实时画面\n(等待连接硬件...)")
        self.live_camera_label.setAlignment(Qt.AlignCenter)
        self.live_camera_label.setStyleSheet("background-color: #222; color: #aaa; font-size: 20px; border: 2px dashed #666;")
        self.live_camera_label.setMinimumSize(640, 480)
        right_layout.addWidget(self.live_camera_label, stretch=3)

        # 采集数据记录表
        self.data_table = QTableWidget(0, 7)
        self.data_table.setHorizontalHeaderLabels(["序号", "X", "Y", "Z", "Rx", "Ry", "Rz"])
        self.data_table.horizontalHeader().setStretchLastSection(True)
        right_layout.addWidget(self.data_table, stretch=1)

        splitter.addWidget(left_widget)
        splitter.addWidget(right_widget)
        splitter.setSizes([400, 900])

    @Slot()
    def start_auto_calibration(self):#自动化标定
        if not self.current_robot or not self.current_camera:
            QMessageBox.warning(self, "警告", "请先连接硬件！")
            return

        # 弹窗二次确认安全
        reply = QMessageBox.question(
            self, '安全确认',
            "警告：机械臂即将开始全自动大范围运动！\n"
            "请确保当前机械臂正面对着标定板，且周围无障碍物。\n\n"
            "要开始全自动标定吗？",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No
        )
        if reply == QMessageBox.No:
            return

        # 1. 获取当前位姿作为“基准中心点”
        center_pose = self.current_robot.get_current_pose()

        # 2. 自动生成标定轨迹 (在中心点附近微调)
        # 工业标定通常需要: 中心 1 张, 上下左右 4 张, 各种姿态倾斜 10 张
        generated_trajectory = []
        generated_trajectory.append(center_pose) # 第1个点: 正中心

        x, y, z, rx, ry, rz = center_pose
        offset_d = [50.0,100]  # 平移偏移量 50mm
        offset_r = [0.2,0.3]   # 旋转偏移量 0.2弧度 (约11度)

###################################################################################################################
        # 简单的周边采样示例 (根据你的实际坐标系，Z可能是前后也可能是上下)
        # 你可以根据 Rokae 机械臂的实际安全范围调整这些偏差值
        offsets = [
            [offset_d[0], 0, 0, 0, offset_r[0], 0],   # X+ 且微转
            [-offset_d[0], 0, 0, 0, -offset_r[0], 0], # X-
            [0, offset_d[0], 0, -offset_r[0], 0, 0],  # Y+
            [0, -offset_d[0], 0, offset_r[0], 0, 0],  # Y-
            [0, 0, offset_d[0], 0, 0, offset_r[0]],   # Z+ 且绕Z转
            [offset_d[0], offset_d[0], 0, -offset_r[0], offset_r[0], 0], # 右上
            [-offset_d[0], -offset_d[0], 0, offset_r[0], -offset_r[0], 0], # 左下
        ]
#可以在这里面补充一下偏移点
        for off in offsets:
            new_pose = [
                x + off[0], y + off[1], z + off[2],
                rx + off[3], ry + off[4], rz + off[5]
            ]
            generated_trajectory.append(new_pose)

        # 3. 禁用界面按钮，防止乱点
        self.auto_capture_btn.setEnabled(False)
        self.capture_btn.setEnabled(False)

        # 4. 启动自动化线程
        self.auto_thread = AutoCalibrationThread(
            self.current_robot,
            self.current_camera,
            generated_trajectory,
            self.save_dir
        )

        # 绑定信号
        self.auto_thread.log_msg.connect(lambda msg: self.live_camera_label.setText(f"🎥 {msg}"))
        self.auto_thread.point_captured.connect(self.on_auto_point_captured)
        self.auto_thread.finished.connect(self.on_auto_finished)

        self.auto_thread.start()

    @Slot(str, list)
    def on_auto_point_captured(self, img_name, pose):
        """处理自动化线程传回来的单点数据"""
        self.captured_count += 1

        # 更新表格
        row_idx = self.data_table.rowCount()
        self.data_table.insertRow(row_idx)
        self.data_table.setItem(row_idx, 0, QTableWidgetItem(img_name))
        for i in range(6):
            self.data_table.setItem(row_idx, i+1, QTableWidgetItem(str(pose[i])))
        self.data_table.scrollToBottom()

        # 更新文本框
        for i in range(6):
            self.pose_inputs[i].setText(str(pose[i]))

    @Slot(bool)
    def on_auto_finished(self, success):
        """自动化执行结束后的处理"""
        self.auto_capture_btn.setEnabled(True)
        self.capture_btn.setEnabled(True)
        QMessageBox.information(self, "完成", f"全自动采集完毕！共采集 {self.captured_count} 个点。")

        # 自动填入步骤二的路径
        self.image_path_edit.setText(os.path.abspath(self.save_dir))
        self.robot_pose_edit.setText(os.path.join(os.path.abspath(self.save_dir), 'poses.txt'))
        self.image_count_label.setText(str(self.captured_count))

    @Slot()
    def mock_connect_hardware(self):
        """真实连接硬件的槽函数"""
        if self.connect_hw_btn.text() == "连接设备":
            cam_choice = self.camera_combo.currentText()
            rob_choice = self.robot_combo.currentText()

            # 【新增】：获取用户选择的 USB ID
            cam_id = self.camera_id_spin.value()
            # 【新增】：获取用户输入的 IP 和 端口
            robot_ip = self.robot_ip_edit.text().strip()
            robot_port = self.robot_port_spin.value()
        # 1. 实例化相机 (多态分配)
            if "USB" in cam_choice:
                self.current_camera = USBCamera(camera_id=cam_id)
            elif "ZED" in cam_choice:
                self.current_camera = ZEDCamera()
            elif "RealSense" in cam_choice:
            # 【新增】：如果用户选了 RealSense，就实例化 RealSenseCamera
                self.current_camera = RealSenseCamera()
            else:
                self.current_camera = USBCamera(camera_id=cam_id)

        # 2. 实例化机械臂
            if "TCP" in rob_choice:
                self.current_robot = UniversalTcpRobot(ip=robot_ip, port=robot_port)
            else:
                self.current_robot = DummyRobot()

        # 3. 尝试连接
            if not self.current_camera.connect():
                QMessageBox.critical(self, "错误", "相机连接失败！请检查设备。")
                return
            if not self.current_robot.connect():
                QMessageBox.critical(self, "错误", "机械臂连接失败！请检查 IP 和网络。")
                self.current_camera.disconnect()
                return

        # 4. 开启视频流线程
            self.video_thread = CameraStreamThread(self.current_camera)
            self.video_thread.frame_ready.connect(self.update_live_camera)
            self.video_thread.start()

        # 5. 更新 UI
            self.connect_hw_btn.setText("断开设备")
            self.connect_hw_btn.setStyleSheet("background-color: #f44336;")
            self.auto_capture_btn.setEnabled(True)

        # 确保保存目录存在
            if not os.path.exists(self.save_dir):
                os.makedirs(self.save_dir)
        # 清空之前的位姿文件
            open(os.path.join(self.save_dir, 'poses.txt'), 'w').close()
            self.captured_count = 0
            self.data_table.setRowCount(0)

        else:
            # 断开连接逻辑
            if self.video_thread:
                self.video_thread.stop()
            if self.current_camera:
                self.current_camera.disconnect()
            if self.current_robot:
                self.current_robot.disconnect()

            self.connect_hw_btn.setText("连接设备")
            self.connect_hw_btn.setStyleSheet("")
            self.live_camera_label.setText("摄像头实时画面\n(等待连接硬件...)")

    @Slot(np.ndarray)
    def update_live_camera(self, frame):
        """接收线程传来的图像并显示在左侧区域"""
        self.current_frame = frame.copy() # 暂存一下，点击采集的时候用这个图

        rgb_img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_img.shape
        bytes_per_line = ch * w
        qimg = QtGui.QImage(rgb_img.data, w, h, bytes_per_line, QtGui.QImage.Format_RGB888)

        pixmap = QtGui.QPixmap.fromImage(qimg)
        scaled_pixmap = pixmap.scaled(
            self.live_camera_label.size(),
            Qt.KeepAspectRatio,
            Qt.SmoothTransformation
        )
        self.live_camera_label.setPixmap(scaled_pixmap)

#手动标定
    @Slot()
    def mock_capture_point(self):
        """真实的一键采集槽函数"""
        if self.connect_hw_btn.text() == "连接设备" or self.current_frame is None:
            QMessageBox.warning(self, "警告", "请先连接硬件并等待画面出现！")
            return

            # 1. 获取当前位姿
        current_pose = self.current_robot.get_current_pose()

            # 2. 保存图片
        img_name = f"{self.captured_count}.jpg"
        img_path = os.path.join(self.save_dir, img_name)
        cv2.imwrite(img_path, self.current_frame)

            # 3. 追加写入 poses.txt
        pose_path = os.path.join(self.save_dir, 'poses.txt')
        with open(pose_path, 'a') as f:
                # 格式: x, y, z, rx, ry, rz
            pose_str = ", ".join([str(p) for p in current_pose])
            f.write(pose_str + "\n")

            # 4. 更新左侧面板数字
        for i in range(6):
            self.pose_inputs[i].setText(str(current_pose[i]))

            # 5. 添加到右侧表格中
        row_idx = self.data_table.rowCount()
        self.data_table.insertRow(row_idx)
        self.data_table.setItem(row_idx, 0, QTableWidgetItem(img_name))
        for i in range(6):
            self.data_table.setItem(row_idx, i+1, QTableWidgetItem(str(current_pose[i])))
        self.data_table.scrollToBottom()

            # 给用户一个正反馈 (画面闪一下或者进度条等)
        self.captured_count += 1

            # 自动把这组数据路径填入“步骤二”的文本框里，无缝衔接
        self.image_path_edit.setText(os.path.abspath(self.save_dir))
        self.robot_pose_edit.setText(os.path.abspath(pose_path))
        self.image_count_label.setText(str(self.captured_count))

    # def create_calib_type_group(self, parent_layout):
    #     type_group = QGroupBox("标定类型选择")
    #     type_layout = QHBoxLayout()

    #     self.calib_type_group = QButtonGroup(self)

    #     self.eye_in_hand_radio = QRadioButton("眼在手 (Eye-in-Hand)")
    #     self.eye_in_hand_radio.setChecked(True)
    #     self.eye_to_hand_radio = QRadioButton("眼在外 (Eye-to-Hand)")

    #     self.calib_type_group.addButton(self.eye_in_hand_radio, 1)
    #     self.calib_type_group.addButton(self.eye_to_hand_radio, 2)

    #     type_layout.addWidget(self.eye_in_hand_radio)
    #     type_layout.addWidget(self.eye_to_hand_radio)
    #     type_layout.addStretch()

    #     self.type_desc_label = QLabel("相机固定在机械臂末端，随机械臂移动")
    #     self.type_desc_label.setStyleSheet("color: #666; font-style: italic;")
    #     type_layout.addWidget(self.type_desc_label)

    #     type_group.setLayout(type_layout)
    #     parent_layout.addWidget(type_group)

    def create_calib_type_group(self, parent_layout):
        type_group = QGroupBox("标定类型选择")
        type_layout = QHBoxLayout()

        self.calib_type_group = QButtonGroup(self)

        self.eye_in_hand_radio = QRadioButton("眼在手 (Eye-in-Hand)")
        self.eye_in_hand_radio.setChecked(True)
        self.eye_to_hand_radio = QRadioButton("眼在外 (Eye-to-Hand)")

        # 连接信号，当选择改变时更新描述
        self.eye_in_hand_radio.toggled.connect(self.update_type_description)
        self.eye_to_hand_radio.toggled.connect(self.update_type_description)

        self.calib_type_group.addButton(self.eye_in_hand_radio, 1)
        self.calib_type_group.addButton(self.eye_to_hand_radio, 2)

        type_layout.addWidget(self.eye_in_hand_radio)
        type_layout.addWidget(self.eye_to_hand_radio)
        type_layout.addStretch()

        self.type_desc_label = QLabel("相机固定在机械臂末端，随机械臂移动")
        self.type_desc_label.setStyleSheet("color: #666; font-style: italic;")
        self.type_desc_label.setWordWrap(True)  # 允许换行，防止文字过长
        type_layout.addWidget(self.type_desc_label)

        type_group.setLayout(type_layout)
        parent_layout.addWidget(type_group)

    def update_type_description(self):
        """更新标定类型描述"""
        if self.eye_in_hand_radio.isChecked():
            self.type_desc_label.setText("相机固定在机械臂末端，随机械臂移动 - 标定相机与机械臂末端的变换关系")
        else:
            self.type_desc_label.setText("相机固定在世界坐标系中，机械臂移动 - 标定相机与机器人基座的变换关系")

    def create_method_group(self, parent_layout):
        method_group = QGroupBox("标定算法选择")
        method_layout = QVBoxLayout()

        self.method_tsai = QRadioButton("Tsai-Lenz 方法")
        self.method_tsai.setChecked(True)
        self.method_park = QRadioButton("Park-Martin 方法")
        self.method_horaud = QRadioButton("HORAUD 方法")

        method_layout.addWidget(self.method_tsai)
        method_layout.addWidget(self.method_park)
        method_layout.addWidget(self.method_horaud)

        method_group.setLayout(method_layout)
        parent_layout.addWidget(method_group)

    def create_board_params_group(self, parent_layout):
        board_group = QGroupBox("标定板参数设置")
        board_layout = QGridLayout()

        board_layout.addWidget(QLabel("长边角点数量:"), 0, 0)
        self.corner_long = QSpinBox()
        self.corner_long.setRange(3, 20)
        self.corner_long.setValue(8)
        board_layout.addWidget(self.corner_long, 0, 1)

        board_layout.addWidget(QLabel("短边角点数量:"), 1, 0)
        self.corner_short = QSpinBox()
        self.corner_short.setRange(3, 20)
        self.corner_short.setValue(5)
        board_layout.addWidget(self.corner_short, 1, 1)

        board_layout.addWidget(QLabel("方格尺寸 (mm):"), 2, 0)
        self.corner_size = QDoubleSpinBox()
        self.corner_size.setRange(1, 100)
        self.corner_size.setValue(27)
        self.corner_size.setSuffix(" mm")
        board_layout.addWidget(self.corner_size, 2, 1)

        board_group.setLayout(board_layout)
        parent_layout.addWidget(board_group)

    def create_data_path_group(self, parent_layout):
        path_group = QGroupBox("数据路径设置")
        path_layout = QGridLayout()

        path_layout.addWidget(QLabel("图片路径:"), 0, 0)
        self.image_path_edit = QLineEdit()
        path_layout.addWidget(self.image_path_edit, 0, 1, 1, 2)

        self.image_path_btn = QPushButton("浏览...")
        self.image_path_btn.setObjectName("browseBtn")
        self.image_path_btn.clicked.connect(self.select_image_path)
        path_layout.addWidget(self.image_path_btn, 0, 3)

        path_layout.addWidget(QLabel("位姿文件:"), 1, 0)
        self.robot_pose_edit = QLineEdit()
        path_layout.addWidget(self.robot_pose_edit, 1, 1, 1, 2)

        self.robot_pose_btn = QPushButton("浏览...")
        self.robot_pose_btn.setObjectName("browseBtn")
        self.robot_pose_btn.clicked.connect(self.select_robot_pose_file)
        path_layout.addWidget(self.robot_pose_btn, 1, 3)

        path_layout.addWidget(QLabel("图片数量:"), 2, 0)
        self.image_count_label = QLabel("0")
        path_layout.addWidget(self.image_count_label, 2, 1)

        path_group.setLayout(path_layout)
        parent_layout.addWidget(path_group)

    def create_control_buttons(self, parent_layout):
        buttons_layout = QHBoxLayout()

        self.start_button = QPushButton("开始标定")
        self.start_button.clicked.connect(self.start_calibration)
        self.start_button.setMinimumHeight(40)

        self.stop_button = QPushButton("停止标定")
        self.stop_button.setObjectName("stopButton")
        self.stop_button.clicked.connect(self.stop_calibration)
        self.stop_button.setEnabled(False)

        self.save_button = QPushButton("保存结果")
        self.save_button.clicked.connect(self.save_results)

        buttons_layout.addWidget(self.start_button)
        buttons_layout.addWidget(self.stop_button)
        buttons_layout.addWidget(self.save_button)

        parent_layout.addLayout(buttons_layout)

    def create_status_group(self, parent_layout):
        status_group = QGroupBox("实时状态")
        status_layout = QVBoxLayout()

        self.status_text = QTextEdit()
        self.status_text.setMaximumHeight(100)
        self.status_text.setReadOnly(True)
        self.status_text.append("系统就绪...")

        status_layout.addWidget(self.status_text)
        status_group.setLayout(status_layout)
        parent_layout.addWidget(status_group)

    def create_results_tabs(self, parent_layout):
        self.results_tabs = QTabWidget()

        # 标定结果标签页
        result_tab = QWidget()
        result_layout = QVBoxLayout(result_tab)

        # 变换矩阵
        matrix_group = QGroupBox("标定结果 - 变换矩阵")
        matrix_layout = QVBoxLayout()

        self.result_matrix = QTextEdit()
        self.result_matrix.setReadOnly(True)
        self.result_matrix.setMaximumHeight(150)
        self.result_matrix.setFont(QFont("Consolas", 10))
        self.result_matrix.setText("等待标定结果...")

        matrix_layout.addWidget(self.result_matrix)
        matrix_group.setLayout(matrix_layout)
        result_layout.addWidget(matrix_group)

        # 位置和四元数
        pose_group = QGroupBox("位置 + 四元数")
        pose_layout = QGridLayout()

        pose_layout.addWidget(QLabel("位置 (mm):"), 0, 0)
        self.position_label = QLabel("x: --, y: --, z: --")
        pose_layout.addWidget(self.position_label, 0, 1)

        pose_layout.addWidget(QLabel("四元数:"), 1, 0)
        self.quaternion_label = QLabel("w: --, x: --, y: --, z: --")
        pose_layout.addWidget(self.quaternion_label, 1, 1)

        pose_group.setLayout(pose_layout)
        result_layout.addWidget(pose_group)

        # 误差
        error_group = QGroupBox("误差分析")
        error_layout = QGridLayout()

        error_layout.addWidget(QLabel("旋转误差 (度):"), 0, 0)
        self.rotation_error = QLabel("--")
        error_layout.addWidget(self.rotation_error, 0, 1)

        error_layout.addWidget(QLabel("正交性误差:"), 1, 0)
        self.translation_error = QLabel("--")
        error_layout.addWidget(self.translation_error, 1, 1)

        error_group.setLayout(error_layout)
        result_layout.addWidget(error_group)
        result_layout.addStretch()

        # 详细数据标签页
        detail_tab = QWidget()
        detail_layout = QVBoxLayout(detail_tab)

        self.detail_text = QTextEdit()
        self.detail_text.setReadOnly(True)
        self.detail_text.setFont(QFont("Consolas", 9))
        detail_layout.addWidget(self.detail_text)

        # 日志标签页
        log_tab = QWidget()
        log_layout = QVBoxLayout(log_tab)
        self.detailed_log = QTextEdit()
        self.detailed_log.setReadOnly(True)
        self.detailed_log.setFont(QFont("Consolas", 9))
        log_layout.addWidget(self.detailed_log)

        # 【新增】：图像预览标签页
        preview_tab = QWidget()
        preview_layout = QVBoxLayout(preview_tab)
        self.image_preview_label = QLabel("等待图像输入...")
        self.image_preview_label.setAlignment(Qt.AlignCenter)
        self.image_preview_label.setStyleSheet("background-color: #000; color: #fff;") # 给个黑色背景
        preview_layout.addWidget(self.image_preview_label)

        self.results_tabs.addTab(preview_tab, "图像预览 (实时)")
        self.results_tabs.addTab(result_tab, "标定结果")
        self.results_tabs.addTab(detail_tab, "详细数据")
        self.results_tabs.addTab(log_tab, "运行日志")

        parent_layout.addWidget(self.results_tabs)

    def create_progress_bar(self, parent_layout):
        progress_layout = QVBoxLayout()

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)

        self.progress_label = QLabel("准备就绪")
        self.progress_label.setAlignment(Qt.AlignCenter)

        progress_layout.addWidget(self.progress_bar)
        progress_layout.addWidget(self.progress_label)

        parent_layout.addLayout(progress_layout)

    def select_image_path(self):
        folder = QFileDialog.getExistingDirectory(self, "选择标定板图片文件夹")
        if folder:
            self.image_path_edit.setText(folder)
            self.count_images(folder)

    def count_images(self, folder):
        count = 0
        for i in range(100):
            if os.path.exists(os.path.join(folder, f"{i}.jpg")) or \
               os.path.exists(os.path.join(folder, f"{i}.png")):
                count += 1
            else:
                if i > 10:
                    break
        self.image_count_label.setText(str(count))
        return count

    def select_robot_pose_file(self):
        file_name, _ = QFileDialog.getOpenFileName(
            self, "选择机械臂位姿文件", "", "文本文件 (*.txt);;CSV文件 (*.csv)"
        )
        if file_name:
            self.robot_pose_edit.setText(file_name)

    def get_selected_method(self):
        if self.method_tsai.isChecked():
            return 0
        elif self.method_park.isChecked():
            return 1
        elif self.method_horaud.isChecked():
            return 2
        return 0

    def validate_inputs(self):
        if not self.image_path_edit.text():
            QMessageBox.warning(self, "警告", "请选择图片路径")
            return False
        if not self.robot_pose_edit.text():
            QMessageBox.warning(self, "警告", "请选择位姿文件")
            return False
        return True

    def start_calibration(self):
        if not self.validate_inputs():
            return

        if not CV2_AVAILABLE:
            QMessageBox.critical(self, "错误",
                "OpenCV未安装，请先在终端运行:\n"
                "F:\\apple\\caliapp\\arm\\.qtcreator\\Python_3_8_10venv\\Scripts\\pip install opencv-python")
            return

        calib_type = 'eye_in_hand' if self.eye_in_hand_radio.isChecked() else 'eye_to_hand'

        params = {
            'calib_type': calib_type,
            'method': self.get_selected_method(),
            'image_path': self.image_path_edit.text(),
            'robot_pose_file': self.robot_pose_edit.text(),
            'corner_long': self.corner_long.value(),
            'corner_short': self.corner_short.value(),
            'corner_size': self.corner_size.value() / 1000.0,
            'image_count': int(self.image_count_label.text())
        }

        self.start_button.setEnabled(False)
        self.stop_button.setEnabled(True)
        self.progress_bar.setValue(0)

        self.calibration_thread = CalibrationThread(params)
        self.calibration_thread.progress.connect(self.update_progress)
        self.calibration_thread.status.connect(self.update_status)
        self.calibration_thread.finished.connect(self.calibration_finished)
        self.calibration_thread.error.connect(self.calibration_error)
        # 【新增】：绑定图像处理信号到 UI 的显示函数
        self.calibration_thread.image_processed.connect(self.display_preview_image)
        # 自动切换到“图像预览”标签页（索引为0）
        self.results_tabs.setCurrentIndex(0)

        self.calibration_thread.start()

    def update_progress(self, value):
        self.progress_bar.setValue(value)

    def update_status(self, message):
        self.progress_label.setText(message)
        self.status_text.append(message)
        self.detailed_log.append(f"[{datetime.now().strftime('%H:%M:%S')}] {message}")

    def calibration_finished(self, result):
        self.start_button.setEnabled(True)
        self.stop_button.setEnabled(False)
        self.display_results(result)
        QMessageBox.information(self, "完成", "标定完成！")

    def calibration_error(self, error_msg):
        self.start_button.setEnabled(True)
        self.stop_button.setEnabled(False)
        self.progress_label.setText("标定失败")
        QMessageBox.critical(self, "错误", f"标定失败:\n{error_msg}")

    def stop_calibration(self):
        if self.calibration_thread and self.calibration_thread.isRunning():
            self.calibration_thread.terminate()
            self.calibration_thread.wait()
            self.start_button.setEnabled(True)
            self.stop_button.setEnabled(False)

    def display_results(self, result):
        # 变换矩阵
        H = np.eye(4)
        H[:3, :3] = result['rotation_matrix']
        H[:3, 3] = result['translation_vector'].flatten()

        matrix_text = "相机到机器人的变换矩阵:\n"
        for i in range(4):
            row = "  ".join([f"{H[i, j]:12.8f}" for j in range(4)])
            matrix_text += row + "\n"
        self.result_matrix.setText(matrix_text)

        # 位置
        pos = result['position'] * 1000
        self.position_label.setText(f"x: {pos[0]:.3f} mm, y: {pos[1]:.3f} mm, z: {pos[2]:.3f} mm")

        # 四元数
        quat = result['quaternion']
        self.quaternion_label.setText(f"w: {quat[0]:.8f}, x: {quat[1]:.8f}, y: {quat[2]:.8f}, z: {quat[3]:.8f}")

        # 误差
        self.rotation_error.setText(f"{result['rotation_error']:.6f}")
        self.translation_error.setText(f"{result['translation_error']:.8f}")

        # 详细数据
        detail = f"""标定类型: {result['calib_type']}
算法: {result['method']}

旋转矩阵:
{result['rotation_matrix']}

平移向量 (m):
{result['translation_vector'].flatten()}

旋转误差: {result['rotation_error']:.6f} 度
正交性误差: {result['translation_error']:.8f}
"""
        self.detail_text.setText(detail)

    @Slot(np.ndarray,int,bool)
    def display_preview_image(self, img, img_index, success):
            """将 OpenCV 的图像矩阵转换为 Qt 图像并在界面上显示"""
            # OpenCV 是 BGR 格式，需要转成 RGB
            rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            h, w, ch = rgb_img.shape
            bytes_per_line = ch * w

            # 转换为 QImage
            qimg = QtGui.QImage(rgb_img.data, w, h, bytes_per_line, QtGui.QImage.Format_RGB888)

            # 缩放图像以适应 Label 的大小，保持宽高比
            pixmap = QtGui.QPixmap.fromImage(qimg)
            scaled_pixmap = pixmap.scaled(
                self.image_preview_label.size(),
                Qt.KeepAspectRatio,
                Qt.SmoothTransformation
            )

            self.image_preview_label.setPixmap(scaled_pixmap)

            # 同步更新日志状态
            status_msg = "成功" if success else "未检测到标定板"
            self.update_status(f"分析图片 {img_index} ... {status_msg}")

    def save_results(self):
        file_name, _ = QFileDialog.getSaveFileName(
            self, "保存结果", f"calibration_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
            "文本文件 (*.txt)"
        )
        if file_name:
            try:
                with open(file_name, 'w', encoding='utf-8') as f:
                    f.write(self.detail_text.toPlainText())
                QMessageBox.information(self, "成功", "结果保存成功！")
            except Exception as e:
                QMessageBox.critical(self, "错误", f"保存失败: {str(e)}")


def main():
    app = QApplication(sys.argv)
    app.setWindowIcon(QtGui.QIcon('armcali.ico'))#给软件添加图标
    window = CalibrationUI()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()


