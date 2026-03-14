# coding=utf-8
"""
眼在手上
用采集到的图片信息和机械臂位姿信息计算相机坐标系相对于机械臂末端坐标系的旋转矩阵和平移向量
"""

import os.path
import cv2
import numpy as np
import csv
np.set_printoptions(precision=8, suppress=True)


def euler_angles_to_rotation_matrix(rx, ry, rz):
    # 计算旋转矩阵
    Rx = np.array([[1, 0, 0],
                   [0, np.cos(rx), -np.sin(rx)],
                   [0, np.sin(rx), np.cos(rx)]])
    Ry = np.array([[np.cos(ry), 0, np.sin(ry)],
                   [0, 1, 0],
                   [-np.sin(ry), 0, np.cos(ry)]])
    Rz = np.array([[np.cos(rz), -np.sin(rz), 0],
                   [np.sin(rz), np.cos(rz), 0],
                   [0, 0, 1]])
    R = Rz @ Ry @ Rx   # xyz
    return R


def pose_to_homogeneous_matrix(pose):
    x, y, z, rx, ry, rz = pose
    R = euler_angles_to_rotation_matrix(rx, ry, rz)
    t = np.array([x, y, z]).reshape(3, 1)
    H = np.eye(4)
    H[:3, :3] = R
    H[:3, 3] = t[:, 0]
    return H


def save_matrices_to_csv(matrices, file_name):
    rows, cols = matrices[0].shape
    num_matrices = len(matrices)
    combined_matrix = np.zeros((rows, cols * num_matrices))

    for i, matrix in enumerate(matrices):
        combined_matrix[:, i * cols: (i + 1) * cols] = matrix

    with open(file_name, 'w', newline='') as csvfile:
        csv_writer = csv.writer(csvfile)
        for row in combined_matrix:
            csv_writer.writerow(row)


def poses_save_csv(filepath):
    # 打开文本文件
    with open(filepath, "r", encoding="utf-8") as f:
        # 读取文件中的所有行
        lines = f.readlines()

    # 遍历每一行数据
    all_values = []
    for line in lines:
        values = [float(x.strip()) for x in line.split(',') if x.strip()]
        all_values.extend(values)

    matrices = []
    for i in range(0, len(all_values), 6):
        matrices.append(pose_to_homogeneous_matrix(all_values[i:i+6]))

    # 将齐次变换矩阵列表存储到 CSV 文件中
    save_matrices_to_csv(matrices, './robotToolPose.csv')
    return len(matrices)


def compute_T(images_path, corner_point_long, corner_point_short, corner_point_size, method=0, callback=None):
    print("标定板的中长度对应的角点的个数", corner_point_long)
    print("标定板的中宽度对应的角点的个数", corner_point_short)
    print("标定板一格的长度", corner_point_size)

    # 设置寻找亚像素角点的参数
    criteria = (cv2.TERM_CRITERIA_MAX_ITER | cv2.TERM_CRITERIA_EPS, 30, 0.001)

    # 获取标定板角点的位置
    objp = np.zeros((corner_point_long * corner_point_short, 3), np.float32)
    objp[:, :2] = np.mgrid[0:corner_point_long, 0:corner_point_short].T.reshape(-1, 2)
    objp = corner_point_size * objp

    obj_points = []     # 存储3D点
    img_points = []     # 存储2D点

    # 遍历图片
    for i in range(0, 50):   # 最多检查50张图片
        # 尝试不同的图片格式
        image_paths = [
            f"{images_path}/{i}.jpg",
            f"{images_path}/{i}.png",
            f"{images_path}\\{i}.jpg",
            f"{images_path}\\{i}.png"
        ]

        img = None
        for path in image_paths:
            if os.path.exists(path):
                img = cv2.imread(path)
                break

        if img is not None:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            size = gray.shape[::-1]
            ret, corners = cv2.findChessboardCorners(gray, (corner_point_long, corner_point_short), None)

            if ret:
                obj_points.append(objp)
                corners2 = cv2.cornerSubPix(gray, corners, (5, 5), (-1, -1), criteria)
                img_points.append(corners2)

                cv2.drawChessboardCorners(img, (corner_point_long, corner_point_short), corners2, ret)
                print(f"图片 {i} 角点检测成功")
            else:
                print(f"图片 {i} 角点检测失败")
            if callback:
                callback(img,i,ret)

        else:
            if i > 30:  # 如果连续多张找不到，就停止
                break

    N = len(img_points)
    if N < 3:
        raise Exception(f"有效图片数量不足 ({N}张)，需要至少3张图片进行标定")

    print(f"有效图片数量: {N}")

    # 标定,得到图案在相机坐标系下的位姿
    ret, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(obj_points, img_points, size, None, None)
    print("内参矩阵:\n", mtx)
    print("畸变系数:\n", dist)
    print("-----------------------------------------------------")

    # 机器人末端在基坐标系下的位姿
    tool_pose = np.loadtxt("./robotToolPose.csv", delimiter=',')
    R_tool = []
    t_tool = []
    for i in range(N):
        R_tool.append(tool_pose[0:3, 4*i:4*i+3])
        t_tool.append(tool_pose[0:3, 4*i+3])

    # 调用 cv2.calibrateHandEye 进行手眼标定
    R_cam2gripper, t_cam2gripper = cv2.calibrateHandEye(
            R_tool, t_tool, rvecs, tvecs, method=method
        )

    method_names = ["TSAI", "PARK", "HORAUD"]
    print(f"[{method_names[method]}] 方法计算的旋转矩阵:")
    print(R_cam2gripper)
    print(f"[{method_names[method]}] 方法计算的平移向量:")
    print(t_cam2gripper)

    return R_cam2gripper, t_cam2gripper


