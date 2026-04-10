import cv2
import numpy as np
from ultralytics import YOLO
import win32api
import win32con
import time
import math
import dxcam
import psutil
import os
import ctypes

# === 0. 破解 Windows 定时器 ===
try:
    ctypes.windll.winmm.timeBeginPeriod(1)
except:
    pass

# === 核心配置 ===
AIM_ENABLED = False     # 测试 FPS 建议先关掉瞄准
SHOW_WINDOW = False     # 关闭窗口，看控制台 FPS
DETECT_SIZE = 640       
SCREEN_W = win32api.GetSystemMetrics(0)
SCREEN_H = win32api.GetSystemMetrics(1)

# === 计算屏幕中心区域 (只计算一次) ===
center_x = SCREEN_W // 2
center_y = SCREEN_H // 2
left = center_x - (DETECT_SIZE // 2)
top = center_y - (DETECT_SIZE // 2)
right = left + DETECT_SIZE
bottom = top + DETECT_SIZE

# === 1. 初始化 DXCam (只抓中心区域) ===
camera = dxcam.create(device_idx=0, output_color="BGR")

# 【核心优化】直接传入 region 参数，只抓取 640x640
# 这样数据量极小，传输极快
camera.start(target_fps=144, video_mode=True, region=(left, top, right, bottom)) 
print(f"✅ DXCam 区域模式启动: {left},{top} -> {right},{bottom}")

# === 2. 加载模型 ===
try:
    # 尝试加载 TensorRT
    model = YOLO("yolo11n-pose.engine", task="pose")
    print("🚀 TensorRT 引擎加载成功")
except:
    print("⚠️ 回退到 PyTorch")
    model = YOLO("yolo11n-pose.pt")

# 预热
model.predict(np.zeros((640, 640, 3), dtype=np.uint8), verbose=False, half=True)

# FPS 统计
frame_counter = 0
last_fps_time = time.time()

print("🔥 极速区域测试开始 (按 END 退出)...")

while True:
    # === 3. 极速抓图 (此时得到的已经是裁剪好的 640x640) ===
    # 不需要再手动切片了，拿到就是苹果
    frame = camera.get_latest_frame()
    if frame is None: continue

    # === 4. 推理 ===
    results = model.predict(frame, conf=0.45, verbose=False, half=True)

    # === 5. 简单的数据解析 (模拟负载) ===
    # 为了测试有目标时的真实 FPS，我们保留解析逻辑
    r = results[0]
    if len(r.keypoints) > 0:
        kpts = r.keypoints.xy.cpu().numpy()
        # 这里哪怕有数据，因为 frame 很小，处理也会飞快
        pass 

    # === 6. FPS 监控 ===
    frame_counter += 1
    curr_time = time.time()
    if curr_time - last_fps_time >= 1.0:
        print(f"🚀 当前 FPS: {frame_counter} | 目标数: {len(r.keypoints)}")
        frame_counter = 0
        last_fps_time = curr_time

    # 退出
    if win32api.GetAsyncKeyState(win32con.VK_END) & 0x8000:
        break

ctypes.windll.winmm.timeEndPeriod(1)
camera.stop()