import time
import cv2
import numpy as np
from ultralytics import YOLO
import dxcam
import win32api

# === 配置 ===
DETECT_SIZE = 640
SCREEN_W = win32api.GetSystemMetrics(0)
SCREEN_H = win32api.GetSystemMetrics(1)
left, top = (SCREEN_W - DETECT_SIZE)//2, (SCREEN_H - DETECT_SIZE)//2
right, bottom = left + DETECT_SIZE, top + DETECT_SIZE

print(f"🖥️ 屏幕: {SCREEN_W}x{SCREEN_H}")

# === 1. 测试抓图极限 (Eyes Test) ===
print("👀 正在测试 DXCam 抓图极限速度...")
camera = dxcam.create(device_idx=0, output_color="BGR")
camera.start(target_fps=500, video_mode=True, region=(left, top, right, bottom)) # 只有抓图，不设限
time.sleep(1) # 等待启动

start = time.time()
count = 0
for i in range(500):
    img = camera.get_latest_frame()
    # 只要拿到数据就算一次，不管是不是 None (模拟查询负载)
    count += 1
end = time.time()
camera.stop()
del camera # 释放资源

fps_cap = count / (end - start)
print(f"✅ 抓图极限 FPS: {int(fps_cap)}")

# === 2. 测试推理极限 (Brain Test) ===
print("🧠 正在测试 TensorRT 推理极限速度...")
try:
    model = YOLO("yolo11n-pose.engine", task="pose")
except:
    model = YOLO("yolo11n-pose.pt")

dummy_frame = np.zeros((DETECT_SIZE, DETECT_SIZE, 3), dtype=np.uint8)
# 预热
for _ in range(10): model.predict(dummy_frame, verbose=False, half=True)

start = time.time()
for i in range(500):
    model.predict(dummy_frame, verbose=False, half=True)
end = time.time()

fps_inf = 500 / (end - start)
print(f"✅ 推理极限 FPS: {int(fps_inf)}")

print("-" * 30)
if fps_cap < 100:
    print("❌ 瓶颈在显示器刷新率/线材！DXCam 抓不到图。")
    print("   -> 请检查 Windows 显示设置是否真的开启了 144Hz。")
    print("   -> 请检查是否使用了 DP 1.4 线材 (HDMI 2.0 在 4K 下通常只能 60-90Hz)。")
elif fps_inf < 100:
    print("❌ 瓶颈在模型/代码！TensorRT 没跑满。")
else:
    print("🎉 硬件没问题！是 Python 串行逻辑拖慢了速度。")
    print("   -> 可以使用多线程方案解决。")