import time
import cv2
import numpy as np
import torch
from ultralytics import YOLO

# 检查 CUDA
print(f"PyTorch 版本: {torch.__version__}")
print(f"CUDA 是否可用: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"当前显卡: {torch.cuda.get_device_name(0)}")
else:
    print("❌ 警告：未检测到 GPU，正在使用 CPU！")

# 加载模型
print("正在加载模型到 GPU...")
try:
    model = YOLO("yolo11n-pose.pt").to("cuda")
except Exception as e:
    print(f"❌ 模型加载失败: {e}")
    exit()

# 生成一张假的 640x640 图片
dummy_frame = np.zeros((640, 640, 3), dtype=np.uint8)

print("🔥 开始 GPU 压力测试 (不包含抓屏)...")
# 预热
for _ in range(10):
    model.predict(dummy_frame, verbose=False, half=True)

# 正式测试 100 帧
start_time = time.time()
for i in range(100):
    # 这里我们只测试推理速度，不画图
    results = model.predict(dummy_frame, verbose=False, half=True)
end_time = time.time()

total_time = end_time - start_time
fps = 100 / total_time

print(f"✅ 测试完成！")
print(f"纯推理 FPS: {fps:.2f}")

if fps > 100:
    print("结论：CUDA 没问题！显卡很快。瓶颈在【屏幕抓取】或【画图显示】。")
else:
    print("结论：CUDA 有问题！即使不抓图也很慢，说明环境配置错误。")