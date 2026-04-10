import time
import numpy as np
from ultralytics import YOLO
import torch

# === 必须重新确认 CUDA 环境 ===
device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
print(f"运行设备: {device} ({torch.cuda.get_device_name(0)})")

# 1. 加载 TensorRT 引擎 (注意文件名后缀是 .engine)
# 如果你还没运行上面的导出脚本，这里会报错
try:
    print("正在加载 TensorRT 引擎...")
    model = YOLO("yolo11n-pose.engine", task="pose") 
except Exception as e:
    print(f"❌ 加载失败，请先运行导出脚本！错误: {e}")
    exit()

# 2. 准备测试数据 (模拟 640x640 输入)
# 放在 GPU 上以测试极限推理速度 (排除 CPU-GPU 拷贝时间)
dummy_input = torch.zeros(1, 3, 640, 640).to(device).half()

print("🔥 开始 TensorRT 极速测试...")

# 预热
for _ in range(20):
    model(dummy_input, verbose=False)

# 正式测速
start_time = time.time()
for _ in range(500): # 跑 500 帧
    model(dummy_input, verbose=False)
end_time = time.time()

fps = 500 / (end_time - start_time)
print(f"🚀 TensorRT FPS: {fps:.2f}")

if fps > 400:
    print("结论：这才像 RTX 4080！")