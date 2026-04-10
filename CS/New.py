import cv2
import numpy as np
from ultralytics import YOLO
import win32api, win32con, win32gui
import time, math, os, psutil, threading, queue
import dxcam
import ctypes

# =========================================================
# 核心配置区域 (Config)
# =========================================================
AIM_ENABLED = True       # 瞄准总开关
SHOW_WINDOW = True      # 【实战建议 False】开启会降低 FPS，仅调试时开启
DETECT_SIZE = 640        # 检测区域大小 (显卡强建议 640)

# --- 手感参数 (根据鼠标 DPI 微调) ---
AIM_SPEED = 0.4         # 基础灵敏度 (配合累积器，建议 0.1 ~ 0.2)
DEADZONE = 25.0           # 死区：距离头部小于 3 像素时停止移动 (防抖核心)
FOV_RANGE = 400          # 视场：只瞄准圈内的敌人 (防止乱飞)
FIRE_DIST = 50            # 自动开火触发距离 (像素)

TARGET_WINDOW_TITLE = "Counter-Strike 2"
# =========================================================

# === 0. 系统底层优化 ===
try:
    # 强制将 Windows 定时器精度设为 1ms (打破 64 FPS 限制)
    ctypes.windll.winmm.timeBeginPeriod(1)
except:
    pass

# === 1. 进程提权 (必须管理员运行) ===
try:
    p = psutil.Process(os.getpid())
    p.nice(psutil.REALTIME_PRIORITY_CLASS)
    print("✅ 进程优先级: REALTIME (最高)")
except:
    print("⚠️ 提权失败，请务必以【管理员身份】运行！")

# === 2. 全局变量与队列 ===
# maxsize=1 保证永远只处理最新的一帧，旧帧直接丢弃，拒绝延迟
frame_queue = queue.Queue(maxsize=1)
stop_event = threading.Event()

# 鼠标移动累积器 (解决 float 转 int 丢失精度导致的摇摆)
mouse_accum_x = 0.0
mouse_accum_y = 0.0

# === 3. 鼠标底层控制函数 ===
def move_mouse(x, y):
    win32api.mouse_event(win32con.MOUSEEVENTF_MOVE, int(x), int(y), 0, 0)

def click_mouse():
    win32api.mouse_event(win32con.MOUSEEVENTF_LEFTDOWN, 0, 0, 0, 0)
    # 极速点击，甚至不需要 sleep
    win32api.mouse_event(win32con.MOUSEEVENTF_LEFTUP, 0, 0, 0, 0)

# =========================================================
# 线程 1: 极速抓图 (生产者)
# =========================================================
def capture_thread():
    # 初始化 DXCam
    camera = dxcam.create(device_idx=0, output_color="BGR")
    
    # 计算屏幕中心裁剪区域
    sw, sh = win32api.GetSystemMetrics(0), win32api.GetSystemMetrics(1)
    l, t = (sw-DETECT_SIZE)//2, (sh-DETECT_SIZE)//2
    r, b = l+DETECT_SIZE, t+DETECT_SIZE
    
    # 启动抓取 (不设 target_fps，全速运行)
    camera.start(video_mode=True, region=(l, t, r, b))
    print(f"👀 抓图线程启动 (Region: {l},{t})")
    
    while not stop_event.is_set():
        frame = camera.get_latest_frame()
        if frame is not None:
            # 如果队列满了，说明推理慢了，扔掉旧图，塞入新图
            if frame_queue.full():
                try: frame_queue.get_nowait()
                except: pass
            frame_queue.put(frame)
    
    camera.stop()
    print("👀 抓图线程停止")

# =========================================================
# 线程 2: 推理与瞄准 (暴力极速版)
# =========================================================
def inference_thread():
    global mouse_accum_x, mouse_accum_y
    print("🧠 推理线程启动 (极速模式)...")

    try:
        model = YOLO("yolo11n-pose.engine", task="pose")
    except:
        model = YOLO("yolo11n-pose.pt")
        
    model.predict(np.zeros((DETECT_SIZE, DETECT_SIZE, 3), dtype=np.uint8), verbose=False, half=True)
    
    local_center = DETECT_SIZE // 2
    frame_count = 0
    last_time = time.time()
    
    while not stop_event.is_set():
        try:
            frame = frame_queue.get(timeout=0.1)
        except:
            continue
            
        # 1. 推理
        results = model.predict(frame, conf=0.45, verbose=False, half=True)
        
        # 2. 数据解析
        closest_dist = 9999
        target_xy = None
        
        r = results[0]
        if len(r.keypoints) > 0:
            kpts = r.keypoints.xy.cpu().numpy()
            for kpt in kpts:
                nx, ny = kpt[0]
                if nx < 1: continue
                dist = math.hypot(nx - local_center, ny - local_center)
                if dist < closest_dist and dist < FOV_RANGE:
                    closest_dist = dist
                    target_xy = (nx, ny)

        # 3. 瞄准逻辑 (Instant Snap Core)
        if AIM_ENABLED and target_xy:
            tx, ty = target_xy
            
            raw_diff_x = tx - local_center
            raw_diff_y = ty - local_center
            
            # --- 阶段 A: 极速死区判定 ---
            if closest_dist < DEADZONE:
                # 已经锁死，直接开火，绝对不动鼠标
                if closest_dist < FIRE_DIST:
                     if not (win32api.GetAsyncKeyState(win32con.VK_F1) & 0x8000):
                        click_mouse()
            else:
                # --- 阶段 B: 暴力拉枪算法 ---
                # 逻辑：不再减速，而是保持高响应
                current_speed = AIM_SPEED
                
                # 只有在极近距离 (小于 10 像素) 才稍微降速防止抖动
                # 大于 10 像素全是全速拉扯
                if closest_dist < 15:
                    current_speed = 0.2  # 最后微调
                else:
                    # 远距离 (Flick): 保持高速度
                    # 如果你觉得还不够快，可以把上面的 AIM_SPEED 改成 0.7 或 0.8
                    current_speed = AIM_SPEED 
                
                # 计算移动量
                move_float_x = raw_diff_x * current_speed
                move_float_y = raw_diff_y * current_speed
                
                # --- 阶段 C: 累积器 (保持精度) ---
                mouse_accum_x += move_float_x
                mouse_accum_y += move_float_y
                
                move_int_x = int(mouse_accum_x)
                move_int_y = int(mouse_accum_y)
                
                mouse_accum_x -= move_int_x
                mouse_accum_y -= move_int_y
                
                # 执行移动
                if not (win32api.GetAsyncKeyState(win32con.VK_F1) & 0x8000):
                    if move_int_x != 0 or move_int_y != 0:
                        move_mouse(move_int_x, move_int_y)

        # 5. FPS 监控
        frame_count += 1
        if time.time() - last_time >= 1.0:
            print(f"🚀 实战 FPS: {frame_count}")
            frame_count = 0
            last_time = time.time()

# =========================================================
# 主程序入口
# =========================================================
if __name__ == "__main__":
    print("-" * 30)
    print("🔥 CS2 AI Aimbot (Pro Version) 已启动")
    print("⌨️  按 [END] 键退出程序")
    print("⌨️  按住 [F1] 键暂停瞄准 (安全键)")
    print("-" * 30)

    # 启动双线程
    t1 = threading.Thread(target=capture_thread)
    t2 = threading.Thread(target=inference_thread)
    t1.start()
    t2.start()

    try:
        # 主线程只负责监听退出信号
        while True:
            time.sleep(0.05)
            # 监听 END 键退出
            if win32api.GetAsyncKeyState(win32con.VK_END) & 0x8000:
                print("🛑 正在停止...")
                stop_event.set()
                break
    except KeyboardInterrupt:
        stop_event.set()

    t1.join()
    t2.join()
    
    # 恢复系统定时器
    try: ctypes.windll.winmm.timeEndPeriod(1)
    except: pass
    
    cv2.destroyAllWindows()
    print("✅ 程序已退出")