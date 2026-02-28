import cv2
import numpy as np
import sys
import os
import warnings
import io
import time
import platform
import random
from scipy.ndimage import gaussian_filter

warnings.filterwarnings('ignore')

# ----------------------
# 全局配置（可按需调整）
# ----------------------
INPUT_VIDEO_PATH = r"C:\Users\wdong\Desktop\1.mp4"
OUTPUT_VIDEO_PATH = r"C:\Users\wdong\Desktop\nonuniform_haze_video.mp4"
START_FRAME = 800

# 烟雾参数（调整为不均匀、高浓度）
BASE_DENSITY = 0.7  # 基础烟雾密度（调高）
MIN_TRANSMITTANCE = 0.1  # 最小透射率（烟雾最浓处）
MAX_TRANSMITTANCE = 0.8  # 最大透射率（烟雾最淡处）
SMOKE_REGIONS = 15  # 烟雾区域数量
SMOKE_VARIABILITY = 0.6  # 烟雾浓度变化程度（0-1）
SMOKE_MOVEMENT = 0.02  # 烟雾移动速度
DYNAMIC_SMOKE = True  # 启用动态烟雾


# ----------------------
# 修复控制台编码
# ----------------------
def set_console_encoding():
    if platform.system() == "Windows":
        try:
            os.system("chcp 65001 > nul")
            sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', line_buffering=True)
            print("Console encoding set to UTF-8 successfully")
        except Exception as e:
            print(f"Warning: Failed to set console encoding: {e}")


# ----------------------
# 预检查
# ----------------------
def pre_check():
    print("===== Start Pre-check =====")
    if not os.path.exists(INPUT_VIDEO_PATH):
        raise FileNotFoundError(f"Input video not found: {INPUT_VIDEO_PATH}")
    print(f"Input video exists: {INPUT_VIDEO_PATH}")

    output_dir = os.path.dirname(OUTPUT_VIDEO_PATH)
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"Output directory created: {output_dir}")

    test_file = os.path.join(output_dir, "test_write_permission.tmp")
    try:
        with open(test_file, "w") as f:
            f.write("test")
        os.remove(test_file)
        print(f"Output directory is writable: {output_dir}")
    except Exception as e:
        raise PermissionError(f"No write permission for output directory: {output_dir}, Error: {e}")

    cv2_version = cv2.__version__
    print(f"OpenCV version: {cv2_version}")
    print("===== Pre-check Completed =====")


# ----------------------
# 生成非均匀烟雾透射率图
# ----------------------
def generate_nonuniform_transmittance_map(frame_shape, frame_index=0):
    """
    生成非均匀、区域化的烟雾透射率图
    """
    try:
        height, width = frame_shape[:2] if len(frame_shape) == 3 else frame_shape

        # 1. 创建基础透射率图（全图均匀基础烟雾）
        base_transmittance = np.ones((height, width), dtype=np.float32) * BASE_DENSITY

        # 2. 添加多个随机烟雾区域（椭圆/圆形）
        transmittance_map = base_transmittance.copy()

        for i in range(SMOKE_REGIONS):
            # 随机区域位置
            center_x = random.randint(int(width * 0.1), int(width * 0.9))
            center_y = random.randint(int(height * 0.1), int(height * 0.9))

            # 随机区域大小
            region_width = random.randint(int(width * 0.1), int(width * 0.4))
            region_height = random.randint(int(height * 0.1), int(height * 0.4))

            # 随机区域浓度（跨度大）
            region_density = random.uniform(0.1, 0.9)  # 从很浓到较淡

            # 动态烟雾效果：随时间轻微移动
            if DYNAMIC_SMOKE:
                movement_x = int(np.sin(frame_index * SMOKE_MOVEMENT + i) * 10)
                movement_y = int(np.cos(frame_index * SMOKE_MOVEMENT + i * 0.7) * 10)
                center_x = (center_x + movement_x) % width
                center_y = (center_y + movement_y) % height

            # 创建椭圆/圆形区域
            y, x = np.ogrid[:height, :width]
            ellipse_mask = ((x - center_x) ** 2 / (region_width / 2) ** 2 +
                            (y - center_y) ** 2 / (region_height / 2) ** 2) <= 1

            # 添加渐变效果
            distance = np.sqrt(((x - center_x) / (region_width / 2)) ** 2 +
                               ((y - center_y) / (region_height / 2)) ** 2)
            gradient = np.exp(-distance ** 2)  # 高斯渐变

            # 更新透射率图
            region_effect = gradient * region_density * (1 - SMOKE_VARIABILITY) + \
                            gradient * random.random() * SMOKE_VARIABILITY

            transmittance_map[ellipse_mask] = np.minimum(
                transmittance_map[ellipse_mask],
                np.clip(region_effect[ellipse_mask], MIN_TRANSMITTANCE, MAX_TRANSMITTANCE)
            )

        # 3. 添加随机噪声（增加不规则性）
        noise = np.random.normal(0, 0.1, (height, width)).astype(np.float32)
        noise = noise * SMOKE_VARIABILITY

        # 应用噪声，但保持浓度差异
        transmittance_map = transmittance_map + noise
        transmittance_map = np.clip(transmittance_map, MIN_TRANSMITTANCE, MAX_TRANSMITTANCE)

        # 4. 添加垂直烟雾分层效果（烟雾在垂直方向上的浓度变化）
        vertical_gradient = np.linspace(1.0, 0.7, height).reshape(-1, 1)
        vertical_gradient = np.tile(vertical_gradient, (1, width))
        transmittance_map = transmittance_map * vertical_gradient

        # 5. 添加水平烟雾流动效果（烟雾在水平方向上的不均匀性）
        horizontal_gradient = 0.8 + 0.2 * np.sin(np.linspace(0, 4 * np.pi, width)).reshape(1, -1)
        horizontal_gradient = np.tile(horizontal_gradient, (height, 1))
        transmittance_map = transmittance_map * horizontal_gradient

        # 6. 添加大范围烟雾团块
        if frame_index % 30 == 0:  # 每隔一段时间添加新的烟雾团块
            cloud_mask = np.random.rand(height, width) > 0.95  # 稀疏的点
            cloud_mask = gaussian_filter(cloud_mask.astype(float), sigma=10)  # 模糊成团块
            cloud_mask = cloud_mask / cloud_mask.max()  # 归一化

            # 团块浓度很低（很浓的烟雾）
            cloud_density = random.uniform(0.1, 0.3)
            transmittance_map = np.minimum(transmittance_map,
                                           1.0 - cloud_mask * cloud_density)

        # 7. 应用高斯模糊使过渡自然
        transmittance_map = gaussian_filter(transmittance_map, sigma=3)

        # 确保在有效范围内
        transmittance_map = np.clip(transmittance_map, MIN_TRANSMITTANCE, MAX_TRANSMITTANCE)

        return transmittance_map

    except Exception as e:
        print(f"Error generating nonuniform transmittance map: {e}")
        # 回退方案：生成简单的非均匀透射率图
        height, width = frame_shape[:2] if len(frame_shape) == 3 else frame_shape
        transmittance = np.random.uniform(MIN_TRANSMITTANCE, MAX_TRANSMITTANCE, (height, width))
        transmittance = gaussian_filter(transmittance, sigma=5)
        return transmittance


# ----------------------
# 添加非均匀烟雾
# ----------------------
def add_nonuniform_haze_to_frame(frame, frame_index=0):
    """
    向帧添加非均匀、区域化的烟雾效果
    """
    try:
        frame_normalized = frame.astype(np.float32) / 255.0

        # 生成非均匀透射率图
        transmittance_map = generate_nonuniform_transmittance_map(
            frame_normalized.shape, frame_index
        )

        # 大气光参数（也做成不均匀的）
        atmospheric_light = np.ones_like(frame_normalized)
        # 模拟光线从上方照射的效果
        height, width = frame_normalized.shape[:2]
        light_gradient = np.linspace(0.95, 0.75, height).reshape(-1, 1, 1)
        light_gradient = np.tile(light_gradient, (1, width, 3))
        atmospheric_light = atmospheric_light * light_gradient

        # 添加随机光斑（模拟烟雾中的光散射）
        light_spots = np.random.rand(height, width, 3)
        light_spots = (light_spots > 0.99).astype(float)  # 稀疏的光斑
        light_spots = gaussian_filter(light_spots, sigma=(2, 2, 0))
        atmospheric_light = atmospheric_light + light_spots * 0.1  # 增强光斑效果

        # 应用烟雾模型：I = J * t + A * (1 - t)
        hazy_frame = frame_normalized * transmittance_map[..., np.newaxis] + \
                     atmospheric_light * (1 - transmittance_map[..., np.newaxis])

        # 添加烟雾颜色（灰白色，但可以稍微偏蓝或偏黄）
        smoke_color = np.array([[[0.95, 0.95, 0.90]]])  # 轻微偏黄的烟雾
        color_influence = (1 - transmittance_map[..., np.newaxis]) * 0.3
        hazy_frame = hazy_frame * (1 - color_influence) + smoke_color * color_influence

        # 添加烟雾导致的对比度降低
        contrast_factor = 0.7 + 0.3 * transmittance_map[..., np.newaxis]  # 烟雾越浓对比度越低
        hazy_frame = hazy_frame * contrast_factor

        # 确保值在有效范围内
        hazy_frame = np.clip(hazy_frame, 0.0, 1.0)
        hazy_frame = (hazy_frame * 255).astype(np.uint8)

        return hazy_frame, transmittance_map

    except Exception as e:
        print(f"Failed to add nonuniform haze effect: {e}")
        # 回退到简单的烟雾效果
        frame_normalized = frame.astype(np.float32) / 255.0
        transmittance = np.random.uniform(0.2, 0.7, frame_normalized.shape[:2])
        hazy_frame = frame_normalized * transmittance[..., np.newaxis] + \
                     0.8 * (1 - transmittance[..., np.newaxis])
        hazy_frame = np.clip(hazy_frame, 0.0, 1.0)
        hazy_frame = (hazy_frame * 255).astype(np.uint8)
        return hazy_frame, transmittance


# ----------------------
# 选择兼容的视频编码
# ----------------------
def get_compatible_fourcc():
    """返回当前系统/OpenCV版本兼容的编码"""
    codecs = [
        ('XVID', cv2.VideoWriter_fourcc(*'XVID')),
        ('MP4V', cv2.VideoWriter_fourcc(*'mp4v')),
        ('AVC1', cv2.VideoWriter_fourcc(*'avc1')),
        ('H264', cv2.VideoWriter_fourcc(*'H264'))
    ]

    test_writer = None
    test_path = os.path.join(os.path.dirname(OUTPUT_VIDEO_PATH), "test_codec.mp4")
    for codec_name, fourcc in codecs:
        try:
            test_writer = cv2.VideoWriter(test_path, fourcc, 25.0, (640, 480))
            if test_writer.isOpened():
                test_writer.release()
                if os.path.exists(test_path):
                    os.remove(test_path)
                print(f"Using compatible codec: {codec_name}")
                return fourcc, codec_name
        except:
            continue
        finally:
            if test_writer:
                test_writer.release()

    print("Warning: No compatible codec found, using default")
    return cv2.VideoWriter_fourcc(*'mp4v'), "MP4V"


# ----------------------
# 主处理函数
# ----------------------
def process_video_with_nonuniform_haze():
    set_console_encoding()
    print("\n" + "=" * 60)
    print("非均匀烟雾效果生成器")
    print("=" * 60)
    print(f"烟雾参数:")
    print(f"  基础密度: {BASE_DENSITY}")
    print(f"  透射率范围: {MIN_TRANSMITTANCE:.2f} - {MAX_TRANSMITTANCE:.2f}")
    print(f"  烟雾区域数: {SMOKE_REGIONS}")
    print(f"  浓度变化度: {SMOKE_VARIABILITY}")
    print(f"  动态烟雾: {DYNAMIC_SMOKE}")
    print("=" * 60)

    try:
        pre_check()
    except Exception as e:
        print(f"Pre-check failed: {e}")
        return

    # 打开视频
    cap = cv2.VideoCapture(INPUT_VIDEO_PATH)
    if not cap.isOpened():
        print(f"Failed to initialize video capture: Cannot open video")
        return

    # 获取视频参数
    fps_raw = cap.get(cv2.CAP_PROP_FPS)
    fps = round(fps_raw) if fps_raw > 0 else 25
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if fps <= 0 or width <= 0 or height <= 0:
        print(f"Abnormal video info: fps={fps}, width={width}, height={height}")
        cap.release()
        return

    print(f"视频信息:")
    print(f"  分辨率: {width} × {height}")
    print(f"  帧率: {fps} FPS")
    print(f"  总帧数: {total_frames}")
    print(f"  烟雾起始帧: {START_FRAME}")
    print("=" * 60)

    if total_frames <= START_FRAME:
        print(f"警告: 总帧数({total_frames}) ≤ 烟雾起始帧({START_FRAME})，所有帧都将添加烟雾")

    # 选择编码
    fourcc, codec_name = get_compatible_fourcc()

    # 初始化VideoWriter
    out = None
    try:
        output_path = OUTPUT_VIDEO_PATH
        if codec_name == "XVID":
            output_path = OUTPUT_VIDEO_PATH.replace(".mp4", ".avi")
            print(f"XVID编码已选择，输出格式改为AVI: {output_path}")

        out = cv2.VideoWriter(
            output_path,
            fourcc,
            fps,
            (width, height),
            isColor=True
        )

        if not out.isOpened():
            print(f"Failed to initialize video writer with codec {codec_name}")
            cap.release()
            return
        print(f"视频写入器初始化成功 (编码: {codec_name})")
        print(f"输出路径: {output_path}")
    except Exception as e:
        print(f"Failed to initialize video writer: {e}")
        cap.release()
        return

    # 创建显示窗口
    cv2.namedWindow('Nonuniform Smoke Effect', cv2.WINDOW_NORMAL)
    cv2.resizeWindow('Nonuniform Smoke Effect', width // 2, height // 2)

    # 用于显示烟雾浓度的颜色映射
    smoke_density_window = "Smoke Density Map"
    cv2.namedWindow(smoke_density_window, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(smoke_density_window, width // 2, height // 2)

    # 逐帧处理
    frame_count = 0
    start_time = time.time()
    success_frames = 0

    # 烟雾参数动画
    smoke_params = {
        'base_density': BASE_DENSITY,
        'variability': SMOKE_VARIABILITY,
        'movement_speed': SMOKE_MOVEMENT
    }

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print(f"\n视频读取完成，总处理帧数: {frame_count}")
                break

            # 进度显示
            if frame_count % 5 == 0:
                progress = (frame_count / total_frames) * 100 if total_frames > 0 else 0
                elapsed_time = time.time() - start_time
                if frame_count > 0:
                    remaining_time = elapsed_time / frame_count * (total_frames - frame_count)
                else:
                    remaining_time = 0

                print(f"进度: {frame_count}/{total_frames} ({progress:.1f}%) | "
                      f"已用时间: {elapsed_time:.0f}s | 剩余时间: {remaining_time:.0f}s", end='\r')

            # 添加非均匀烟雾（从指定帧开始）
            if frame_count >= START_FRAME:
                # 动态调整烟雾参数（随时间变化）
                if DYNAMIC_SMOKE:
                    # 基础密度轻微波动
                    smoke_params['base_density'] = BASE_DENSITY + 0.1 * np.sin(frame_count * 0.01)
                    # 变化程度周期性变化
                    smoke_params['variability'] = SMOKE_VARIABILITY + 0.2 * np.sin(frame_count * 0.02)

                try:
                    hazy_frame, transmittance_map = add_nonuniform_haze_to_frame(
                        frame, frame_count
                    )

                    # 计算并显示烟雾统计信息
                    avg_transmittance = np.mean(transmittance_map)
                    min_transmittance = np.min(transmittance_map)
                    max_transmittance = np.max(transmittance_map)

                    # 在帧上显示烟雾信息
                    info_text = [
                        f"Frame: {frame_count}/{total_frames}",
                        f"Smoke Density: {1 - avg_transmittance:.2f}",
                        f"Min Trans: {min_transmittance:.2f}",
                        f"Max Trans: {max_transmittance:.2f}"
                    ]

                    for i, text in enumerate(info_text):
                        y_pos = 30 + i * 25
                        cv2.putText(hazy_frame, text, (10, y_pos),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

                    # 创建烟雾密度可视化图（热力图）
                    density_map = 1 - transmittance_map  # 转换为密度
                    density_map_normalized = (density_map * 255).astype(np.uint8)
                    density_colormap = cv2.applyColorMap(density_map_normalized, cv2.COLORMAP_HOT)

                    # 在密度图上添加刻度
                    cv2.putText(density_colormap, "Low", (10, 30),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                    cv2.putText(density_colormap, "High", (width - 80, 30),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

                except Exception as e:
                    print(f"\n帧 {frame_count} 烟雾处理失败: {e}")
                    hazy_frame = frame
                    density_colormap = np.zeros((height, width, 3), dtype=np.uint8)
            else:
                hazy_frame = frame
                density_colormap = np.zeros((height, width, 3), dtype=np.uint8)
                cv2.putText(hazy_frame, f"Pre-smoke Frame {frame_count}",
                            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

            # 写入输出视频
            if out.isOpened():
                out.write(hazy_frame)
                success_frames += 1

            # 显示处理结果
            cv2.imshow('Nonuniform Smoke Effect', hazy_frame)
            cv2.imshow(smoke_density_window, density_colormap)

            # 检查按键
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                print("\n用户中断处理")
                break
            elif key == ord('p'):
                print("\n暂停，按任意键继续...")
                cv2.waitKey(0)
            elif key == ord('s'):
                # 保存当前帧快照
                timestamp = time.strftime("%Y%m%d_%H%M%S")
                snapshot_path = os.path.join(
                    os.path.dirname(output_path),
                    f"smoke_snapshot_{timestamp}.jpg"
                )
                cv2.imwrite(snapshot_path, hazy_frame)
                print(f"\n快照已保存: {snapshot_path}")

            frame_count += 1

    except KeyboardInterrupt:
        print("\n\n处理被用户中断")
    except Exception as e:
        print(f"\n帧处理过程中发生错误: {e}")
    finally:
        # 释放资源
        if out:
            out.release()
        cap.release()
        cv2.destroyAllWindows()
        print(f"\n资源已释放")

    # 最终统计
    total_time = time.time() - start_time
    print(f"\n" + "=" * 60)
    print("处理完成!")
    print("=" * 60)
    print(f"总处理帧数: {frame_count}")
    print(f"成功写入帧数: {success_frames}")
    print(f"总耗时: {total_time:.1f}秒")
    print(f"平均帧率: {frame_count / total_time:.1f} FPS")
    print(f"输出视频: {output_path}")

    # 验证输出文件
    if os.path.exists(output_path):
        file_size = os.path.getsize(output_path) / (1024 * 1024)  # MB
        print(f"输出文件大小: {file_size:.2f} MB")
        if file_size < 0.1:
            print("警告: 输出文件过小，可能已损坏!")
        else:
            print("✓ 输出文件生成成功")
    else:
        print("✗ 错误: 输出文件未生成!")


# ----------------------
# 执行入口
# ----------------------
if __name__ == "__main__":
    try:
        process_video_with_nonuniform_haze()
    except KeyboardInterrupt:
        print("\n\n程序被用户中断")
    except Exception as e:
        print(f"\n程序执行失败: {type(e).__name__} - {e}")