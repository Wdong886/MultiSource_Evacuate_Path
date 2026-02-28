import cv2
import os


def video_to_frames(video_path, output_dir, frame_interval=1, frame_format="jpg", roi=None):
    """
    将视频按帧截取并保存（含整帧+指定区域局部图像）

    参数：
        video_path (str): 输入视频的路径（MP4格式）
        output_dir (str): 帧保存的根目录
        frame_interval (int): 帧间隔（每隔多少帧保存一次，默认1即保存所有帧）
        frame_format (str): 保存的图片格式（jpg/png，默认jpg）
        roi (tuple): 感兴趣区域坐标 (x, y, width, height)，None则不截取局部区域
    """
    # 创建根目录及子目录（整帧/局部区域）
    full_frame_dir = os.path.join(output_dir, "full_frames")
    roi_dir = os.path.join(output_dir, "roi_frames") if roi else None
    os.makedirs(full_frame_dir, exist_ok=True)
    if roi_dir:
        os.makedirs(roi_dir, exist_ok=True)

    # 打开视频文件
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"错误：无法打开视频文件 {video_path}")
        return

    # 获取视频的基本信息
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"视频信息：帧率={fps}, 总帧数={total_frames}, 分辨率={frame_width}x{frame_height}")

    # 检查ROI是否合法（避免超出图像范围）
    if roi:
        x, y, w, h = roi
        if x + w > frame_width or y + h > frame_height:
            print(f"警告：ROI超出图像范围！图像尺寸{frame_width}x{frame_height}，ROI为{roi}")
            print("自动调整ROI至图像边界内...")
            x = max(0, min(x, frame_width - 1))
            y = max(0, min(y, frame_height - 1))
            w = min(w, frame_width - x)
            h = min(h, frame_height - y)
            roi = (x, y, w, h)
            print(f"调整后ROI：{roi}")

    frame_count = 0  # 已读取的帧数
    saved_count = 0  # 已保存的帧数

    # 逐帧读取视频
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # 按间隔保存帧
        if frame_count % frame_interval == 0:
            # 保存整帧图像
            full_frame_filename = os.path.join(full_frame_dir, f"frame_{saved_count:05d}.{frame_format}")
            cv2.imwrite(full_frame_filename, frame)

            # 保存局部区域图像（若指定ROI）
            if roi:
                x, y, w, h = roi
                roi_frame = frame[y:y+h, x:x+w]  # 截取ROI区域
                roi_filename = os.path.join(roi_dir, f"roi_frame_{saved_count:05d}.{frame_format}")
                cv2.imwrite(roi_filename, roi_frame)

            saved_count += 1

        frame_count += 1

        # 实时打印进度
        if frame_count % 100 == 0:
            print(f"进度：已处理 {frame_count}/{total_frames} 帧，已保存 {saved_count} 帧")

    # 释放资源
    cap.release()
    cv2.destroyAllWindows()

    print(f"\n截取完成！")
    print(f"- 整帧图像保存至：{full_frame_dir}（共{saved_count}帧）")
    if roi_dir:
        print(f"- 局部区域图像保存至：{roi_dir}（共{saved_count}帧）")


# -------------------------- 配置参数 --------------------------
VIDEO_PATH = "23.mp4"  # 你的视频路径
OUTPUT_DIR = "video_frames"  # 根输出目录
FRAME_INTERVAL = 10  # 每10帧保存一次
FRAME_FORMAT = "jpg"  # 保存格式
# 感兴趣区域 (x, y, width, height) → 例如截取图像中(100, 50)位置开始，宽200、高150的区域
ROI = (950, 400, 300, 150)  # 设置为None则不截取局部区域
# ---------------------------------------------------------------

if __name__ == "__main__":
    video_to_frames(VIDEO_PATH, OUTPUT_DIR, FRAME_INTERVAL, FRAME_FORMAT, roi=ROI)