import cv2
import numpy as np
import torch
from PIL import Image
import sys
import os
import warnings

warnings.filterwarnings('ignore')  # 忽略权重不匹配等非关键警告

# 解决monodepth2导入问题（如果报错，取消下面2行注释）
# sys.path.append("./monodepth2")
from networks import ResnetEncoder, DepthDecoder

# ----------------------
# 全局配置（视频处理专用）
# ----------------------
MODEL_INPUT_SIZE = (640, 192)  # monodepth2模型训练的固定输入尺寸（宽, 高）
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 视频配置（请根据需求修改！）
INPUT_VIDEO_PATH = r"C:\Users\wdong\Desktop\1.mp4"  # 输入视频路径
OUTPUT_VIDEO_PATH = r"C:\Users\wdong\Desktop\output_hazy_video.mp4"  # 输出带烟雾视频路径
START_FRAME = 800  # 从第800帧开始添加烟雾（帧号从0开始计数）

# 烟雾合成参数（可调整）
BETA = 0.5  # 散射系数
A = 0.85  # 大气光强度

# ----------------------
# 1. 模型初始化（复用原有逻辑）
# ----------------------
encoder_path = "models/mono_640x192/encoder.pth"
decoder_path = "models/mono_640x192/depth.pth"

# 加载编码器和解码器
encoder = ResnetEncoder(18, False).to(device)
decoder = DepthDecoder(num_ch_enc=encoder.num_ch_enc, scales=[0]).to(device)

# 加载预训练权重
encoder.load_state_dict(torch.load(encoder_path, map_location=device), strict=False)
decoder.load_state_dict(torch.load(decoder_path, map_location=device), strict=False)
encoder.eval()
decoder.eval()


# ----------------------
# 2. 视频帧预处理（适配模型输入）
# ----------------------
def prepare_frame_for_model(frame):
    """
    处理视频帧为模型输入格式
    :param frame: 原始视频帧 (H,W,3) BGR格式
    :return: original_size (H,W), model_input_frame (640,192) RGB格式
    """
    # 转换BGR到RGB
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    original_size = frame_rgb.shape[:2]  # (H,W)

    # 调整尺寸为模型输入大小
    img_pil = Image.fromarray(frame_rgb)
    img_model_input = img_pil.resize(MODEL_INPUT_SIZE, Image.LANCZOS)
    model_input_frame = np.array(img_model_input)

    return original_size, model_input_frame


# ----------------------
# 3. 模型输入预处理（适配帧数据）
# ----------------------
def preprocess_frame(frame_rgb):
    """
    预处理模型输入帧
    :param frame_rgb: 640x192的RGB帧
    :return: 模型输入的tensor
    """
    assert frame_rgb.shape[:2] == (MODEL_INPUT_SIZE[1], MODEL_INPUT_SIZE[0]), \
        f"模型输入帧需为{MODEL_INPUT_SIZE}，当前为{frame_rgb.shape[:2]}"

    img = frame_rgb.astype(np.float32) / 255.0
    img = torch.from_numpy(img.transpose(2, 0, 1)).unsqueeze(0).to(device)
    return img


# ----------------------
# 4. 深度图预测（复用核心逻辑，适配帧数据）
# ----------------------
def predict_depth_for_frame(model_input_frame, original_size):
    """
    预测单帧深度图并恢复到原始尺寸
    :param model_input_frame: 640x192的RGB帧
    :param original_size: 原始帧尺寸 (H,W)
    :return: 原始尺寸的深度图
    """
    input_img = preprocess_frame(model_input_frame)

    with torch.no_grad():
        features = encoder(input_img)
        outputs = decoder(features)
        depth_map_640x192 = outputs[("disp", 0)].squeeze().cpu().numpy()

    # 视差图转深度图
    depth_map_640x192 = 1.0 / depth_map_640x192
    depth_map_640x192 = (depth_map_640x192 - depth_map_640x192.min()) / (
            depth_map_640x192.max() - depth_map_640x192.min()) * 10.0

    # 插值恢复到原始尺寸
    depth_map_original = cv2.resize(
        depth_map_640x192,
        (original_size[1], original_size[0]),
        interpolation=cv2.INTER_CUBIC
    )
    return depth_map_original


# ----------------------
# 5. 单帧添加烟雾效果
# ----------------------
def add_haze_to_frame(frame, depth_map):
    """
    给单帧添加烟雾效果
    :param frame: 原始视频帧 (H,W,3) BGR格式
    :param depth_map: 对应深度图 (H,W)
    :return: 带烟雾的帧 (H,W,3) BGR格式
    """
    # 归一化帧数据
    J = frame.astype(np.float32) / 255.0

    # 计算透射率
    transmittance_map = np.exp(-BETA * depth_map)
    transmittance_map = np.clip(transmittance_map, 0.1, 0.9)

    # 合成有雾图像
    hazy_img = J * transmittance_map[..., np.newaxis] + A * (1 - transmittance_map[..., np.newaxis])
    hazy_img = np.clip(hazy_img, 0.0, 1.0)

    # 转换回8位整数格式
    hazy_frame = (hazy_img * 255).astype(np.uint8)
    return hazy_frame


# ----------------------
# 6. 视频处理主函数
# ----------------------
def process_video():
    # 打开输入视频
    cap = cv2.VideoCapture(INPUT_VIDEO_PATH)
    if not cap.isOpened():
        raise ValueError(f"无法打开输入视频：{INPUT_VIDEO_PATH}")

    # 获取视频基本信息
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    print(f"视频信息：")
    print(f"  分辨率: {width}x{height}")
    print(f"  帧率: {fps}")
    print(f"  总帧数: {total_frames}")
    print(f"  从第{START_FRAME}帧开始添加烟雾")

    # 设置视频写入器（MP4编码）
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(OUTPUT_VIDEO_PATH, fourcc, fps, (width, height))
    if not out.isOpened():
        raise ValueError(f"无法创建输出视频写入器：{OUTPUT_VIDEO_PATH}")

    # 逐帧处理
    frame_count = 0
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break  # 视频读取完毕

            # 显示处理进度
            if frame_count % 100 == 0:
                print(f"处理进度：{frame_count}/{total_frames} 帧")

            # 处理逻辑：前800帧直接写入，之后添加烟雾
            if frame_count >= START_FRAME:
                try:
                    # 预处理帧用于模型输入
                    original_size, model_input_frame = prepare_frame_for_model(frame)

                    # 预测深度图
                    depth_map = predict_depth_for_frame(model_input_frame, original_size)

                    # 添加烟雾效果
                    frame = add_haze_to_frame(frame, depth_map)
                except Exception as e:
                    print(f"第{frame_count}帧处理失败，使用原始帧：{str(e)}")

            # 写入处理后的帧
            out.write(frame)
            frame_count += 1

    finally:
        # 释放资源
        cap.release()
        out.release()
        cv2.destroyAllWindows()

    print(f"\n视频处理完成！")
    print(f"输出视频保存至：{OUTPUT_VIDEO_PATH}")


# ----------------------
# 执行入口
# ----------------------
if __name__ == "__main__":
    # 检查模型文件是否存在
    if not os.path.exists(encoder_path):
        print(f"错误：编码器模型文件不存在 → {encoder_path}")
        sys.exit(1)
    if not os.path.exists(decoder_path):
        print(f"错误：解码器模型文件不存在 → {decoder_path}")
        sys.exit(1)

    # 执行视频处理
    process_video()