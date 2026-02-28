#批量生成烟雾图像

import cv2
import numpy as np
import torch
from PIL import Image
import sys
import os  # 新增：用于文件/文件夹操作
import warnings

warnings.filterwarnings('ignore')  # 忽略权重不匹配等非关键警告

# 解决monodepth2导入问题（如果报错，取消下面2行注释）
# sys.path.append("./monodepth2")
from networks import ResnetEncoder, DepthDecoder

# ----------------------
# 全局配置（新增批量处理路径配置）
# ----------------------
MODEL_INPUT_SIZE = (640, 192)  # monodepth2模型训练的固定输入尺寸（宽, 高）
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 批量处理路径配置（请根据你的需求修改这3行！）
INPUT_FOLDER = "assets/SCUT_HEAD/JPEGImages"  # 存放待处理JPG图片的文件夹
OUTPUT_FOLDER = "assets/SCUT_HEAD/HazyImages"  # 保存有雾图像的新文件夹
TEMP_MODEL_INPUT = "./Testdata/temp_model_input_640x192.jpg"  # 临时模型输入图（复用，处理完自动删除）

# ----------------------
# 1. 模型初始化（保持不变）
# ----------------------
encoder_path = "models/mono_640x192/encoder.pth"
decoder_path = "models/mono_640x192/depth.pth"

# 加载编码器和解码器
encoder = ResnetEncoder(18, False).to(device)
decoder = DepthDecoder(num_ch_enc=encoder.num_ch_enc, scales=[0]).to(device)

# 加载预训练权重（忽略权重不匹配警告）
encoder.load_state_dict(torch.load(encoder_path, map_location=device), strict=False)
decoder.load_state_dict(torch.load(decoder_path, map_location=device), strict=False)
encoder.eval()
decoder.eval()


# ----------------------
# 2. 生成模型输入的临时图（复用临时文件，避免冗余）
# ----------------------
def prepare_model_input(img_path, temp_save_path):
    """生成模型所需的640x192临时图，返回原始图像尺寸"""
    img_original = Image.open(img_path).convert("RGB")
    original_size = img_original.size[::-1]  # PIL(W,H) → cv2(H,W)

    # 生成模型输入临时图（覆盖复用，减少文件冗余）
    img_model_input = img_original.resize(MODEL_INPUT_SIZE, Image.LANCZOS)
    img_model_input.save(temp_save_path)
    return original_size, temp_save_path


# ----------------------
# 3. 图像预处理函数（保持不变）
# ----------------------
def preprocess_model_input(img_path):
    """预处理模型输入的640x192临时图"""
    img = Image.open(img_path).convert("RGB")
    assert img.size == MODEL_INPUT_SIZE, f"模型输入图需为{MODEL_INPUT_SIZE}，当前为{img.size}"

    img = np.array(img).astype(np.float32) / 255.0
    img = torch.from_numpy(img.transpose(2, 0, 1)).unsqueeze(0).to(device)
    return img


# ----------------------
# 4. 深度图预测+恢复原始尺寸（不保存深度图，仅返回数据）
# ----------------------
def predict_depth_and_restore_size(img_path, original_size):
    """预测深度图并恢复到原始尺寸，仅返回数据不保存文件"""
    input_img = preprocess_model_input(img_path)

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
    return depth_map_original  # 仅返回数据，不保存深度图文件


# ----------------------
# 5. 有雾图像合成（仅保存有雾图像到指定文件夹，保留原命名）
# ----------------------
def synthesize_hazy_image_original_size(img_path, depth_map_original, output_folder):
    """合成有雾图像，保存到指定文件夹，文件名与原图一致"""
    # 读取原始尺寸图像
    J = cv2.imread(img_path).astype(np.float32) / 255.0
    assert J.shape[:2] == depth_map_original.shape, \
        f"原始图像尺寸{J.shape[:2]}与深度图尺寸{depth_map_original.shape}不匹配"

    # 有雾图像合成参数
    beta = 0.5
    A = 0.85

    # 计算透射率（不保存透射图）
    transmittance_map = np.exp(-beta * depth_map_original)
    transmittance_map = np.clip(transmittance_map, 0.1, 0.9)

    # 合成有雾图像
    hazy_img = J * transmittance_map[..., np.newaxis] + A * (1 - transmittance_map[..., np.newaxis])
    hazy_img = np.clip(hazy_img, 0.0, 1.0)

    # 获取原图文件名（保留原命名）
    img_filename = os.path.basename(img_path)
    # 拼接输出路径
    output_path = os.path.join(output_folder, img_filename)
    # 保存有雾图像（原始尺寸）
    cv2.imwrite(output_path, hazy_img * 255)
    print(f"有雾图像已保存：{output_path}")


# ----------------------
# 6. 批量处理主函数
# ----------------------
def batch_process_images(input_folder, output_folder, temp_model_input):
    """
    批量处理文件夹内所有JPG图片
    :param input_folder: 输入图片文件夹
    :param output_folder: 输出有雾图像文件夹
    :param temp_model_input: 模型输入临时图路径
    """
    # 创建输出文件夹（如果不存在）
    os.makedirs(output_folder, exist_ok=True)
    print(f"输出文件夹已准备：{output_folder}")

    # 获取文件夹内所有JPG文件（区分大小写，兼容.jpg/.JPG）
    img_extensions = ('.jpg', '.JPG')
    img_files = [f for f in os.listdir(input_folder) if f.endswith(img_extensions)]

    if not img_files:
        print("输入文件夹中未找到JPG格式图片！")
        return

    # 遍历处理每张图片
    total = len(img_files)
    print(f"\n开始批量处理，共{total}张图片：")
    for idx, img_file in enumerate(img_files, 1):
        img_path = os.path.join(input_folder, img_file)
        print(f"\n[{idx}/{total}] 处理图片：{img_path}")

        try:
            # 步骤1：生成模型输入临时图，获取原始尺寸
            original_size, temp_path = prepare_model_input(img_path, temp_model_input)

            # 步骤2：预测深度图（仅返回数据，不保存）
            depth_map_original = predict_depth_and_restore_size(temp_path, original_size)

            # 步骤3：合成并保存有雾图像（仅保留这一步的输出）
            synthesize_hazy_image_original_size(img_path, depth_map_original, output_folder)

        except Exception as e:
            print(f"处理{img_file}失败：{str(e)}")
            continue

    # 处理完成后删除临时文件
    if os.path.exists(temp_model_input):
        os.remove(temp_model_input)
        print(f"\n清理临时文件：{temp_model_input}")

    print(f"\n批量处理完成！所有有雾图像已保存至：{output_folder}")


# ----------------------
# 执行入口
# ----------------------
if __name__ == "__main__":
    # 执行批量处理
    batch_process_images(INPUT_FOLDER, OUTPUT_FOLDER, TEMP_MODEL_INPUT)