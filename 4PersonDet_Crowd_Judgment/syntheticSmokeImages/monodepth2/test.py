import cv2
import numpy as np
import torch
from PIL import Image
import sys
# 解决monodepth2导入问题（如果报错，取消下面2行注释）
# sys.path.append("./monodepth2")
from networks import ResnetEncoder, DepthDecoder

# ----------------------
# 全局配置（仅保留模型要求的输入尺寸，不再强制原图缩放）
# ----------------------
MODEL_INPUT_SIZE = (640, 192)  # monodepth2模型训练的固定输入尺寸（宽, 高）
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ----------------------
# 1. 模型初始化（保持不变，匹配monodepth2参数）
# ----------------------
encoder_path = "models/mono_640x192/encoder.pth"
decoder_path = "models/mono_640x192/depth.pth"

# 加载编码器和解码器
encoder = ResnetEncoder(18, False).to(device)
decoder = DepthDecoder(num_ch_enc=encoder.num_ch_enc, scales=[0]).to(device)

# 加载预训练权重（忽略权重不匹配警告，不影响运行）
encoder.load_state_dict(torch.load(encoder_path, map_location=device), strict=False)
decoder.load_state_dict(torch.load(decoder_path, map_location=device), strict=False)
encoder.eval()
decoder.eval()


# ----------------------
# 2. 生成模型输入的临时图（仅用于模型预测，不改变原图）
# ----------------------
def prepare_model_input(img_path, temp_save_path):
    """
    生成模型所需的640x192临时图（仅用于预测深度），原图保持不变
    :param img_path: 原始图像路径
    :param temp_save_path: 模型输入临时图的保存路径
    :return: 原始图像尺寸 (H, W)、临时图路径
    """
    # 读取原图并记录原始尺寸（H, W）
    img_original = Image.open(img_path).convert("RGB")
    original_size = img_original.size[::-1]  # PIL的size是(W,H)，转成cv2的(H,W)

    # 生成模型需要的640x192临时图（仅用于输入模型）
    img_model_input = img_original.resize(MODEL_INPUT_SIZE, Image.LANCZOS)
    img_model_input.save(temp_save_path)
    print(f"模型输入临时图（{MODEL_INPUT_SIZE}）已保存至：{temp_save_path}")
    print(f"原始图像尺寸为：{original_size}（高度{original_size[0]}, 宽度{original_size[1]}）")
    return original_size, temp_save_path


# ----------------------
# 3. 图像预处理函数（仅处理模型输入的临时图）
# ----------------------
def preprocess_model_input(img_path):
    """预处理模型输入的640x192临时图，适配模型输入"""
    img = Image.open(img_path).convert("RGB")
    # 确认临时图尺寸是模型要求的640x192
    assert img.size == MODEL_INPUT_SIZE, f"模型输入图需为{MODEL_INPUT_SIZE}，当前为{img.size}"

    img = np.array(img).astype(np.float32) / 255.0
    img = torch.from_numpy(img.transpose(2, 0, 1)).unsqueeze(0).to(device)  # (HWC→CHW→BCHW)
    return img


# ----------------------
# 4. 深度图预测+恢复原始尺寸
# ----------------------
def predict_depth_and_restore_size(img_path, original_size):
    """
    预测深度图，并将640x192的深度图插值恢复到原始图像尺寸
    :param img_path: 模型输入的临时图路径
    :param original_size: 原始图像尺寸 (H, W)
    :return: 原始尺寸的深度图
    """
    # 预处理模型输入的640x192临时图
    input_img = preprocess_model_input(img_path)

    with torch.no_grad():
        features = encoder(input_img)
        outputs = decoder(features)
        depth_map_640x192 = outputs[("disp", 0)].squeeze().cpu().numpy()  # 模型输出640x192视差图

    # 视差图转深度图（640x192）
    depth_map_640x192 = 1.0 / depth_map_640x192
    depth_map_640x192 = (depth_map_640x192 - depth_map_640x192.min()) / (
                depth_map_640x192.max() - depth_map_640x192.min()) * 10.0

    # 核心：将640x192深度图插值恢复到原始图像尺寸（使用INTER_CUBIC保证精度）
    depth_map_original = cv2.resize(
        depth_map_640x192,
        (original_size[1], original_size[0]),  # cv2.resize参数是 (W, H)
        interpolation=cv2.INTER_CUBIC  # 三次插值，适合深度图的平滑缩放
    )

    # 保存原始尺寸的深度图
    cv2.imwrite("Testdata/depth_map_original_size.png", depth_map_original * 25.5)
    print(f"原始尺寸深度图已保存为 Testdata/depth_map_original_size.png（尺寸：{original_size}）")
    return depth_map_original


# ----------------------
# 5. 有雾图像合成（基于原始尺寸图像+原始尺寸深度图）
# ----------------------
def synthesize_hazy_image_original_size(img_path, depth_map_original):
    """
    基于原始尺寸的图像和深度图合成有雾图像，保持原始尺寸
    :param img_path: 原始图像路径
    :param depth_map_original: 原始尺寸的深度图
    """
    # 读取原始尺寸的图像（不再缩放）
    J = cv2.imread(img_path).astype(np.float32) / 255.0
    # 验证尺寸匹配：原始图像 (H,W,3) ↔ 深度图 (H,W)
    assert J.shape[:2] == depth_map_original.shape, \
        f"原始图像尺寸{J.shape[:2]}与深度图尺寸{depth_map_original.shape}不匹配"

    # 论文参数：β∈[0.01,0.1]（浓雾），A∈[0.7,1.0]
    beta = 0.5
    A = 0.85

    # 计算透射图（原始尺寸）
    transmittance_map = np.exp(-beta * depth_map_original)
    transmittance_map = np.clip(transmittance_map, 0.1, 0.9)

    # 保存原始尺寸的透射图
    cv2.imwrite("Testdata/transmittance_map_original_size.png", transmittance_map * 255)
    print(f"原始尺寸透射图已保存为 Testdata/transmittance_map_original_size.png（尺寸：{J.shape[:2]}）")

    # 合成原始尺寸的有雾图像
    hazy_img = J * transmittance_map[..., np.newaxis] + A * (1 - transmittance_map[..., np.newaxis])
    hazy_img = np.clip(hazy_img, 0.0, 1.0)

    # 保存原始尺寸的有雾图像
    cv2.imwrite("Testdata/hazy_img_original_size.png", hazy_img * 255)
    print(f"原始尺寸有雾图像已保存为 Testdata/hazy_img_original_size.png（尺寸：{J.shape[:2]}）")


# ----------------------
# 主函数（执行流程）
# ----------------------
if __name__ == "__main__":
    # 原始图像路径（保持不变）
    input_img_path = "Testdata/PartB_01582.jpg"
    # 模型输入临时图路径（仅用于预测，不影响原图）
    temp_model_input_path = "Testdata/temp_model_input_640x192.jpg"

    # 步骤1：生成模型输入临时图，记录原始尺寸（原图不缩放）
    original_size, temp_path = prepare_model_input(input_img_path, temp_model_input_path)

    # 步骤2：预测深度图，并恢复到原始尺寸
    depth_map_original = predict_depth_and_restore_size(temp_path, original_size)

    # 步骤3：基于原始尺寸的图像和深度图合成有雾图像
    synthesize_hazy_image_original_size(input_img_path, depth_map_original)

    print("\n流程完成！所有生成文件均保持原始图像尺寸：")
    print(f"- 原始图像：{input_img_path}（尺寸{original_size}）")
    print(f"- Testdata/depth_map_original_size.png（原始尺寸深度图）")
    print(f"- Testdata/transmittance_map_original_size.png（原始尺寸透射图）")
    print(f"- Testdata/hazy_img_original_size.png（原始尺寸有雾图像）")
    print(f"- 临时文件：{temp_model_input_path}（模型输入用，可按需删除）")