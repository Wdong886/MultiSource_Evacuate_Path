import cv2
import numpy as np
import noise  # 需安装：pip install noise

def add_fire_smoke_low_concentration(img_path, smoke_strength=0.2, color_bias=[220,210,200]):
    """
    为清晰图像添加低浓度火灾烟雾效果
    :param img_path: 输入图像路径
    :param smoke_strength: 烟雾强度（0.1~0.3为低浓度）
    :param color_bias: 大气光颜色（火灾烟雾偏黄灰）
    :return: 带烟雾的图像
    """
    # 1. 读取图像并预处理
    img = cv2.imread(img_path).astype(np.float32) / 255.0
    h, w, c = img.shape

    # 2. 生成Perlin噪声（烟雾纹理）
    scale = 100.0  # 噪声尺度，越大烟雾越平滑
    octaves = 10    # 噪声层数，低浓度取小值
    persistence = 0.5
    lacunarity = 2.0
    smoke_texture = np.zeros((h, w))
    for i in range(h):
        for j in range(w):
            smoke_texture[i][j] = noise.pnoise2(i / scale, j / scale,
                                               octaves=octaves,
                                               persistence=persistence,
                                               lacunarity=lacunarity,
                                               repeatx=w, repeaty=h, base=0)
    # 归一化噪声纹理到[0,1]
    smoke_texture = (smoke_texture - np.min(smoke_texture)) / (np.max(smoke_texture) - np.min(smoke_texture))
    # 平滑滤波，消除噪声块
    smoke_texture = cv2.GaussianBlur(smoke_texture.reshape(h, w, 1), (5, 5), 0)

    # 3. 计算透射率t(x)（低浓度烟雾t(x)接近1）
    t = 1 - smoke_strength * smoke_texture
    t = np.clip(t, 0.7, 1.0)  # 低浓度限制透射率下限为0.7

    # 4. 设定大气光A（归一化到[0,1]）
    A = np.array(color_bias).astype(np.float32) / 255.0

    # 5. 代入改进的大气散射模型（加入吸收项，低浓度吸收系数取0.2）
    alpha = 0.2
    d = smoke_texture  # 相对距离与烟雾浓度正相关
    absorption_term = np.exp(-alpha * d)
    # 逐通道计算
    img_smoke = np.zeros_like(img)
    for i in range(c):
        img_smoke[:, :, i] = img[:, :, i] * t * absorption_term + A[i] * (1 - t)

    # 6. 后处理：调整对比度和亮度
    img_smoke = cv2.convertScaleAbs(img_smoke * 255, alpha=0.9, beta=5)  # alpha=对比度，beta=亮度

    return img_smoke

# 测试代码
if __name__ == "__main__":
    input_img = r"C:\Users\wdong\Desktop\1\2.jpg"  # 替换为你的清晰图像路径
    output_img = r"C:\Users\wdong\Desktop\1\22_low_concentration.jpg"
    smoke_img = add_fire_smoke_low_concentration(input_img, smoke_strength=15)
    cv2.imwrite(output_img, smoke_img)
    cv2.imshow("Low Concentration Fire Smoke", smoke_img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()