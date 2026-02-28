import cv2
import os

# ===================== 【修改这里：你的彩色融合图路径】 =====================
COLOR_IMG_PATH = "video_frames/merge_result/weight_merge_img23.jpg"  # 已保存的彩色融合图路径
SAVE_DIR = "video_frames/merge_result"
# ==============================================================================

# 读取彩色融合图
color_img = cv2.imread(COLOR_IMG_PATH)

if color_img is None:
    print(f"❌ 错误：无法读取 {COLOR_IMG_PATH}，检查路径是否正确！")
else:
    # 核心转换：彩色 → 灰度
    gray_img = cv2.cvtColor(color_img, cv2.COLOR_BGR2GRAY)
    # 保存灰度图
    gray_save_path = os.path.join(SAVE_DIR, "img23.jpg")
    cv2.imwrite(gray_save_path, gray_img)
    print(f"🎉 单独转换完成！灰度图已保存：{gray_save_path}")