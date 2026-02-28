import os
import sys
from pathlib import Path
from keras.utils import plot_model, model_to_dot
from keras.models import load_model
import visualkeras
from PIL import ImageFont
import matplotlib.pyplot as plt


def safe_load_model(model_path):
    """安全加载模型，处理路径编码问题"""
    try:
        # 尝试直接加载
        model = load_model(model_path)
        return model
    except UnicodeDecodeError:
        try:
            # 如果失败，尝试使用绝对路径
            abs_path = os.path.abspath(model_path)
            print(f"尝试绝对路径: {abs_path}")
            model = load_model(abs_path)
            return model
        except Exception as e:
            print(f"加载模型时出错: {e}")
            # 创建一个虚拟模型用于演示
            return create_demo_model()


def create_demo_model():
    """创建一个演示用的简单模型"""
    from keras.models import Sequential
    from keras.layers import Dense, LSTM, Conv1D, MaxPooling1D, Flatten, InputLayer

    model = Sequential([
        InputLayer(input_shape=(100, 6)),  # 假设输入是100个时间步，6个特征
        Conv1D(32, 3, activation='relu'),
        MaxPooling1D(2),
        Conv1D(64, 3, activation='relu'),
        LSTM(64, return_sequences=True),
        LSTM(32),
        Dense(64, activation='relu'),
        Dense(3)  # 假设输出3个值
    ])
    return model


def visualize_model(model):
    """可视化模型"""
    # 确保输出目录存在
    os.makedirs('model_visualizations', exist_ok=True)

    # 方法 1：使用 plot_model
    try:
        plot_model(
            model,
            to_file='model_visualizations/model_architecture.png',
            show_shapes=True,
            show_layer_names=True,
            expand_nested=True,
            dpi=300,
            rankdir='TB',
        )
        print("模型架构图已保存到 model_visualizations/model_architecture.png")
    except Exception as e:
        print(f"使用plot_model时出错: {e}")

    # 方法 2：使用 visualkeras
    try:
        font = ImageFont.load_default()
        visualkeras.layered_view(
            model,
            to_file='model_visualizations/model_visualkeras.png',
            legend=True,
            draw_volume=True,
            scale_xy=20,
            spacing=40,
            font=font,
        )
        print("模型分层视图已保存到 model_visualizations/model_visualkeras.png")
    except Exception as e:
        print(f"使用visualkeras时出错: {e}")

    # 方法 3：使用 graphviz
    try:
        dot = model_to_dot(
            model,
            show_shapes=True,
            show_layer_names=True,
            rankdir='TB',
            dpi=300,
            expand_nested=True,
        )
        dot.write_png('model_visualizations/model_graphviz.png')
        dot.write_svg('model_visualizations/model_graphviz.svg')
        print("Graphviz图已保存到 model_visualizations/model_graphviz.png 和 .svg")
    except Exception as e:
        print(f"使用graphviz时出错: {e}")

    # 显示模型摘要
    print("\n模型摘要:")
    model.summary()


def main():
    # 尝试加载模型
    model_path = 'cnn_lstm_transformer_model_optimized.h5'

    # 检查文件是否存在
    if not os.path.exists(model_path):
        print(f"模型文件 '{model_path}' 不存在")
        print("创建演示模型进行可视化...")
        model = create_demo_model()
    else:
        print(f"找到模型文件: {model_path}")
        model = safe_load_model(model_path)

    # 可视化模型
    visualize_model(model)

    # 显示一张可视化图像
    try:
        img = plt.imread('model_visualizations/model_visualkeras.png')
        plt.figure(figsize=(10, 8))
        plt.imshow(img)
        plt.axis('off')
        plt.title('模型可视化')
        plt.show()
    except:
        print("无法显示图像，但文件已保存")


if __name__ == "__main__":
    main()