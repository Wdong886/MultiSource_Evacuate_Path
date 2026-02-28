import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import os
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import argparse


class ImageSimilarity:
    def __init__(self, device='auto'):
        """
        初始化图像相似度检测器

        Args:
            device: 使用的设备，'auto'为自动选择
        """
        if device == 'auto':
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)

        print(f"使用设备: {self.device}")

        # 加载预训练的ResNet50模型
        self.model = models.resnet50(pretrained=True)
        # 移除最后的全连接层，使用倒数第二层作为特征提取器
        self.model = nn.Sequential(*list(self.model.children())[:-1])
        self.model.eval()
        self.model.to(self.device)

        # 定义图像预处理
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

    def extract_features(self, image_path):
        """
        从图像中提取特征

        Args:
            image_path: 图像路径

        Returns:
            numpy array: 图像特征向量
        """
        try:
            # 加载并预处理图像
            image = Image.open(image_path).convert('RGB')
            image_tensor = self.transform(image).unsqueeze(0).to(self.device)

            # 提取特征
            with torch.no_grad():
                features = self.model(image_tensor)

            # 展平特征向量
            features = features.squeeze().cpu().numpy()
            return features

        except Exception as e:
            print(f"处理图像 {image_path} 时出错: {e}")
            return None

    def find_most_similar(self, query_image_path, folder_path):
        """
        找到与查询图像最相似的图像

        Args:
            query_image_path: 查询图像路径
            folder_path: 包含候选图像的文件夹路径

        Returns:
            tuple: (最相似图像路径, 相似度分数, 所有图像的相似度结果)
        """
        print("正在提取查询图像特征...")
        # 提取查询图像特征
        query_features = self.extract_features(query_image_path)
        if query_features is None:
            raise ValueError(f"无法提取查询图像特征: {query_image_path}")

        # 获取文件夹中的所有jpg图像
        image_files = [f for f in os.listdir(folder_path)
                       if f.lower().endswith('.jpg')]

        if not image_files:
            raise ValueError(f"在文件夹 {folder_path} 中未找到jpg图像")

        print(f"找到 {len(image_files)} 张候选图像")

        # 存储所有图像的特征和路径
        all_features = []
        all_paths = []

        print("正在提取候选图像特征...")
        for i, image_file in enumerate(image_files):
            image_path = os.path.join(folder_path, image_file)
            features = self.extract_features(image_path)

            if features is not None:
                all_features.append(features)
                all_paths.append(image_path)

            if (i + 1) % 10 == 0:
                print(f"已处理 {i + 1}/{len(image_files)} 张图像")

        if not all_features:
            raise ValueError("无法从任何候选图像中提取特征")

        print("正在计算相似度...")
        # 计算余弦相似度
        query_features = query_features.reshape(1, -1)
        all_features = np.array(all_features)

        similarities = cosine_similarity(query_features, all_features)[0]

        # 找到最相似的图像
        max_similarity_idx = np.argmax(similarities)
        most_similar_path = all_paths[max_similarity_idx]
        max_similarity = similarities[max_similarity_idx]

        # 创建包含所有结果的数据
        results = []
        for path, similarity in zip(all_paths, similarities):
            results.append({
                'image_path': path,
                'similarity': similarity
            })

        # 按相似度排序
        results.sort(key=lambda x: x['similarity'], reverse=True)

        return most_similar_path, max_similarity, results


def main():
    parser = argparse.ArgumentParser(description='基于ResNet50的图像相似度检索')
    parser.add_argument('--query', type=str, required=True,
                        help='查询图像路径')
    parser.add_argument('--folder', type=str, required=True,
                        help='包含候选图像的文件夹路径')
    parser.add_argument('--top_k', type=int, default=5,
                        help='显示前K个最相似的结果')
    parser.add_argument('--device', type=str, default='auto',
                        help='计算设备: auto, cuda, cpu')

    args = parser.parse_args()

    # 验证输入
    if not os.path.exists(args.query):
        print(f"错误: 查询图像不存在: {args.query}")
        return

    if not os.path.exists(args.folder):
        print(f"错误: 文件夹不存在: {args.folder}")
        return

    # 创建相似度检测器
    similarity_detector = ImageSimilarity(device=args.device)

    try:
        # 找到最相似的图像
        most_similar, max_similarity, all_results = similarity_detector.find_most_similar(
            args.query, args.folder
        )

        print("\n" + "=" * 50)
        print("查询结果:")
        print(f"查询图像: {args.query}")
        print(f"最相似的图像: {most_similar}")
        print(f"相似度分数: {max_similarity:.4f}")
        print("=" * 50)

        # 显示前K个结果
        print(f"\n前 {args.top_k} 个最相似的结果:")
        print("-" * 60)
        for i, result in enumerate(all_results[:args.top_k]):
            print(f"{i + 1:2d}. {os.path.basename(result['image_path']):<30} 相似度: {result['similarity']:.4f}")

    except Exception as e:
        print(f"处理过程中出现错误: {e}")


# 如果直接运行脚本，使用示例
if __name__ == "__main__":
    # 如果直接运行而不使用命令行参数，可以在这里设置默认值
    import sys

    if len(sys.argv) == 1:
        # 示例用法
        query_image = "dataBase/Image/2.jpg"  # 替换为您的查询图像路径
        image_folder = "dataBase/Image"  # 替换为您的图像文件夹路径

        if os.path.exists(query_image) and os.path.exists(image_folder):
            # 设置命令行参数
            sys.argv = [
                'image_similarity.py',
                '--query', query_image,
                '--folder', image_folder,
                '--top_k', '5'
            ]
        else:
            print("请通过命令行参数指定图像路径:")
            print("python image_similarity.py --query <查询图像路径> --folder <图像文件夹路径>")
            sys.exit(1)

    main()