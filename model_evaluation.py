import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
import numpy as np
import os
from PIL import Image
import pandas as pd


class BreedModel(nn.Module):
    def __init__(self, num_classes):
        super(BreedModel, self).__init__()
        self.backbone = models.resnet50(weights='IMAGENET1K_V1')
        self.backbone.fc = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(2048, num_classes)
        )

    def forward(self, x):
        return self.backbone(x)


class ModelEvaluator:
    def __init__(self, model_path, class_names_path):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model_path = model_path
        self.class_names_path = class_names_path
        self.model = None
        self.class_names = []

        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225])
        ])

    def load_model_and_classes(self):
        """加载模型和类别名称"""
        # 加载类别名称
        with open(self.class_names_path, 'r', encoding='utf-8') as f:
            self.class_names = [line.strip() for line in f.readlines() if line.strip()]

        # 加载模型
        checkpoint = torch.load(self.model_path, map_location=self.device, weights_only=False)
        self.model = BreedModel(len(self.class_names)).to(self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'], strict=False)
        self.model.eval()

        # 显示模型信息
        model_info = {
            'epoch': checkpoint.get('epoch', 'Unknown'),
            'best_val_acc': checkpoint.get('best_val_acc', 'Unknown'),
            'num_classes': len(self.class_names),
            'model_size_mb': os.path.getsize(self.model_path) / (1024 * 1024)
        }

        return model_info

    def evaluate_single_image(self, image_path):
        """评估单张图像"""
        image = Image.open(image_path).convert('RGB')
        input_tensor = self.transform(image).unsqueeze(0).to(self.device)

        with torch.no_grad():
            outputs = self.model(input_tensor)
            probabilities = torch.nn.functional.softmax(outputs, dim=1)

            # 获取top-5预测
            top_probs, top_indices = torch.topk(probabilities, min(5, len(self.class_names)))

            predictions = []
            for i in range(len(top_probs[0])):
                class_idx = top_indices[0][i].item()
                confidence = top_probs[0][i].item()
                predictions.append({
                    'class': self.class_names[class_idx],
                    'confidence': confidence
                })

            return predictions

    def calculate_confidence_distribution(self, test_images_dir=None):
        """分析预测置信度分布"""
        if not test_images_dir or not os.path.exists(test_images_dir):
            print("未提供测试图像目录，无法分析置信度分布")
            return None

        confidences = []
        top1_confidences = []

        for filename in os.listdir(test_images_dir):
            if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
                image_path = os.path.join(test_images_dir, filename)
                try:
                    predictions = self.evaluate_single_image(image_path)
                    if predictions:
                        top1_confidences.append(predictions[0]['confidence'])
                        confidences.extend([p['confidence'] for p in predictions])
                except Exception as e:
                    print(f"评估 {filename} 时出错: {e}")

        if confidences:
            stats = {
                'mean_top1_confidence': np.mean(top1_confidences),
                'std_top1_confidence': np.std(top1_confidences),
                'mean_all_confidence': np.mean(confidences),
                'high_confidence_ratio': len([c for c in top1_confidences if c > 0.8]) / len(top1_confidences),
                'low_confidence_ratio': len([c for c in top1_confidences if c < 0.3]) / len(top1_confidences)
            }
            return stats, top1_confidences

        return None, None

    def analyze_model_performance(self, test_images_dir=None):
        """全面分析模型性能"""
        print("=" * 60)
        print("模型性能分析报告")
        print("=" * 60)

        # 1. 基本信息
        model_info = self.load_model_and_classes()
        print(f"\n📊 模型基本信息:")
        print(f"   训练轮次: {model_info['epoch']}")
        print(f"   最佳验证准确率: {model_info['best_val_acc']}")
        print(f"   支持类别数: {model_info['num_classes']}")
        print(f"   模型大小: {model_info['model_size_mb']:.2f} MB")

        # 2. 置信度分析
        stats, confidences = self.calculate_confidence_distribution(test_images_dir)
        if stats:
            print(f"\n🎯 预测置信度分析:")
            print(f"   平均Top1置信度: {stats['mean_top1_confidence']:.3f}")
            print(f"   置信度标准差: {stats['std_top1_confidence']:.3f}")
            print(f"   高置信度比例 (>80%): {stats['high_confidence_ratio']:.1%}")
            print(f"   低置信度比例 (<30%): {stats['low_confidence_ratio']:.1%}")

            # 置信度分布可视化
            plt.figure(figsize=(10, 6))
            plt.subplot(1, 2, 1)
            plt.hist(confidences, bins=20, alpha=0.7, color='skyblue')
            plt.title('Top1预测置信度分布')
            plt.xlabel('置信度')
            plt.ylabel('频次')

            plt.subplot(1, 2, 2)
            plt.boxplot(confidences)
            plt.title('置信度箱线图')
            plt.ylabel('置信度')
            plt.tight_layout()
            plt.savefig('confidence_analysis.png', dpi=150, bbox_inches='tight')
            plt.show()

        # 3. 改进建议
        self.provide_improvement_suggestions(model_info, stats)

    def provide_improvement_suggestions(self, model_info, confidence_stats):
        """提供改进建议"""
        print(f"\n🚀 改进建议:")

        suggestions = []
        priority_scores = []

        # 基于验证准确率的建议
        if isinstance(model_info['best_val_acc'], (int, float)):
            val_acc = float(model_info['best_val_acc'])
            if val_acc < 0.8:
                suggestions.append("验证准确率较低，建议增加训练数据或调整学习率")
                priority_scores.append(9)
            elif val_acc < 0.9:
                suggestions.append("验证准确率中等，可以尝试数据增强和模型微调")
                priority_scores.append(7)

        # 基于置信度的建议
        if confidence_stats:
            if confidence_stats['low_confidence_ratio'] > 0.3:
                suggestions.append("低置信度预测较多，建议增加困难样本训练")
                priority_scores.append(8)

            if confidence_stats['std_top1_confidence'] > 0.25:
                suggestions.append("置信度方差大，模型预测不稳定，建议正则化")
                priority_scores.append(6)

            if confidence_stats['mean_top1_confidence'] < 0.6:
                suggestions.append("整体置信度偏低，建议检查数据质量和标签准确性")
                priority_scores.append(8)

        # 通用建议
        suggestions.extend([
            "尝试更先进的模型架构 (如 EfficientNet, Vision Transformer)",
            "实施交叉验证评估模型泛化能力",
            "使用集成学习方法结合多个模型",
            "进行错误分析，找出模型的薄弱品种"
        ])
        priority_scores.extend([5, 6, 7, 8])

        # 按优先级排序
        sorted_suggestions = [s for _, s in sorted(zip(priority_scores, suggestions), reverse=True)]

        for i, suggestion in enumerate(sorted_suggestions[:5], 1):
            print(f"   {i}. {suggestion}")

        # 决策建议
        print(f"\n💡 继续训练建议:")

        should_continue_training = False
        if isinstance(model_info['best_val_acc'], (int, float)):
            val_acc = float(model_info['best_val_acc'])
            if val_acc < 0.85:
                should_continue_training = True
                print("   ✅ 建议继续训练 - 当前准确率还有较大提升空间")
            elif val_acc < 0.92:
                print("   ⚖️  可以考虑继续训练 - 根据实际应用需求决定")
            else:
                print("   ❌ 不建议大量继续训练 - 当前性能已经很好，边际收益递减")
        else:
            print("   ❓ 无法判断 - 需要更多验证数据评估")

        if confidence_stats and confidence_stats['low_confidence_ratio'] > 0.4:
            should_continue_training = True
            print("   ✅ 建议继续训练 - 低置信度预测过多")

        return should_continue_training


def main():
    # 配置路径
    model_path = 'data/models/breed_model.pth'
    class_names_path = 'data/oxford_pets/class_names.txt'
    test_images_dir = 'test_images'  # 如果有测试图像目录

    evaluator = ModelEvaluator(model_path, class_names_path)

    # 运行全面分析
    evaluator.analyze_model_performance(test_images_dir)

    # 单张图像测试示例
    print(f"\n🔍 单张图像测试:")
    sample_image = input("请输入要测试的图像路径 (直接回车跳过): ").strip()

    if sample_image and os.path.exists(sample_image):
        predictions = evaluator.evaluate_single_image(sample_image)
        print(f"Top-5 预测结果:")
        for i, pred in enumerate(predictions, 1):
            print(f"   {i}. {pred['class']}: {pred['confidence']:.1%}")


if __name__ == "__main__":
    main()
