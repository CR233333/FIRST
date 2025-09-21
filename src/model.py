import torch
import torch.nn as nn
import torchvision.models as models
from config import Config


class CatDogClassifier(nn.Module):
    def __init__(self):
        super(CatDogClassifier, self).__init__()

        # 加载预训练的ResNet50
        self.backbone = models.resnet50(pretrained=True)

        # 替换最后的分类层
        # ResNet50的最后一层输入特征数是2048
        self.backbone.fc = nn.Linear(2048, 2)  # 2个类别：猫和狗

    def forward(self, x):
        return self.backbone(x)

    def freeze_backbone(self):
        """冻结backbone参数，只训练分类层"""
        for param in self.backbone.parameters():
            param.requires_grad = False
        # 保持分类层可训练
        for param in self.backbone.fc.parameters():
            param.requires_grad = True
        print("Backbone已冻结，只训练分类层")

    def unfreeze_backbone(self):
        """解冻backbone参数，进行端到端训练"""
        for param in self.backbone.parameters():
            param.requires_grad = True
        print("Backbone已解冻，开始端到端训练")


def create_model():
    """创建模型实例"""
    return CatDogClassifier()


# 测试模型创建
if __name__ == "__main__":
    model = create_model()

    # 测试前向传播
    dummy_input = torch.randn(1, 3, 224, 224)
    output = model(dummy_input)
    print(f"模型输出形状: {output.shape}")

    # 计算参数量
    total_params = sum(p.numel() for p in model.parameters())
    print(f"总参数量: {total_params:,}")
