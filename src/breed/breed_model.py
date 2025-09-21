import torch
import torch.nn as nn
import torchvision.models as models


class BreedClassifier(nn.Module):
    def __init__(self, num_classes=37):
        super(BreedClassifier, self).__init__()

        # 使用ResNet50作为backbone
        self.backbone = models.resnet50(pretrained=True)

        # 替换分类头，增加dropout防过拟合
        self.backbone.fc = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(2048, num_classes)
        )

    def forward(self, x):
        return self.backbone(x)

    def freeze_backbone(self):
        """冻结backbone，只训练分类层"""
        for param in self.backbone.parameters():
            param.requires_grad = False
        # 保持分类层可训练
        for param in self.backbone.fc.parameters():
            param.requires_grad = True
        print("Backbone已冻结，只训练分类层")

    def unfreeze_backbone(self):
        """解冻backbone，端到端训练"""
        for param in self.backbone.parameters():
            param.requires_grad = True
        print("Backbone已解冻，开始端到端训练")


def create_breed_model(num_classes=37):
    """创建品种分类模型"""
    return BreedClassifier(num_classes)
