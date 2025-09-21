import os
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import torchvision.transforms as transforms


class CatDogDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.samples = []

        # 加载猫的图片 (标签0)
        cats_dir = os.path.join(root_dir, 'cats')
        if os.path.exists(cats_dir):
            for img_name in os.listdir(cats_dir):
                if img_name.lower().endswith(('.png', '.jpg', '.jpeg')):
                    self.samples.append((os.path.join(cats_dir, img_name), 0))

        # 加载狗的图片 (标签1)
        dogs_dir = os.path.join(root_dir, 'dogs')
        if os.path.exists(dogs_dir):
            for img_name in os.listdir(dogs_dir):
                if img_name.lower().endswith(('.png', '.jpg', '.jpeg')):
                    self.samples.append((os.path.join(dogs_dir, img_name), 1))

        print(f"加载了 {len(self.samples)} 张图片")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        image = Image.open(img_path).convert('RGB')

        if self.transform:
            image = self.transform(image)

        return image, label


def get_data_loaders(config):
    """创建训练和验证的数据加载器"""

    # 训练时的数据增强
    train_transform = transforms.Compose([
        transforms.Resize((config.IMAGE_SIZE, config.IMAGE_SIZE)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(10),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

    # 验证时只做基本变换
    val_transform = transforms.Compose([
        transforms.Resize((config.IMAGE_SIZE, config.IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

    # 创建数据集
    train_dataset = CatDogDataset(
        os.path.join(config.DATA_DIR, 'train'),
        transform=train_transform
    )

    val_dataset = CatDogDataset(
        os.path.join(config.DATA_DIR, 'validation'),
        transform=val_transform
    )

    # 创建数据加载器
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=True,
        num_workers=config.NUM_WORKERS
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        num_workers=config.NUM_WORKERS
    )

    return train_loader, val_loader


# 测试数据加载
if __name__ == "__main__":
    from config import Config

    config = Config()

    train_loader, val_loader = get_data_loaders(config)

    print(f"训练集批次数: {len(train_loader)}")
    print(f"验证集批次数: {len(val_loader)}")

    # 测试加载一个批次
    batch = next(iter(train_loader))
    images, labels = batch
    print(f"批次图片形状: {images.shape}")
    print(f"批次标签形状: {labels.shape}")
