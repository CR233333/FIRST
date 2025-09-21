import torch
import os


class Config:
    # 设备配置
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 数据路径 - 修复相对路径问题
    DATA_DIR = os.path.join('..', 'data', 'organized')  # 从src目录向上查找

    # 图像设置
    IMAGE_SIZE = 224
    BATCH_SIZE = 32
    NUM_WORKERS = 4

    # 模型设置
    MODEL_NAME = 'resnet50'
    NUM_CLASSES = 2
    PRETRAINED = True

    # 训练设置
    EPOCHS = 15
    LEARNING_RATE = 0.001
    WEIGHT_DECAY = 1e-4

    # 保存路径
    MODEL_SAVE_PATH = os.path.join('..', 'models')
    LOG_DIR = os.path.join('..', 'logs')

    # 类别名称
    CLASS_NAMES = ['Cat', 'Dog']
