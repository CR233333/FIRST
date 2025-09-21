import torch
import os


class BreedConfig:
    # 设备配置
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 获取项目根目录的绝对路径
    current_file = os.path.abspath(__file__)
    breed_dir = os.path.dirname(current_file)
    src_dir = os.path.dirname(breed_dir)
    PROJECT_ROOT = os.path.dirname(src_dir)

    # 数据路径
    DATA_DIR = os.path.join(PROJECT_ROOT, 'data', 'oxford_pets', 'organized')
    CLASS_NAMES_FILE = os.path.join(PROJECT_ROOT, 'data', 'oxford_pets', 'class_names.txt')

    # 检查文件是否存在并读取类别
    if os.path.exists(CLASS_NAMES_FILE):
        with open(CLASS_NAMES_FILE, 'r', encoding='utf-8') as f:
            CLASS_NAMES = [line.strip() for line in f.readlines() if line.strip()]
    else:
        # 如果文件不存在，使用默认的37个类别
        CLASS_NAMES = [
            'Abyssinian', 'Bengal', 'Birman', 'Bombay', 'British_Shorthair',
            'Egyptian_Mau', 'Maine_Coon', 'Persian', 'Ragdoll', 'Russian_Blue',
            'Siamese', 'Sphynx', 'american_bulldog', 'american_pit_bull_terrier',
            'basset_hound', 'beagle', 'boxer', 'chihuahua', 'english_cocker_spaniel',
            'english_setter', 'german_shorthaired', 'great_pyrenees', 'havanese',
            'japanese_chin', 'keeshond', 'leonberger', 'miniature_pinscher',
            'newfoundland', 'pomeranian', 'pug', 'saint_bernard', 'samoyed',
            'scottish_terrier', 'shiba_inu', 'staffordshire_bull_terrier',
            'wheaten_terrier', 'yorkshire_terrier'
        ]

    NUM_CLASSES = len(CLASS_NAMES)

    # 模型设置
    MODEL_NAME = 'resnet50'
    PRETRAINED = True
    IMAGE_SIZE = 224
    BATCH_SIZE = 16

    # 训练设置
    EPOCHS = 15  # 第一阶段
    LEARNING_RATE = 0.0003
    WEIGHT_DECAY = 1e-4

    # 保存路径
    MODEL_SAVE_PATH = os.path.join(PROJECT_ROOT, 'models', 'breed_model.pth')
    LOG_DIR = os.path.join(PROJECT_ROOT, 'logs', 'breed')

    # 数据增强参数
    LABEL_SMOOTHING = 0.1

    # 调试信息
    print(f"项目根目录: {PROJECT_ROOT}")
    print(f"数据目录: {DATA_DIR}")
    print(f"类别文件: {CLASS_NAMES_FILE}")
    print(f"类别数量: {NUM_CLASSES}")
