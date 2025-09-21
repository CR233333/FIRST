import os
import shutil
from sklearn.model_selection import train_test_split
import glob


def organize_oxford_data():
    """整理Oxford-IIIT Pet Dataset为训练需要的格式"""

    # 数据路径
    source_dir = 'data/oxford_pets/images'
    output_dir = 'data/oxford_pets/organized'

    print(f"开始整理Oxford数据集...")
    print(f"源目录: {source_dir}")

    # 检查源目录
    if not os.path.exists(source_dir):
        print(f"错误：找不到图片目录 {source_dir}")
        return False

    # 获取所有图片文件
    image_files = []
    for ext in ['*.jpg', '*.jpeg', '*.png']:
        image_files.extend(glob.glob(f'{source_dir}/{ext}'))

    print(f"找到 {len(image_files)} 张图片")

    if len(image_files) == 0:
        print("没有找到图片文件")
        return False

    # 创建输出目录
    for split in ['train', 'val']:
        os.makedirs(f'{output_dir}/{split}', exist_ok=True)

    # 按品种分组 (Oxford数据集命名规则: breed_name_number.jpg)
    breed_images = {}

    for img_path in image_files:
        filename = os.path.basename(img_path)
        # 提取品种名称（Oxford格式：Abyssinian_1.jpg -> Abyssinian）
        name_parts = os.path.splitext(filename)[0].split('_')
        if len(name_parts) >= 2:
            # 品种名称是除最后数字外的所有部分
            breed = '_'.join(name_parts[:-1])

            if breed not in breed_images:
                breed_images[breed] = []
            breed_images[breed].append(img_path)

    print(f"\n发现品种信息:")

    # 过滤并统计品种
    valid_breeds = {}
    for breed, images in breed_images.items():
        if len(images) >= 15:  # 至少15张图片才保留
            valid_breeds[breed] = images
            print(f"  {breed}: {len(images)} 张图片")
        else:
            print(f"  {breed}: {len(images)} 张图片 (样本太少，跳过)")

    if len(valid_breeds) == 0:
        print("没有找到有效的品种数据")
        return False

    # 为每个品种分割训练和验证数据
    total_train, total_val = 0, 0
    class_names = []

    for breed, img_paths in valid_breeds.items():
        # 8:2 分割
        train_imgs, val_imgs = train_test_split(img_paths, test_size=0.2, random_state=42)

        # 创建品种目录
        train_breed_dir = f'{output_dir}/train/{breed}'
        val_breed_dir = f'{output_dir}/val/{breed}'
        os.makedirs(train_breed_dir, exist_ok=True)
        os.makedirs(val_breed_dir, exist_ok=True)

        # 复制文件
        for img_path in train_imgs:
            filename = os.path.basename(img_path)
            shutil.copy(img_path, f'{train_breed_dir}/{filename}')

        for img_path in val_imgs:
            filename = os.path.basename(img_path)
            shutil.copy(img_path, f'{val_breed_dir}/{filename}')

        total_train += len(train_imgs)
        total_val += len(val_imgs)
        class_names.append(breed)

    print(f"\n数据整理完成:")
    print(f"  有效品种数: {len(valid_breeds)}")
    print(f"  总训练样本: {total_train}")
    print(f"  总验证样本: {total_val}")
    print(f"  输出目录: {output_dir}")

    # 保存类别名称
    with open('data/oxford_pets/class_names.txt', 'w', encoding='utf-8') as f:
        for name in sorted(class_names):
            f.write(f"{name}\n")

    print(f"类别名称已保存到 class_names.txt")
    return class_names


if __name__ == "__main__":
    class_names = organize_oxford_data()
    if class_names:
        print(f"\n✓ 成功整理数据集！共 {len(class_names)} 个品种")
        print("现在可以开始训练品种分类模型了")
