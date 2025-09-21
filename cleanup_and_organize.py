# cleanup_and_organize.py
import os
import shutil
import glob


def organize_project():
    """整理项目，删除无用文件"""

    print("=== 项目整理开始 ===")

    # 创建标准目录结构
    os.makedirs('data/models', exist_ok=True)
    os.makedirs('backup', exist_ok=True)

    # 1. 移动有用的模型文件
    if os.path.exists('models/breed_model.pth'):
        shutil.move('models/breed_model.pth', 'data/models/breed_model.pth')
        print("✅ 品种分类模型已移动到 data/models/")

    # 2. 备份无法读取的模型文件
    if os.path.exists('models/best_model.pth'):
        shutil.move('models/best_model.pth', 'backup/best_model.pth')
        print("⚠️  有问题的模型文件已移动到 backup/")

    # 3. 清理多余的checkpoint文件
    checkpoint_files = glob.glob("src/breed/models/*.pth")
    for file in checkpoint_files:
        backup_path = f"backup/{os.path.basename(file)}"
        shutil.move(file, backup_path)
        print(f"📦 备份checkpoint: {file}")

    # 4. 删除多余的web文件，只保留一个
    web_files_to_delete = ['correct_web.py', 'debug_web.py', 'app.py']
    for file in web_files_to_delete:
        if os.path.exists(file):
            shutil.move(file, f'backup/{file}')
            print(f"🗑️  备份旧web文件: {file}")

    # 5. 保留final_web.py作为参考
    if os.path.exists('final_web.py'):
        print("✅ 保留 final_web.py 作为参考")

    print("\n=== 整理完成 ===")
    print("当前有效文件:")
    print("- data/models/breed_model.pth (37类品种识别)")
    print("- data/oxford_pets/class_names.txt (类别名称)")
    print("- final_web.py (参考web应用)")
    print("\n备份文件位置: backup/ 目录")


if __name__ == "__main__":
    organize_project()
