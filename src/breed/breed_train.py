import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
import os
import time
from datetime import datetime

from breed_config import BreedConfig
from breed_model import create_breed_model
from breed_dataset import create_breed_dataloaders


class BreedTrainer:
    def __init__(self, config):
        self.config = config
        self.device = config.DEVICE

        # 创建模型
        self.model = create_breed_model(config.NUM_CLASSES).to(self.device)

        # 损失函数（使用标签平滑）
        self.criterion = nn.CrossEntropyLoss(label_smoothing=config.LABEL_SMOOTHING)

        # 优化器
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=config.LEARNING_RATE,
            weight_decay=config.WEIGHT_DECAY
        )

        # 学习率调度器
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='max', patience=3, factor=0.5
        )

        # 创建日志目录
        os.makedirs(config.LOG_DIR, exist_ok=True)
        self.writer = SummaryWriter(config.LOG_DIR)

        # 训练历史
        self.train_losses = []
        self.train_accuracies = []
        self.val_losses = []
        self.val_accuracies = []
        self.best_val_acc = 0.0

        print(f"模型创建完成，使用设备: {self.device}")
        print(f"总参数量: {sum(p.numel() for p in self.model.parameters()):,}")

    def calculate_accuracy(self, outputs, labels):
        """计算准确率"""
        _, predicted = torch.max(outputs.data, 1)
        total = labels.size(0)
        correct = (predicted == labels).sum().item()
        return correct / total

    def calculate_top_k_accuracy(self, outputs, labels, k=3):
        """计算Top-K准确率"""
        _, predicted = torch.topk(outputs.data, k, dim=1)
        total = labels.size(0)
        correct = 0
        for i in range(total):
            if labels[i] in predicted[i]:
                correct += 1
        return correct / total

    def train_epoch(self, train_loader):
        """训练一个epoch"""
        self.model.train()
        running_loss = 0.0
        running_accuracy = 0.0

        for batch_idx, (data, target) in enumerate(train_loader):
            data, target = data.to(self.device), target.to(self.device)

            self.optimizer.zero_grad()

            # 前向传播
            output = self.model(data)
            loss = self.criterion(output, target)

            # 反向传播
            loss.backward()
            self.optimizer.step()

            # 统计
            running_loss += loss.item()
            running_accuracy += self.calculate_accuracy(output, target)

            # 打印进度
            if batch_idx % 50 == 0:
                print(f'训练进度: [{batch_idx}/{len(train_loader)}] '
                      f'Loss: {loss.item():.4f} '
                      f'Acc: {self.calculate_accuracy(output, target):.4f}')

        epoch_loss = running_loss / len(train_loader)
        epoch_acc = running_accuracy / len(train_loader)

        return epoch_loss, epoch_acc

    def validate_epoch(self, val_loader):
        """验证一个epoch"""
        self.model.eval()
        running_loss = 0.0
        running_accuracy = 0.0
        running_top3_acc = 0.0

        with torch.no_grad():
            for data, target in val_loader:
                data, target = data.to(self.device), target.to(self.device)

                output = self.model(data)
                loss = self.criterion(output, target)

                running_loss += loss.item()
                running_accuracy += self.calculate_accuracy(output, target)
                running_top3_acc += self.calculate_top_k_accuracy(output, target, k=3)

        epoch_loss = running_loss / len(val_loader)
        epoch_acc = running_accuracy / len(val_loader)
        epoch_top3_acc = running_top3_acc / len(val_loader)

        return epoch_loss, epoch_acc, epoch_top3_acc

    def save_checkpoint(self, epoch, is_best=False):
        """保存模型检查点"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'best_val_acc': self.best_val_acc,
            'class_names': self.config.CLASS_NAMES
        }

        # 保存当前模型
        checkpoint_path = f'models/breed_checkpoint_epoch_{epoch}.pth'
        torch.save(checkpoint, checkpoint_path)

        # 保存最佳模型
        if is_best:
            torch.save(checkpoint, self.config.MODEL_SAVE_PATH)
            print(f"最佳模型已保存: {self.config.MODEL_SAVE_PATH}")

    def train(self, train_loader, val_loader, phase="stage1"):
        """训练模型"""
        print(f"\n开始{phase}训练...")
        print(f"训练样本: {len(train_loader.dataset)}")
        print(f"验证样本: {len(val_loader.dataset)}")
        print(f"Batch大小: {train_loader.batch_size}")
        print("-" * 60)

        start_time = time.time()

        for epoch in range(self.config.EPOCHS):
            epoch_start = time.time()

            print(f'\nEpoch [{epoch + 1}/{self.config.EPOCHS}]')

            # 训练
            train_loss, train_acc = self.train_epoch(train_loader)

            # 验证
            val_loss, val_acc, val_top3_acc = self.validate_epoch(val_loader)

            # 更新学习率
            self.scheduler.step(val_acc)
            current_lr = self.optimizer.param_groups[0]['lr']

            # 保存历史
            self.train_losses.append(train_loss)
            self.train_accuracies.append(train_acc)
            self.val_losses.append(val_loss)
            self.val_accuracies.append(val_acc)

            # 记录到TensorBoard
            self.writer.add_scalar('Loss/Train', train_loss, epoch)
            self.writer.add_scalar('Loss/Val', val_loss, epoch)
            self.writer.add_scalar('Accuracy/Train', train_acc, epoch)
            self.writer.add_scalar('Accuracy/Val', val_acc, epoch)
            self.writer.add_scalar('Accuracy/Val_Top3', val_top3_acc, epoch)
            self.writer.add_scalar('Learning_Rate', current_lr, epoch)

            # 检查是否是最佳模型
            is_best = val_acc > self.best_val_acc
            if is_best:
                self.best_val_acc = val_acc

            # 保存检查点
            if (epoch + 1) % 5 == 0 or is_best:
                self.save_checkpoint(epoch + 1, is_best)

            # 打印统计
            epoch_time = time.time() - epoch_start
            print(f'训练Loss: {train_loss:.4f}, 训练Acc: {train_acc:.4f}')
            print(f'验证Loss: {val_loss:.4f}, 验证Acc: {val_acc:.4f}, Top-3 Acc: {val_top3_acc:.4f}')
            print(f'学习率: {current_lr:.6f}, 耗时: {epoch_time:.1f}s')
            print(f'最佳验证准确率: {self.best_val_acc:.4f}')

            # 早停检查
            if current_lr < 1e-7:
                print("学习率过小，停止训练")
                break

        total_time = time.time() - start_time
        print(f"\n训练完成！总耗时: {total_time / 3600:.2f}小时")
        print(f"最佳验证准确率: {self.best_val_acc:.4f}")

        self.writer.close()
        return self.best_val_acc


def main():
    """主训练函数"""
    # 创建配置
    config = BreedConfig()

    # 创建模型保存目录
    os.makedirs('models', exist_ok=True)

    # 创建数据加载器
    print("加载数据集...")
    train_loader, val_loader, class_names = create_breed_dataloaders(
        config.DATA_DIR, config.BATCH_SIZE
    )

    # 创建训练器
    trainer = BreedTrainer(config)

    # 第一阶段：冻结backbone训练
    print("\n=== 第一阶段：冻结Backbone训练 ===")
    trainer.model.freeze_backbone()
    trainer.config.EPOCHS = 15  # 第一阶段较少epoch

    stage1_acc = trainer.train(train_loader, val_loader, "第一阶段")

    print(f"\n第一阶段完成，最佳准确率: {stage1_acc:.4f}")
    print("可以选择继续第二阶段训练或结束训练")


if __name__ == "__main__":
    main()
