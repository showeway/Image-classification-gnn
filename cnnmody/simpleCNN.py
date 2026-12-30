import os
import json
import sys
import time
import copy
import numpy as np
from datetime import datetime
from sklearn.metrics import roc_auc_score

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

# 设置 stdout 编码
sys.stdout.reconfigure(encoding="utf-8")

# 项目根目录（自动定位：crectivae/），不依赖硬编码绝对路径
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ====== 配置 ======
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
EPOCHS = 300               # 原设定 300，可根据需要改为 50 等
BATCH_SIZE = 128
LR = 0.001
OUT_DIR = os.path.join(PROJECT_ROOT, "results", "SimpleCNN_comparison")
os.makedirs(OUT_DIR, exist_ok=True)

DATASETS = {
    "MNIST": {
        "path": os.path.join(PROJECT_ROOT, "data", "MNIST"),
        "channels": 1,
        "num_classes": 10,
    },
    "CIFAR10": {
        "path": os.path.join(PROJECT_ROOT, "data", "CIFAR10"),
        "channels": 3,
        "num_classes": 10,
    },
    "STL10": {
        "path": os.path.join(PROJECT_ROOT, "data", "STL10"),
        "channels": 3,
        "num_classes": 10,
    },
}

print("=" * 60)
print(f"  简单CNN 在3个数据集上的分类训练 (修正 AUC + CosineAnnealingLR)")
print(f"  设备: {DEVICE}")
print(f"  输出目录: {OUT_DIR}")
print("=" * 60)

# ====== 简单CNN定义 ======
class SimpleCNN(nn.Module):
    def __init__(self, channels=1, num_classes=10):
        super(SimpleCNN, self).__init__()
        self.conv1 = nn.Conv2d(channels, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.pool1 = nn.MaxPool2d(2)
        
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.pool2 = nn.MaxPool2d(2)
        
        # 自适应池化，避免手动计算尺寸
        self.adaptive_pool = nn.AdaptiveAvgPool2d((4, 4))
        
        self.fc1 = nn.Linear(64 * 4 * 4, 128)
        self.dropout = nn.Dropout(0.5)
        self.fc2 = nn.Linear(128, num_classes)
    
    def forward(self, x):
        x = self.pool1(F.relu(self.bn1(self.conv1(x))))
        x = self.pool2(F.relu(self.bn2(self.conv2(x))))
        x = self.adaptive_pool(x)
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x


# ====== 训练函数（含 AUC 与 余弦退火调度器）======
def train_model(model, train_loader, test_loader, epochs, ds_name):
    model = model.to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)
    
    # 学习率调度器：余弦退火，逐渐降低 LR 到 1e-6
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    
    best_acc = 0.0
    best_auc = 0.0
    best_epoch_acc = 0
    best_epoch_auc = 0
    history = []
    start_time = time.time()
    
    try:
        for epoch in range(1, epochs + 1):
            # ---------- 训练阶段 ----------
            model.train()
            running_loss = 0.0
            correct = 0
            total = 0
            
            for images, labels in train_loader:
                images, labels = images.to(DEVICE), labels.to(DEVICE)
                optimizer.zero_grad()
                outputs = model(images)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
                
                running_loss += loss.item()
                _, predicted = torch.max(outputs, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
            
            train_acc = correct / total
            train_loss = running_loss / len(train_loader)
            
            # ---------- 测试阶段（含 AUC）----------
            model.eval()
            test_correct = 0
            test_total = 0
            test_loss = 0.0
            all_probs = []
            all_labels = []
            
            with torch.no_grad():
                for images, labels in test_loader:
                    images, labels = images.to(DEVICE), labels.to(DEVICE)
                    outputs = model(images)
                    loss = criterion(outputs, labels)
                    test_loss += loss.item()
                    
                    # 收集概率和真实标签用于 AUC
                    probs = F.softmax(outputs, dim=1)
                    all_probs.append(probs.cpu().numpy())
                    all_labels.append(labels.cpu().numpy())
                    
                    _, predicted = torch.max(outputs, 1)
                    test_total += labels.size(0)
                    test_correct += (predicted == labels).sum().item()
            
            test_acc = test_correct / test_total
            test_loss = test_loss / len(test_loader)
            
            # 计算多分类 AUC (One-vs-Rest, macro average)
            all_probs = np.concatenate(all_probs, axis=0)
            all_labels = np.concatenate(all_labels, axis=0)
            try:
                test_auc = roc_auc_score(all_labels, all_probs, multi_class='ovr', average='macro')
            except ValueError:   # 可能某个类别在测试集中缺失
                test_auc = 0.0
            
            # 更新最佳记录
            if test_acc > best_acc:
                best_acc = test_acc
                best_epoch_acc = epoch
            if test_auc > best_auc:
                best_auc = test_auc
                best_epoch_auc = epoch
            
            # 保存历史
            history.append({
                "epoch": epoch,
                "train_loss": train_loss,
                "train_accuracy": train_acc,
                "test_loss": test_loss,
                "test_accuracy": test_acc,
                "test_auc": test_auc,
            })
            
            # 学习率步进（余弦退火不需要传入 loss）
            scheduler.step()
            
            if epoch % 10 == 0 or epoch == 1:
                print(f"  {ds_name} Epoch {epoch:3d}/{epochs} | Train Acc: {train_acc:.4f} | Test Acc: {test_acc:.4f} | Test AUC: {test_auc:.4f} | Best Acc: {best_acc:.4f}")
    
    except KeyboardInterrupt:
        print(f"\n[手动中断] {ds_name} 训练被中断，保存当前最佳结果...")
    
    total_time = time.time() - start_time
    
    # 最终结果字典
    result = {
        "dataset": ds_name,
        "model": "SimpleCNN",
        "best_test_accuracy": best_acc,
        "best_test_auc": best_auc,
        "best_epoch_accuracy": best_epoch_acc,
        "best_epoch_auc": best_epoch_auc,
        "total_epochs_trained": epochs,
        "total_parameters": sum(p.numel() for p in model.parameters()),
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "training_time_seconds": total_time,
    }
    
    return result, history


# ====== 主循环 ======
all_results = {}

for ds_name, ds_config in DATASETS.items():
    print(f"\n{'='*60}")
    print(f"  开始训练: {ds_name}")
    print(f"{'='*60}")
    
    # 数据集预处理
    if ds_name == "MNIST":
        transform_train = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,)),
        ])
        transform_test = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,)),
        ])
        train_dataset = datasets.MNIST(ds_config["path"], train=True, download=True, transform=transform_train)
        test_dataset = datasets.MNIST(ds_config["path"], train=False, download=True, transform=transform_test)
    
    elif ds_name == "CIFAR10":
        transform_train = transforms.Compose([
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
        ])
        transform_test = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
        ])
        train_dataset = datasets.CIFAR10(ds_config["path"], train=True, download=True, transform=transform_train)
        test_dataset = datasets.CIFAR10(ds_config["path"], train=False, download=True, transform=transform_test)
    
    elif ds_name == "STL10":
        transform_train = transforms.Compose([
            transforms.Resize(64),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize((0.4467, 0.4398, 0.4066), (0.2603, 0.2566, 0.2713)),
        ])
        transform_test = transforms.Compose([
            transforms.Resize(64),
            transforms.ToTensor(),
            transforms.Normalize((0.4467, 0.4398, 0.4066), (0.2603, 0.2566, 0.2713)),
        ])
        train_dataset = datasets.STL10(ds_config["path"], split="train", download=True, transform=transform_train)
        test_dataset = datasets.STL10(ds_config["path"], split="test", download=True, transform=transform_test)
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    
    model = SimpleCNN(channels=ds_config["channels"], num_classes=ds_config["num_classes"])
    
    print(f"  模型参数量: {sum(p.numel() for p in model.parameters()):,}")
    
    result, history = train_model(model, train_loader, test_loader, EPOCHS, ds_name)
    
    all_results[ds_name] = result
    
    # 保存结果和训练历史
    result_path = os.path.join(OUT_DIR, f"SimpleCNN_{ds_name}_result.json")
    with open(result_path, "w") as f:
        json.dump(result, f, indent=2)
    
    history_path = os.path.join(OUT_DIR, f"SimpleCNN_{ds_name}_history.json")
    with open(history_path, "w") as f:
        json.dump(history, f, indent=2)
    
    print(f"  {ds_name} 完成! 最佳准确率: {result['best_test_accuracy']:.4f}, 最佳AUC: {result['best_test_auc']:.4f}")

# ====== 汇总 ======
print(f"\n{'='*60}")
print("  训练完成！汇总：")
print(f"{'='*60}")
for ds_name, result in all_results.items():
    print(f"  {ds_name:8s} | Acc: {result['best_test_accuracy']:.4f} | AUC: {result['best_test_auc']:.4f} | 参数量: {result['trainable_parameters']:,} | 用时: {result['training_time_seconds']:.0f}s")

summary_path = os.path.join(OUT_DIR, "training_summary.json")
with open(summary_path, "w") as f:
    json.dump(all_results, f, indent=2)

print(f"\n  所有结果已保存到: {OUT_DIR}")
print(f"{'='*60}")