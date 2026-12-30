import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import json
import random
import numpy as np
from datetime import datetime
import torch
import torch.nn.functional as F
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from tqdm import tqdm
from sklearn.metrics import roc_auc_score

from cnn_models import CNNControl

# 项目根目录（自动定位：crectivae/），不依赖硬编码绝对路径
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def evaluate(model, loader, device, num_classes=10):
    model.eval()
    correct = 0
    total = 0
    all_probs = []
    all_labels = []
    
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            out = model(images)
            pred = out.argmax(dim=1)
            correct += (pred == labels).sum().item()
            total += labels.size(0)
            probs = F.softmax(out, dim=1)
            all_probs.append(probs.cpu().numpy())
            all_labels.append(labels.cpu().numpy())
    
    accuracy = correct / total if total > 0 else 0
    
    if all_probs:
        all_probs = np.vstack(all_probs)
        all_labels = np.concatenate(all_labels)
        try:
            auc_score = roc_auc_score(all_labels, all_probs,
                                     multi_class='ovr', average='macro')
        except ValueError:
            auc_score = roc_auc_score(all_labels, all_probs,
                                     multi_class='ovr', average='weighted')
    else:
        auc_score = 0.0
    
    return accuracy, auc_score


def main():
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"设备: {device}")
    print(f"数据集: CIFAR-10")
    
    data_root = os.path.join(PROJECT_ROOT, 'data', 'cifar-10-batches-py')
    
    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    test_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    train_dataset = datasets.CIFAR10(root=data_root, train=True, download=True, transform=train_transform)
    test_dataset = datasets.CIFAR10(root=data_root, train=False, download=True, transform=test_transform)
    
    # 每类采样500张，总共5000张训练集
    random.seed(42)
    train_per_class = 500
    test_per_class = 500
    
    train_indices = []
    test_indices = []
    for c in range(10):
        c_indices = [i for i, (_, l) in enumerate(train_dataset) if l == c]
        random.shuffle(c_indices)
        train_indices.extend(c_indices[:train_per_class])
        
        c_indices_test = [i for i, (_, l) in enumerate(test_dataset) if l == c]
        random.shuffle(c_indices_test)
        test_indices.extend(c_indices_test[:test_per_class])
    
    train_loader = DataLoader(Subset(train_dataset, train_indices), batch_size=64, shuffle=True)
    test_loader = DataLoader(Subset(test_dataset, test_indices), batch_size=64, shuffle=False)
    
    print(f"训练集: {len(train_indices)} 张 | 测试集: {len(test_indices)} 张")
    
    model = CNNControl(num_classes=10, dropout=0.5).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"参数量: {total_params:,} (可训练: {trainable_params:,})")
    
    optimizer = Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=0.001, weight_decay=1e-4)
    scheduler = ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=5)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base_dir = os.path.join(PROJECT_ROOT, "results")
    exp_dir = os.path.join(base_dir, f"CNN_CIFAR10_{timestamp}")
    ckpt_dir = os.path.join(exp_dir, "checkpoints")
    log_dir = os.path.join(exp_dir, "logs")
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)
    
    config = {
        'dataset': 'CIFAR-10',
        'model': 'CNNControl (ResNet50 + GlobalAvgPool)',
        'train_samples': len(train_indices),
        'test_samples': len(test_indices),
        'batch_size': 64,
        'epochs': 100,
        'learning_rate': 0.001,
        'train_samples_per_class': train_per_class,
        'test_samples_per_class': test_per_class,
    }
    with open(os.path.join(exp_dir, "config.json"), 'w') as f:
        json.dump(config, f, indent=2)
    
    epochs = 100
    patience = 20
    best_acc = 0.0
    best_auc = 0.0
    best_epoch = 0
    no_improve = 0
    training_log = []
    
    print(f"\\n开始训练 (最多{epochs}轮)...")
    print(f"结果保存至: {exp_dir}\\n")
    
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        correct_train = 0
        total_train = 0
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}")
        for images, labels in pbar:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            out = model(images)
            loss = F.cross_entropy(out, labels)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            pred = out.argmax(dim=1)
            correct_train += (pred == labels).sum().item()
            total_train += labels.size(0)
            
            pbar.set_postfix({'loss': f"{loss.item():.4f}", 'acc': f"{correct_train/total_train:.4f}"})
        
        train_acc = correct_train / total_train
        test_acc, test_auc = evaluate(model, test_loader, device, 10)
        scheduler.step(test_acc)
        
        epoch_log = {
            'epoch': epoch + 1,
            'train_loss': total_loss / len(train_loader),
            'train_accuracy': train_acc,
            'test_accuracy': test_acc,
            'test_auc': test_auc,
        }
        training_log.append(epoch_log)
        
        if test_acc > best_acc:
            best_acc = test_acc
            best_auc = test_auc
            best_epoch = epoch + 1
            no_improve = 0
            torch.save({
                'model_state_dict': model.state_dict(),
                'test_accuracy': best_acc,
                'test_auc': best_auc,
                'epoch': best_epoch,
            }, os.path.join(ckpt_dir, "best_model.pth"))
            print(f"\\n  ✓ 新最佳 | Acc: {best_acc:.4f} | AUC: {best_auc:.4f}")
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"  早停触发（{patience}轮无改善）")
                break
        
        if (epoch + 1) % 5 == 0:
            print(f"  Epoch {epoch+1:3d} | Loss: {total_loss/len(train_loader):.4f} | Train Acc: {train_acc:.4f} | Test Acc: {test_acc:.4f} | AUC: {test_auc:.4f}")
    
    with open(os.path.join(log_dir, "training_log.json"), 'w') as f:
        json.dump(training_log, f, indent=2)
    
    torch.save({
        'model_state_dict': model.state_dict(),
        'best_test_accuracy': best_acc,
        'best_test_auc': best_auc,
        'best_epoch': best_epoch,
    }, os.path.join(ckpt_dir, "final_model.pth"))
    
    summary = {
        'dataset': 'CIFAR-10',
        'model': 'CNNControl (ResNet50 + GlobalAvgPool)',
        'total_epochs': epoch + 1,
        'best_test_accuracy': round(best_acc, 4),
        'best_test_auc': round(best_auc, 4),
        'best_epoch': best_epoch,
        'total_parameters': total_params,
        'trainable_parameters': trainable_params,
        'device': str(device),
        'completion_time': datetime.now().isoformat()
    }
    with open(os.path.join(exp_dir, "training_summary.json"), 'w') as f:
        json.dump(summary, f, indent=2)
    
    print(f"\\n{'='*60}")
    print(f"  CIFAR-10 训练完成！")
    print(f"  最佳测试准确率: {best_acc:.4f} (第 {best_epoch} 轮)")
    print(f"  最佳测试AUC: {best_auc:.4f}")
    print(f"  结果目录: {exp_dir}")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()
