"""
轻量级GNN训练脚本 - 单模型训练（根据config中的model_type选择模型）
注意：推荐使用 train_gat.py / train_gin.py / train_sage.py 独立训练
      或使用 train_compare.py 进行对比训练
"""
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import json
import random
import numpy as np
from datetime import datetime
from torch.optim.lr_scheduler import ReduceLROnPlateau
import torch
import torch.nn.functional as F
from torch.optim import Adam
from torch.cuda.amp import GradScaler
from tqdm import tqdm
from sklearn.metrics import roc_auc_score

from gcn_model import GCNModel
from gat_model import GATModel
from gin_model import GINModel
from sage_model import GraphSAGEModel
from dataset_builder import build_dataset
from config import config


MODEL_MAP = {
    'GCN': GCNModel,
    'GAT': GATModel,
    'GIN': GINModel,
    'GraphSAGE': GraphSAGEModel,
}


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


torch.set_num_threads(1)


def evaluate_with_auc(model, loader, device, num_classes=10):
    model.eval()
    correct = 0
    total = 0
    all_probs = []
    all_labels = []

    with torch.no_grad():
        for data in loader:
            data = data.to(device)
            out = model(data)
            pred = out.argmax(dim=1)
            correct += (pred == data.y).sum().item()
            total += data.y.size(0)
            probs = F.softmax(out, dim=1)
            all_probs.append(probs.cpu().numpy())
            all_labels.append(data.y.cpu().numpy())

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


def train_light():
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"设备: {device}")

    model_type = config.get('model_type', 'GAT')
    if model_type not in MODEL_MAP:
        print(f"警告: 未知模型类型 '{model_type}'，使用 GAT")
        model_type = 'GAT'
    print(f"模型: {model_type}")

    print("加载数据集...")
    train_loader, test_loader = build_dataset()
    print(f"训练集大小: {len(train_loader.dataset)}")
    print(f"测试集大小: {len(test_loader.dataset)}")

    ModelClass = MODEL_MAP[model_type]
    model = ModelClass(
        in_dim=2048,
        hidden=config['hidden_dim'],
        num_classes=config['num_classes'],
        dropout=config.get('dropout', 0.5)
    ).to(device)

    optimizer = Adam(model.parameters(), lr=config['learning_rate'],
                    weight_decay=config.get('weight_decay', 1e-4))
    scheduler = ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=5)

    patience = config.get('patience', 100)
    if device.type == 'cuda':
        scaler = GradScaler()
    else:
        scaler = None

    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    base_save_dir = os.path.join(project_root, "results")
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    experiment_dir = os.path.join(base_save_dir, f"{model_type}_{timestamp}")
    checkpoints_dir = os.path.join(experiment_dir, "checkpoints")
    logs_dir = os.path.join(experiment_dir, "logs")
    os.makedirs(checkpoints_dir, exist_ok=True)
    os.makedirs(logs_dir, exist_ok=True)

    with open(os.path.join(experiment_dir, "config.json"), 'w') as f:
        json.dump(config, f, indent=2)

    training_log = []
    best_test_acc = 0.0
    best_test_auc = 0.0
    best_epoch = 0
    epochs_without_improvement = 0

    print(f"\n开始训练 {model_type}，结果保存至: {experiment_dir}")
    print(f"配置: {config}\n")

    for epoch in range(config['epochs']):
        model.train()
        total_loss = 0
        correct_train = 0
        total_train = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{config['epochs']} [Train]")
        for data in pbar:
            data = data.to(device)
            optimizer.zero_grad()

            if device.type == 'cuda' and scaler is not None:
                with torch.amp.autocast('cuda'):
                    out = model(data)
                    loss = F.cross_entropy(out, data.y)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                out = model(data)
                loss = F.cross_entropy(out, data.y)
                loss.backward()
                optimizer.step()

            total_loss += loss.item()
            pred = out.argmax(dim=1)
            correct_train += (pred == data.y).sum().item()
            total_train += data.y.size(0)

            pbar.set_postfix({
                'loss': f"{loss.item():.4f}",
                'acc': f"{correct_train/total_train:.4f}"
            })

        avg_train_loss = total_loss / len(train_loader)
        train_acc = correct_train / total_train
        test_acc, test_auc = evaluate_with_auc(model, test_loader, device, config['num_classes'])
        scheduler.step(test_acc)

        epoch_log = {
            'epoch': epoch + 1,
            'train_loss': avg_train_loss,
            'train_accuracy': train_acc,
            'test_accuracy': test_acc,
            'test_auc': test_auc,
            'timestamp': datetime.now().isoformat()
        }
        training_log.append(epoch_log)
        with open(os.path.join(logs_dir, "training_log.json"), 'w') as f:
            json.dump(training_log, f, indent=2)

        if test_acc > best_test_acc:
            best_test_acc = test_acc
            best_test_auc = test_auc
            best_epoch = epoch + 1
            epochs_without_improvement = 0

            torch.save({
                'model': model_type,
                'epoch': best_epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'test_accuracy': best_test_acc,
                'test_auc': best_test_auc,
                'config': config
            }, os.path.join(checkpoints_dir, "best_model.pth"))
            print(f"\n✓ 新的最佳模型 | 准确率: {best_test_acc:.4f} | AUC: {best_test_auc:.4f}")
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                print(f"早停触发，连续{patience}轮无改善")
                break

        if (epoch + 1) % config.get('save_every', 10) == 0:
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
            }, os.path.join(checkpoints_dir, f"checkpoint_epoch_{epoch+1}.pth"))

        print(f"Epoch {epoch+1:3d} | Loss: {avg_train_loss:.4f} | "
              f"Train Acc: {train_acc:.4f} | Test Acc: {test_acc:.4f} | "
              f"Test AUC: {test_auc:.4f} | Best: {best_test_acc:.4f} (Epoch {best_epoch})")
        print("-" * 70)

    torch.save({
        'model': model_type,
        'epoch': epoch + 1,
        'model_state_dict': model.state_dict(),
        'best_test_accuracy': best_test_acc,
        'best_test_auc': best_test_auc,
        'best_epoch': best_epoch,
        'config': config
    }, os.path.join(checkpoints_dir, "final_model.pth"))

    summary = {
        'model': model_type,
        'total_epochs': epoch + 1,
        'best_test_accuracy': best_test_acc,
        'best_test_auc': best_test_auc,
        'best_epoch': best_epoch,
        'final_test_accuracy': test_acc,
        'final_test_auc': test_auc,
        'device': str(device),
        'config': config,
        'completion_time': datetime.now().isoformat()
    }
    with open(os.path.join(experiment_dir, "training_summary.json"), 'w') as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 70)
    print(f"{model_type} 训练完成！")
    print("=" * 70)
    print(f"实验目录: {experiment_dir}")
    print(f"最佳测试准确率: {best_test_acc:.4f} (第 {best_epoch} 轮)")
    print(f"最佳测试AUC: {best_test_auc:.4f}")
    print("=" * 70)


if __name__ == '__main__':
    train_light()