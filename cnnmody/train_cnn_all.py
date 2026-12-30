"""CNN 三数据集对比训练 - 依次在MNIST、CIFAR-10、STL10上训练并输出对比"""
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


# ========== 三个数据集的加载配置 ==========

DATASET_CONFIGS = {
    "MNIST": {
        "root": os.path.join(PROJECT_ROOT, "data", "MNIST_data"),
        "loader_fn": datasets.MNIST,
        "train_kwargs": {"train": True},
        "test_kwargs": {"train": False},
        "train_per_class": 1000,
        "test_per_class": 1000,
        "batch_size": 64,
        "epochs": 500,
        "patience": 80,
    },
    "CIFAR-10": {
        "root": os.path.join(PROJECT_ROOT, "data", "cifar-10-batches-py"),
        "loader_fn": datasets.CIFAR10,
        "train_kwargs": {"train": True},
        "test_kwargs": {"train": False},
        "train_per_class": 1000,
        "test_per_class": 800,
        "batch_size": 64,
        "epochs": 500,
        "patience": 80,
    },
    "STL10": {
        "root": os.path.join(PROJECT_ROOT, "data", "stl10_binary"),
        "loader_fn": datasets.STL10,
        "train_kwargs": {"split": "train"},
        "test_kwargs": {"split": "test"},
        "train_per_class": None,
        "test_per_class": None,
        "batch_size": 64,
        "epochs": 500,
        "patience": 80,
    },
}


def get_transform(is_train, dataset_name):
    """根据数据集返回transform"""
    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

    if is_train:
        base = [
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(10),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.ToTensor(),
        ]
    else:
        base = [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
        ]

    # MNIST需要灰度图转3通道
    if dataset_name == "MNIST":
        base.append(transforms.Lambda(lambda x: x.repeat(3, 1, 1)))

    base.append(normalize)
    return transforms.Compose(base)


def load_and_sample(dataset_name):
    """加载数据集并按类采样"""
    cfg = DATASET_CONFIGS[dataset_name]

    train_transform = get_transform(True, dataset_name)
    test_transform = get_transform(False, dataset_name)

    train_dataset = cfg["loader_fn"](
        root=cfg["root"], download=True, transform=train_transform, **cfg["train_kwargs"]
    )
    test_dataset = cfg["loader_fn"](
        root=cfg["root"], download=True, transform=test_transform, **cfg["test_kwargs"]
    )

    random.seed(42)

    # 按类别采样
    def sample(dataset, per_class):
        if per_class is None:
            return list(range(len(dataset)))
        indices = []
        for c in range(10):
            if hasattr(dataset, "targets"):
                all_labels = dataset.targets
            else:
                all_labels = dataset.labels
            c_list = [i for i, l in enumerate(all_labels) if (l.item() if hasattr(l, "item") else l) == c]
            random.shuffle(c_list)
            indices.extend(c_list[:per_class])
        return indices

    train_indices = sample(train_dataset, cfg["train_per_class"])
    test_indices = sample(test_dataset, cfg["test_per_class"])

    train_loader = DataLoader(Subset(train_dataset, train_indices), batch_size=cfg["batch_size"], shuffle=True)
    test_loader = DataLoader(Subset(test_dataset, test_indices), batch_size=cfg["batch_size"], shuffle=False)

    return train_loader, test_loader, len(train_indices), len(test_indices)


def train_on_dataset(dataset_name, device):
    """在单个数据集上训练CNN"""
    cfg = DATASET_CONFIGS[dataset_name]

    print(f"\n{'='*70}")
    print(f"  数据集: {dataset_name}")
    print(f"{'='*70}")

    # 加载数据
    train_loader, test_loader, n_train, n_test = load_and_sample(dataset_name)
    print(f"  训练集: {n_train} 张 | 测试集: {n_test} 张")

    # 创建模型
    model = CNNControl(num_classes=10, dropout=0.5).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  参数量: {total_params:,} (可训练: {trainable_params:,})")

    optimizer = Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=0.001, weight_decay=1e-4)
    scheduler = ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=5)

    # 实验目录
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base_dir = os.path.join(PROJECT_ROOT, "results")
    exp_dir = os.path.join(base_dir, f"CNN_{dataset_name}_{timestamp}")
    ckpt_dir = os.path.join(exp_dir, "checkpoints")
    log_dir = os.path.join(exp_dir, "logs")
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)

    # 训练
    epochs = cfg["epochs"]
    patience = cfg["patience"]
    best_acc = 0.0
    best_auc = 0.0
    best_epoch = 0
    no_improve = 0
    training_log = []

    print(f"\n  开始训练 (最多{epochs}轮)...")
    print(f"  结果保存至: {exp_dir}\n")

    for epoch in range(epochs):
        model.train()
        total_loss = 0
        correct_train = 0
        total_train = 0

        pbar = tqdm(train_loader, desc=f"[{dataset_name}] Epoch {epoch+1}/{epochs}")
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

            pbar.set_postfix({
                "loss": f"{loss.item():.4f}",
                "acc": f"{correct_train/total_train:.4f}"
            })

        train_acc = correct_train / total_train
        test_acc, test_auc = evaluate(model, test_loader, device, 10)
        scheduler.step(test_acc)

        epoch_log = {
            "epoch": epoch + 1,
            "train_loss": round(total_loss / len(train_loader), 4),
            "train_accuracy": round(train_acc, 4),
            "test_accuracy": round(test_acc, 4),
            "test_auc": round(test_auc, 4),
        }
        training_log.append(epoch_log)

        if test_acc > best_acc:
            best_acc = test_acc
            best_auc = test_auc
            best_epoch = epoch + 1
            no_improve = 0
            torch.save({
                "dataset": dataset_name,
                "model": "CNNControl",
                "epoch": best_epoch,
                "model_state_dict": model.state_dict(),
                "test_accuracy": best_acc,
                "test_auc": best_auc,
            }, os.path.join(ckpt_dir, "best_model.pth"))
            print(f"\n  ✓ 新最佳 | Acc: {best_acc:.4f} | AUC: {best_auc:.4f}")
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"  早停触发（{patience}轮无改善）")
                break

        if (epoch + 1) % 5 == 0:
            print(f"  Epoch {epoch+1:3d} | Loss: {total_loss/len(train_loader):.4f} | "
                  f"Train Acc: {train_acc:.4f} | Test Acc: {test_acc:.4f} | AUC: {test_auc:.4f}")

    # 保存日志
    with open(os.path.join(log_dir, "training_log.json"), "w") as f:
        json.dump(training_log, f, indent=2)

    # 保存最终模型
    torch.save({
        "dataset": dataset_name,
        "model": "CNNControl",
        "model_state_dict": model.state_dict(),
        "best_test_accuracy": best_acc,
        "best_test_auc": best_auc,
        "best_epoch": best_epoch,
    }, os.path.join(ckpt_dir, "final_model.pth"))

    # 训练总结
    summary = {
        "dataset": dataset_name,
        "model": "CNNControl (ResNet50 + GlobalAvgPool)",
        "total_epochs": epoch + 1,
        "best_test_accuracy": round(best_acc, 4),
        "best_test_auc": round(best_auc, 4),
        "best_epoch": best_epoch,
        "total_parameters": total_params,
        "trainable_parameters": trainable_params,
        "train_samples": n_train,
        "test_samples": n_test,
        "device": str(device),
        "completion_time": datetime.now().isoformat()
    }
    with open(os.path.join(exp_dir, "training_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n  {dataset_name} 完成！最佳准确率: {best_acc:.4f} (第{best_epoch}轮) | AUC: {best_auc:.4f}")

    return summary


def print_comparison_table(all_results):
    """打印三个数据集的对比结果"""
    print(f"\n\n{'='*75}")
    print(f"          🌟 CNN 三数据集对比结果 🌟")
    print(f"{'='*75}")
    print(f"{'数据集':<12} {'最佳准确率':<16} {'最佳AUC':<16} {'最佳轮次':<12} {'可训练参数量':<14}")
    print(f"{'-'*70}")

    sorted_results = sorted(all_results, key=lambda x: x["best_test_accuracy"], reverse=True)
    for i, r in enumerate(sorted_results):
        params_str = f"{r['trainable_parameters']/1000:.1f}K"
        print(f"{r['dataset']:<12} {r['best_test_accuracy']:.4f}          {r['best_test_auc']:.4f}          {r['best_epoch']:<8}  {params_str:<14}")

    print(f"{'-'*70}")
    print(f"模型: CNNControl (ResNet50 + GlobalAvgPool) — 与GNN共享特征提取器")
    print(f"{'='*75}")


def main():
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"{'='*70}")
    print(f"  CNN 三数据集对比训练")
    print(f"  设备: {device}")
    print(f"  时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  模型: CNNControl (ResNet50 + GlobalAvgPool)")
    print(f"{'='*70}")
    print(f"  将依次训练: MNIST -> CIFAR-10 -> STL10\n")

    datasets_order = ["MNIST", "CIFAR-10", "STL10"]
    all_results = []
    start_time = datetime.now()

    for ds_name in datasets_order:
        result = train_on_dataset(ds_name, device)
        all_results.append(result)

    total_time = datetime.now() - start_time

    print_comparison_table(all_results)
    print(f"\n总训练时间: {total_time}")

    # 保存全局对比结果
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base_dir = os.path.join(PROJECT_ROOT, "results")
    compare_dir = os.path.join(base_dir, f"CNN_compare_{timestamp}")
    os.makedirs(compare_dir, exist_ok=True)

    comparison = {
        "experiment": "CNN 三数据集对比",
        "model": "CNNControl (ResNet50 + GlobalAvgPool)",
        "timestamp": datetime.now().isoformat(),
        "total_training_time": str(total_time),
        "results": all_results,
        "ranking": [
            {
                "rank": i + 1,
                "dataset": r["dataset"],
                "best_test_accuracy": r["best_test_accuracy"],
                "best_test_auc": r["best_test_auc"],
            }
            for i, r in enumerate(sorted(all_results, key=lambda x: x["best_test_accuracy"], reverse=True))
        ]
    }

    with open(os.path.join(compare_dir, "comparison_summary.json"), "w") as f:
        json.dump(comparison, f, indent=2)

    # 生成Markdown报告
    report_path = os.path.join(compare_dir, "comparison_report.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("# CNN 三数据集对比实验报告\n\n")
        f.write(f"**实验时间**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        f.write(f"**总训练时间**: {total_time}\n\n")
        f.write(f"**模型**: CNNControl (ResNet50 + GlobalAvgPool) — 与GNN共享特征提取器\n\n")
        f.write("## 结果对比\n\n")
        f.write("| 排名 | 数据集 | 最佳准确率 | 最佳AUC | 最佳轮次 | 参数量 |\n")
        f.write("|------|--------|-----------|---------|---------|--------|\n")
        for i, r in enumerate(sorted(all_results, key=lambda x: x["best_test_accuracy"], reverse=True)):
            params_str = f"{r['trainable_parameters']/1000:.1f}K"
            medal = ["🥇", "🥈", "🥉"][i] if i < 3 else ""
            f.write(f"| {medal} | {r['dataset']} | {r['best_test_accuracy']:.4f} | {r['best_test_auc']:.4f} | {r['best_epoch']} | {params_str} |\n")

    print(f"\n对比报告已保存: {report_path}")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
