"""
消融实验脚本 - 对比不同max_nodes和不同模型的效果
自动测试多个max_nodes值（如 30, 50, 80），每个值跑4个模型，生成完整对比报告
"""
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import json
import random
import copy
import numpy as np
from datetime import datetime
from torch.optim.lr_scheduler import ReduceLROnPlateau
import torch
import torch.nn.functional as F
from torch.optim import Adam
from torch.cuda.amp import GradScaler
from torch_geometric.loader import DataLoader
from tqdm import tqdm
from sklearn.metrics import roc_auc_score

from gcn_model import GCNModel
from gat_model import GATModel
from gin_model import GINModel
from sage_model import GraphSAGEModel
from dataset_builder import build_dataset
from config import config


# 要对比的max_nodes值（可修改）
MAX_NODES_VALUES = [30, 50, 100]

# 模型列表
MODEL_TYPES = ['GCN', 'GAT', 'GIN', 'GraphSAGE']

MODEL_MAP = {
    'GCN': GCNModel,
    'GAT': GATModel,
    'GIN': GINModel,
    'GraphSAGE': GraphSAGEModel,
}

MODEL_DESCRIPTIONS = {
    'GCN': '图卷积网络，最经典GNN，基于度的归一化聚合',
    'GAT': '图注意力网络，使用多头注意力机制自适应学习邻居节点重要性',
    'GIN': '图同构网络，使用MLP作为更新函数，表达能力最强（与WL-test等价）',
    'GraphSAGE': '采样聚合网络，通过采样邻居进行聚合，效率高适合大规模图',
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


def train_single_model(model_type, train_loader, test_loader, device, experiment_dir, max_nodes):
    print(f"\n{'=' * 70}")
    print(f"  开始训练: {model_type}  (max_nodes={max_nodes})")
    print(f"  特点: {MODEL_DESCRIPTIONS.get(model_type, '')}")
    print(f"{'=' * 70}")

    ModelClass = MODEL_MAP[model_type]
    model = ModelClass(
        in_dim=2048,
        hidden=config['hidden_dim'],
        num_classes=config['num_classes'],
        dropout=config.get('dropout', 0.5)
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  模型参数量: {total_params:,} (可训练: {trainable_params:,})")

    optimizer = Adam(model.parameters(), lr=config['learning_rate'],
                    weight_decay=config.get('weight_decay', 1e-4))
    scheduler = ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=5)

    patience = config.get('patience', 100)
    epochs_without_improvement = 0
    best_test_acc = 0.0
    best_test_auc = 0.0
    best_epoch = 0

    if device.type == 'cuda':
        scaler = GradScaler()
    else:
        scaler = None

    model_dir = os.path.join(experiment_dir, f"nodes{max_nodes}", model_type)
    checkpoints_dir = os.path.join(model_dir, "checkpoints")
    logs_dir = os.path.join(model_dir, "logs")
    os.makedirs(checkpoints_dir, exist_ok=True)
    os.makedirs(logs_dir, exist_ok=True)

    training_log = []

    for epoch in range(config['epochs']):
        model.train()
        total_loss = 0
        correct_train = 0
        total_train = 0

        pbar = tqdm(train_loader, desc=f"[{model_type}|nodes={max_nodes}] Epoch {epoch+1}/{config['epochs']}")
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
        }
        training_log.append(epoch_log)

        if test_acc > best_test_acc:
            best_test_acc = test_acc
            best_test_auc = test_auc
            best_epoch = epoch + 1
            epochs_without_improvement = 0

            torch.save({
                'model_type': model_type,
                'max_nodes': max_nodes,
                'epoch': best_epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'test_accuracy': best_test_acc,
                'test_auc': best_test_auc,
                'config': config
            }, os.path.join(checkpoints_dir, "best_model.pth"))

            print(f"\n  ✓ 新最佳 [{model_type}|nodes={max_nodes}] | Acc: {best_test_acc:.4f} | AUC: {best_test_auc:.4f}")
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                print(f"  早停触发（{patience}轮无改善）")
                break

        if (epoch + 1) % config.get('save_every', 10) == 0:
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
            }, os.path.join(checkpoints_dir, f"checkpoint_epoch_{epoch+1}.pth"))

        if (epoch + 1) % 10 == 0:
            print(f"  Epoch {epoch+1:3d} | Loss: {avg_train_loss:.4f} | "
                  f"Train Acc: {train_acc:.4f} | Test Acc: {test_acc:.4f} | "
                  f"Test AUC: {test_auc:.4f}")

    with open(os.path.join(logs_dir, "training_log.json"), 'w') as f:
        json.dump(training_log, f, indent=2)

    result = {
        'max_nodes': max_nodes,
        'model_type': model_type,
        'best_test_accuracy': round(best_test_acc, 4),
        'best_test_auc': round(best_test_auc, 4),
        'best_epoch': best_epoch,
        'total_epochs_trained': epoch + 1,
        'final_test_accuracy': round(test_acc, 4),
        'final_test_auc': round(test_auc, 4),
        'total_parameters': total_params,
        'trainable_parameters': trainable_params,
    }

    with open(os.path.join(model_dir, "result.json"), 'w') as f:
        json.dump(result, f, indent=2)

    print(f"\n  [{model_type}|nodes={max_nodes}] 训练完成！")
    print(f"    最佳测试准确率: {best_test_acc:.4f} (第{best_epoch}轮)")
    print(f"    最佳测试AUC:    {best_test_auc:.4f}")

    return result


def print_ablation_results(all_results):
    """打印消融实验的表格（按max_nodes分组，每组内按准确率排序）"""
    print("\n\n" + "=" * 90)
    print("              🌟 消融实验：不同max_nodes × 不同GNN模型对比 🌟")
    print("=" * 90)

    # 按max_nodes分组
    node_values = sorted(set(r['max_nodes'] for r in all_results))

    # 表头
    header = f"{'max_nodes':<12}"
    for model in MODEL_TYPES:
        header += f"  {model:<14}"
    print(header)
    print("-" * 90)

    for n in node_values:
        row = f"{n:<12}"
        for model in MODEL_TYPES:
            matches = [r for r in all_results if r['max_nodes'] == n and r['model_type'] == model]
            if matches:
                acc = matches[0]['best_test_accuracy']
                row += f"  {acc:<14.4f}"
            else:
                row += f"  {'N/A':<14}"
        print(row)

    print("-" * 90)

    # 计算每个max_nodes的平均准确率
    print(f"{'平均值':<12}", end="")
    for model in MODEL_TYPES:
        vals = [r['best_test_accuracy'] for r in all_results if r['model_type'] == model]
        if vals:
            avg = np.mean(vals)
            print(f"  {avg:<14.4f}", end="")
        else:
            print(f"  {'N/A':<14}", end="")
    print()

    print("=" * 90)

    # 找出全局最佳配置
    best_config = max(all_results, key=lambda x: x['best_test_accuracy'])
    print(f"\n🥇 全局最佳: {best_config['model_type']} (max_nodes={best_config['max_nodes']})")
    print(f"   准确率: {best_config['best_test_accuracy']:.4f}  AUC: {best_config['best_test_auc']:.4f}")

    print("=" * 90)
    print()

    # 纵向对比：同一个模型在不同max_nodes下的表现
    print("📊 纵向对比（同一模型，不同max_nodes）：")
    print("-" * 70)
    for model in MODEL_TYPES:
        vals = [(r['max_nodes'], r['best_test_accuracy']) for r in all_results if r['model_type'] == model]
        vals.sort()
        nodes_str = " → ".join([f"n={n}: {acc:.4f}" for n, acc in vals])
        print(f"  {model:<12}: {nodes_str}")
    print("-" * 70)


def main():
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"设备: {device}")
    print(f"配置: {json.dumps(config, indent=2)}")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    base_save_dir = os.path.join(project_root, "results")
    experiment_dir = os.path.join(base_save_dir, f"ablation_nodes_{timestamp}")
    os.makedirs(experiment_dir, exist_ok=True)

    # 保存实验配置
    ablation_config = {
        'max_nodes_values': MAX_NODES_VALUES,
        'model_types': MODEL_TYPES,
        'base_config': config,
    }
    with open(os.path.join(experiment_dir, "ablation_config.json"), 'w') as f:
        json.dump(ablation_config, f, indent=2)

    print(f"\n{'=' * 70}")
    print(f"  消融实验开始")
    print(f"  max_nodes 值: {MAX_NODES_VALUES}")
    print(f"  模型: {MODEL_TYPES}")
    print(f"  总组合数: {len(MAX_NODES_VALUES) * len(MODEL_TYPES)}")
    print(f"{'=' * 70}")

    all_results = []
    start_time = datetime.now()

    for max_nodes in MAX_NODES_VALUES:
        print(f"\n{'#' * 70}")
        print(f"  ### 阶段: max_nodes = {max_nodes}")
        print(f"{'#' * 70}")

        # 每次使用不同的max_nodes重新构建数据集
        original_max_nodes = config.get('max_nodes', 50)
        config['max_nodes'] = max_nodes

        print(f"  加载数据集 (max_nodes={max_nodes})...")
        train_loader, test_loader = build_dataset()
        print(f"  训练集大小: {len(train_loader.dataset)}")
        print(f"  测试集大小: {len(test_loader.dataset)}")

        for model_type in MODEL_TYPES:
            result = train_single_model(model_type, train_loader, test_loader, device, experiment_dir, max_nodes)
            all_results.append(result)

    # 恢复原始配置
    config['max_nodes'] = original_max_nodes

    total_time = datetime.now() - start_time

    # 打印消融实验结果
    print_ablation_results(all_results)

    print(f"\n总训练时间: {total_time}")
    print(f"实验目录: {experiment_dir}")

    # 保存所有结果
    with open(os.path.join(experiment_dir, "all_results.json"), 'w') as f:
        json.dump(all_results, f, indent=2)

    # 生成Markdown报告
    report_path = os.path.join(experiment_dir, "ablation_report.md")
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("# 消融实验报告：max_nodes × GNN模型对比\n\n")
        f.write(f"**实验时间**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        f.write(f"**总训练时间**: {total_time}\n\n")
        f.write("## 实验目的\n\n")
        f.write("对比不同超像素数量（max_nodes）对四种GNN模型性能的影响，找出最佳配置。\n\n")
        f.write("## 实验配置\n\n")
        f.write(f"- max_nodes 值: {MAX_NODES_VALUES}\n")
        f.write(f"- 模型: {MODEL_TYPES}\n")
        f.write(f"- 总计: {len(MAX_NODES_VALUES)} × {len(MODEL_TYPES)} = {len(MAX_NODES_VALUES) * len(MODEL_TYPES)} 组训练\n\n")
        f.write("### 基础配置\n\n")
        f.write(f"```json\n{json.dumps(config, indent=2)}\n```\n\n")

        # 主对比表
        f.write("## 结果对比表\n\n")
        f.write("| max_nodes |")
        for model in MODEL_TYPES:
            f.write(f" {model} |")
        f.write("\n|-----------|")
        for _ in MODEL_TYPES:
            f.write("--------|")
        f.write("\n")

        node_values = sorted(set(r['max_nodes'] for r in all_results))
        for n in node_values:
            f.write(f"| {n} |")
            for model in MODEL_TYPES:
                matches = [r for r in all_results if r['max_nodes'] == n and r['model_type'] == model]
                if matches:
                    acc = matches[0]['best_test_accuracy']
                    auc = matches[0]['best_test_auc']
                    f.write(f" {acc:.4f} ({auc:.4f}) |")
                else:
                    f.write(" N/A |")
            f.write("\n")

        f.write("\n## 纵向对比（同一模型，不同max_nodes）\n\n")
        for model in MODEL_TYPES:
            vals = [(r['max_nodes'], r['best_test_accuracy']) for r in all_results if r['model_type'] == model]
            vals.sort()
            f.write(f"### {model}\n\n")
            f.write("| max_nodes | 最佳准确率 | 最佳AUC |\n")
            f.write("|-----------|-----------|--------|\n")
            for n, acc in vals:
                auc_val = [r['best_test_auc'] for r in all_results if r['max_nodes'] == n and r['model_type'] == model][0]
                f.write(f"| {n} | {acc:.4f} | {auc_val:.4f} |\n")
            f.write("\n")

        # 最佳配置总结
        best_config = max(all_results, key=lambda x: x['best_test_accuracy'])
        f.write("## 最佳配置\n\n")
        f.write(f"- **模型**: {best_config['model_type']}\n")
        f.write(f"- **max_nodes**: {best_config['max_nodes']}\n")
        f.write(f"- **最佳准确率**: {best_config['best_test_accuracy']:.4f}\n")
        f.write(f"- **最佳AUC**: {best_config['best_test_auc']:.4f}\n")
        f.write(f"- **达到最佳轮次**: 第{best_config['best_epoch']}轮\n\n")

        # 每个max_nodes的最佳模型
        f.write("## 每个max_nodes的最佳模型\n\n")
        f.write("| max_nodes | 最优模型 | 最佳准确率 | 最佳AUC |\n")
        f.write("|-----------|---------|-----------|--------|\n")
        for n in node_values:
            group = [r for r in all_results if r['max_nodes'] == n]
            best = max(group, key=lambda x: x['best_test_accuracy'])
            f.write(f"| {n} | {best['model_type']} | {best['best_test_accuracy']:.4f} | {best['best_test_auc']:.4f} |\n")
        f.write("\n")

        f.write("## 结论\n\n")
        f.write("1. **模型排名**：对比不同模型在相同max_nodes下的表现\n")
        f.write("2. **节点数影响**：分析max_nodes变化对准确率的影响趋势\n")
        f.write("3. **最佳组合**：找出最优的模型+max_nodes配置\n")

    print(f"\n消融实验报告已保存: {report_path}")
    print("=" * 90)


if __name__ == '__main__':
    main()
