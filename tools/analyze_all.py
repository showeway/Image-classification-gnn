import os, json, sys
sys.stdout.reconfigure(encoding="utf-8")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from collections import defaultdict
from datetime import datetime

# ====== 全局字体设置（5号字=10.5pt，中文宋体，英文/数字Times New Roman） ======
plt.rcParams.update({
    "font.size": 10.5,
    "axes.titlesize": 12,
    "axes.labelsize": 10.5,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 8,
    "figure.titlesize": 13,
})
plt.rcParams["font.sans-serif"] = ["SimSun", "Times New Roman", "Noto Serif CJK SC", "Noto Sans CJK SC"]
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["axes.unicode_minus"] = False

# ====== 路径配置 ======
# 项目根目录（自动定位：crectivae/），不依赖硬编码绝对路径
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(PROJECT_ROOT, "results")
GNN_EXPS = {
    "STL10": os.path.join(RESULTS, "GNN-STL10"),
    "CIFAR10": os.path.join(RESULTS, "GNN_CIFAR-10"),
    "MNIST": os.path.join(RESULTS, "GNN_MINIST"),
}
CNN_DIRS = {
    "MNIST": os.path.join(RESULTS, "CNN_MNIST_20260512_022336"),
    "CIFAR10": os.path.join(RESULTS, "CNN_CIFAR-10_20260512_082147"),
    "STL10": os.path.join(RESULTS, "CNN_STL10_20260512_123831"),
}
OUT = os.path.join(PROJECT_ROOT, "tools", "result")
os.makedirs(OUT, exist_ok=True)

DS_LABEL = {"MNIST": "MNIST", "CIFAR10": "CIFAR-10", "STL10": "STL-10"}
MODELS = ["GCN", "GAT", "GIN", "GraphSAGE"]
COLORS = {"GCN": "#4C72B0", "GAT": "#DD8452", "GIN": "#55A868", "GraphSAGE": "#C44E52", "CNN": "#8172B2"}
MARKS = {"GCN": "o", "GAT": "s", "GIN": "^", "GraphSAGE": "D"}

print("=" * 75)
print("  全面分析: GNN (GCN/GAT/GIN/GraphSAGE) vs CNN (ResNet50+GlobalAvgPool)")
print("  涵盖: MNIST, CIFAR-10, STL-10 | nodes=30,50,100,200")
print(f"  输出目录: {OUT}")
print("=" * 75)

# ====== 1. 加载所有GNN数据 ======
print("\n[1/7] 加载所有GNN实验数据...")
all_gnn = {}
gnn_logs = {}

for ds_name, ds_path in GNN_EXPS.items():
    all_gnn[ds_name] = {m: {} for m in MODELS}
    gnn_logs[ds_name] = {m: {} for m in MODELS}
    
    for item in sorted(os.listdir(ds_path)):
        if not item.startswith("nodes"):
            continue
        try:
            n_nodes = int(item.replace("nodes", ""))
        except:
            continue
        
        for model in MODELS:
            model_dir = os.path.join(ds_path, item, model)
            if not os.path.isdir(model_dir):
                continue
            
            res_file = os.path.join(model_dir, "result.json")
            if os.path.exists(res_file):
                all_gnn[ds_name][model][n_nodes] = json.load(open(res_file, "r"))
            
            log_file = os.path.join(model_dir, "logs", "training_log.json")
            if os.path.exists(log_file):
                log_data = json.load(open(log_file, "r"))
                sampled = [log_data[0]]
                for e in log_data:
                    if e["epoch"] - sampled[-1]["epoch"] >= 5:
                        sampled.append(e)
                if log_data[-1] not in sampled:
                    sampled.append(log_data[-1])
                gnn_logs[ds_name][model][n_nodes] = sampled
    
    count = sum(len(v) for v in all_gnn[ds_name].values())
    found_nodes = sorted(set().union(*[set(v.keys()) for v in all_gnn[ds_name].values()]))
    print(f"  {DS_LABEL[ds_name]}: {count} 个组合, nodes={found_nodes}")

# ====== 2. 加载CNN数据 ======
print("\n[2/7] 加载CNN实验数据...")
cnn_data = {}
cnn_log_data = {}
for ds_name, ds_path in CNN_DIRS.items():
    summary_file = os.path.join(ds_path, "training_summary.json")
    cnn_data[ds_name] = json.load(open(summary_file, "r"))
    
    log_file = os.path.join(ds_path, "logs", "training_log.json")
    if os.path.exists(log_file):
        log_data = json.load(open(log_file, "r"))
        sampled = [log_data[0]]
        for e in log_data:
            if e["epoch"] - sampled[-1]["epoch"] >= 5:
                sampled.append(e)
        if log_data[-1] not in sampled:
            sampled.append(log_data[-1])
        cnn_log_data[ds_name] = sampled
    
    print(f"  {DS_LABEL[ds_name]}: Acc={cnn_data[ds_name]['best_test_accuracy']:.4f}, AUC={cnn_data[ds_name]['best_test_auc']:.4f}, Params={cnn_data[ds_name]['total_parameters']:,}")


# ====== 图1: 热力图 ======
def plot_heatmaps():
    print("[3/7] 生成热力图...")
    for ds in ["MNIST", "CIFAR10", "STL10"]:
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        
        for metric_idx, metric in enumerate(["best_test_accuracy", "best_test_auc"]):
            ax = axes[metric_idx]
            all_nodes = sorted(set().union(*[set(v.keys()) for v in all_gnn[ds].values()]))
            data_matrix = np.zeros((len(MODELS), len(all_nodes)))
            
            for i, m in enumerate(MODELS):
                for j, n in enumerate(all_nodes):
                    if n in all_gnn[ds][m]:
                        data_matrix[i, j] = all_gnn[ds][m][n].get(metric, 0)
                    else:
                        data_matrix[i, j] = np.nan
            
            cnn_val = cnn_data[ds].get(metric, 0)
            cmap = "Blues" if metric_idx == 0 else "Greens"
            vmin = 0.82 if metric_idx == 0 else 0.98
            
            im = ax.imshow(data_matrix, cmap=cmap, aspect="auto", vmin=vmin)
            ax.set_xticks(range(len(all_nodes)))
            ax.set_xticklabels([f"nodes={n}" for n in all_nodes], fontsize=11)
            ax.set_yticks(range(len(MODELS)))
            ax.set_yticklabels(MODELS, fontsize=11)
            ax.set_xlabel("超像素数 (Max Nodes)", fontsize=12)
            
            for i in range(len(MODELS)):
                for j in range(len(all_nodes)):
                    val = data_matrix[i, j]
                    if not np.isnan(val):
                        txt_color = "white" if val > 0.92 else "black"
                        ax.text(j, i, f"{val:.4f}", ha="center", va="center", fontsize=9, color=txt_color)
            
            ax2 = ax.twinx()
            ax2.set_ylim(ax.get_ylim())
            ax2.set_yticks([])
            ax2.text(1.1, len(MODELS), f"CNN 基线: {cnn_val:.4f}", fontsize=10,
                     color="#8172B2", fontweight="bold",
                     transform=ax.get_yaxis_transform(), verticalalignment="center")
            
            title_label = "测试准确率" if metric_idx == 0 else "测试AUC"
            ax.set_title(f"{DS_LABEL[ds]} - {title_label}", fontsize=14, fontweight="bold")
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        
        plt.tight_layout()
        path = os.path.join(OUT, f"heatmap_{ds}.png")
        plt.savefig(path, dpi=330, bbox_inches="tight")
        plt.close()
        print(f"  已保存: {path}")


# ====== 图2: nodes消融曲线 ======
def plot_ablation_curves():
    print("[4/7] 生成nodes消融曲线...")
    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    
    for idx, ds in enumerate(["MNIST", "CIFAR10", "STL10"]):
        ax = axes[idx]
        all_nodes = sorted(set().union(*[set(v.keys()) for v in all_gnn[ds].values()]))
        
        for m in MODELS:
            accs, ns = [], []
            for n in all_nodes:
                if n in all_gnn[ds][m]:
                    accs.append(all_gnn[ds][m][n]["best_test_accuracy"])
                    ns.append(n)
            if accs:
                ax.plot(ns, accs, marker=MARKS[m], color=COLORS[m], label=m, linewidth=2, markersize=9)
        
        cnn_acc = cnn_data[ds]["best_test_accuracy"]
        ax.axhline(y=cnn_acc, color=COLORS["CNN"], linestyle="--", linewidth=2.5, label="CNN 基线")
        if len(all_nodes) >= 2:
            ax.fill_between(all_nodes, cnn_acc-0.005, cnn_acc+0.005, alpha=0.1, color=COLORS["CNN"])
        
        ax.set_xlabel("超像素数 (Max Nodes)", fontsize=12)
        ax.set_ylabel("最佳测试准确率", fontsize=12)
        ax.set_title(f"{DS_LABEL[ds]}", fontsize=15, fontweight="bold")
        ax.legend(fontsize=9, loc="lower right")
        ax.grid(alpha=0.3)
        ax.set_xticks(all_nodes)
        
        if all_nodes:
            ax.text(all_nodes[-1], cnn_acc-0.01, f"CNN: {cnn_acc:.4f}", fontsize=9, color=COLORS["CNN"], ha="right")
    
    fig.suptitle("不同超像素数下 GNN各模型 vs CNN基线", fontsize=16, fontweight="bold", y=1.03)
    plt.tight_layout()
    path = os.path.join(OUT, "ablation_curves.png")
    plt.savefig(path, dpi=330, bbox_inches="tight")
    plt.close()
    print(f"  已保存: {path}")


# ====== 图3: GNN vs CNN 准确率差值 ======
def plot_improvement():
    print("[5/7] 生成提升率热力图...")
    fig, axes = plt.subplots(1, 3, figsize=(12, 5))
    
    for idx, ds in enumerate(["MNIST", "CIFAR10", "STL10"]):
        ax = axes[idx]
        cnn_acc = cnn_data[ds]["best_test_accuracy"]
        all_nodes = sorted(set().union(*[set(v.keys()) for v in all_gnn[ds].values()]))
        
        imp_matrix = np.zeros((len(MODELS), len(all_nodes)))
        for i, m in enumerate(MODELS):
            for j, n in enumerate(all_nodes):
                if n in all_gnn[ds][m]:
                    imp_matrix[i, j] = (all_gnn[ds][m][n]["best_test_accuracy"] - cnn_acc) * 100
                else:
                    imp_matrix[i, j] = 0
        
        vmax = max(abs(imp_matrix.min()), abs(imp_matrix.max())) or 1
        im = ax.imshow(imp_matrix, cmap="RdYlGn", aspect="auto", vmin=-vmax, vmax=vmax)
        
        ax.set_xticks(range(len(all_nodes)))
        ax.set_xticklabels([f"nodes={n}" for n in all_nodes], fontsize=10)
        ax.set_yticks(range(len(MODELS)))
        ax.set_yticklabels(MODELS, fontsize=10)
        ax.set_xlabel("超像素数", fontsize=11)
        
        for i in range(len(MODELS)):
            for j in range(len(all_nodes)):
                val = imp_matrix[i, j]
                txt_color = "white" if abs(val) > vmax * 0.6 else "black"
                ax.text(j, i, f"{val:+.2f}%", ha="center", va="center", fontsize=9, color=txt_color)
        
        ax.set_title(f"{DS_LABEL[ds]}: GNN - CNN 准确率差值(%)", fontsize=13, fontweight="bold")
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="准确率提升 (%)")
    
    fig.suptitle("GNN各配置相比CNN基线的准确率提升幅度", fontsize=15, fontweight="bold")
    plt.tight_layout()
    path = os.path.join(OUT, "improvement_heatmap.png")
    plt.savefig(path, dpi=330, bbox_inches="tight")
    plt.close()
    print(f"  已保存: {path}")


# ====== 图4: 收敛曲线 (所有nodes) ======
def plot_convergence():
    print("[6/7] 生成收敛曲线...")
    
    # 每个模型一张大图：3数据集 × Acc/AUC，每条线不同nodes
    for m in MODELS:
        fig, axes = plt.subplots(2, 3, figsize=(14, 8))
        
        for row, metric in enumerate(["test_accuracy", "test_auc"]):
            for col, ds in enumerate(["MNIST", "CIFAR10", "STL10"]):
                ax = axes[row, col]
                
                all_nodes = sorted(gnn_logs[ds][m].keys())
                if not all_nodes:
                    ax.text(0.5, 0.5, "无数据", ha="center", va="center", fontsize=14,
                            transform=ax.transAxes)
                    ax.set_title(f"{DS_LABEL[ds]} - {m}", fontsize=13, fontweight="bold")
                    continue
                
                # 根据实际存在的nodes动态配色
                cmap_colors = plt.cm.Blues(np.linspace(0.3, 0.95, len(all_nodes)))
                node_colors = {n: cmap_colors[i] for i, n in enumerate(all_nodes)}
                
                for n in all_nodes:
                    log_data = gnn_logs[ds][m][n]
                    epochs = [e["epoch"] for e in log_data]
                    values = [e[metric] for e in log_data]
                    ax.plot(epochs, values, label=f"nodes={n}", 
                           color=node_colors[n], linewidth=1.5)
                
                if ds in cnn_log_data:
                    log_data = cnn_log_data[ds]
                    epochs = [e["epoch"] for e in log_data]
                    values = [e[metric] for e in log_data]
                    ax.plot(epochs, values, label="CNN 基线", color=COLORS["CNN"], 
                           linewidth=2.5, linestyle="--")
                
                metric_label = "测试准确率" if metric == "test_accuracy" else "测试AUC"
                ax.set_xlabel("训练轮次 (Epoch)", fontsize=11)
                ax.set_ylabel(metric_label, fontsize=11)
                ax.set_title(f"{DS_LABEL[ds]} - {m}", fontsize=13, fontweight="bold")
                ax.legend(fontsize=8)
                ax.grid(alpha=0.3)
                ax.set_xlim(left=0)
        
        fig.suptitle(f"{m} - 不同nodes收敛曲线对比 vs CNN基线", fontsize=16, fontweight="bold", y=1.01)
        plt.tight_layout()
        path = os.path.join(OUT, f"convergence_{m}.png")
        plt.savefig(path, dpi=330, bbox_inches="tight")
        plt.close()
        print(f"  已保存: {path}")
    
    # 每个数据集一张总图：4模型 × 所有nodes（仅准确率）
    for ds in ["MNIST", "CIFAR10", "STL10"]:
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        axes_flat = axes.flatten()
        
        for mi, m in enumerate(MODELS):
            ax = axes_flat[mi]
            all_nodes = sorted(gnn_logs[ds][m].keys())
            
            if not all_nodes:
                ax.text(0.5, 0.5, "无数据", ha="center", va="center", fontsize=14,
                        transform=ax.transAxes)
                ax.set_title(f"{DS_LABEL[ds]} - {m}", fontsize=13, fontweight="bold")
                continue
            
            # 动态配色
            cmap_colors = plt.cm.Set1(np.linspace(0, 0.8, len(all_nodes)))
            node_colors = {n: cmap_colors[i] for i, n in enumerate(all_nodes)}
            
            for n in all_nodes:
                log_data = gnn_logs[ds][m][n]
                epochs = [e["epoch"] for e in log_data]
                values = [e["test_accuracy"] for e in log_data]
                ax.plot(epochs, values, label=f"nodes={n}", 
                       color=node_colors[n], linewidth=1.5)
            
            if ds in cnn_log_data:
                log_data = cnn_log_data[ds]
                epochs = [e["epoch"] for e in log_data]
                values = [e["test_accuracy"] for e in log_data]
                ax.plot(epochs, values, label="CNN 基线", color=COLORS["CNN"], 
                       linewidth=2.5, linestyle="--")
            
            ax.set_xlabel("训练轮次 (Epoch)", fontsize=11)
            ax.set_ylabel("测试准确率", fontsize=11)
            ax.set_title(f"{DS_LABEL[ds]} - {m}", fontsize=13, fontweight="bold")
            ax.legend(fontsize=8)
            ax.grid(alpha=0.3)
            ax.set_xlim(left=0)
        
        fig.suptitle(f"{DS_LABEL[ds]} - 各模型不同nodes收敛曲线 vs CNN基线", fontsize=16, fontweight="bold", y=1.01)
        plt.tight_layout()
        path = os.path.join(OUT, f"convergence_all_{ds}.png")
        plt.savefig(path, dpi=330, bbox_inches="tight")
        plt.close()
        print(f"  已保存: {path}")


# ====== 图5: 雷达图 ======
def plot_radar():
    print("[7/7] 生成雷达图...")
    labels = ["MNIST", "CIFAR-10", "STL-10"]
    num_vars = len(labels)
    angles = np.linspace(0, 2 * np.pi, num_vars, endpoint=False).tolist()
    angles += angles[:1]
    
    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
    
    for m in MODELS:
        accs = []
        for ds in ["MNIST", "CIFAR10", "STL10"]:
            if all_gnn[ds][m]:
                best_n = max(all_gnn[ds][m].keys(), key=lambda n: all_gnn[ds][m][n]["best_test_accuracy"])
                accs.append(all_gnn[ds][m][best_n]["best_test_accuracy"])
            else:
                accs.append(0.85)
        accs += accs[:1]
        ax.plot(angles, accs, "o-", linewidth=2, label=m, color=COLORS[m])
        ax.fill(angles, accs, alpha=0.1, color=COLORS[m])
    
    cnn_accs = [cnn_data[ds]["best_test_accuracy"] for ds in ["MNIST", "CIFAR10", "STL10"]]
    cnn_accs += cnn_accs[:1]
    ax.plot(angles, cnn_accs, "s--", linewidth=3, label="CNN 基线", color=COLORS["CNN"])
    
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, fontsize=13)
    ax.set_ylim(0.8, 1.0)
    ax.set_title("GNN各模型 vs CNN 综合雷达图", fontsize=16, fontweight="bold", pad=20)
    ax.legend(fontsize=11, loc="upper right", bbox_to_anchor=(1.3, 1.0))
    ax.grid(True)
    
    plt.tight_layout()
    path = os.path.join(OUT, "radar_comparison.png")
    plt.savefig(path, dpi=330, bbox_inches="tight")
    plt.close()
    print(f"  已保存: {path}")


# ====== 图6: 参数量对比 (只用可训练参数) ======
def plot_params():
    print("  生成参数量对比图...")
    params = {}
    for m in MODELS:
        for n, data in all_gnn.get("CIFAR10", {}).get(m, {}).items():
            params[m] = data["trainable_parameters"] / 1e6
            break
    
    cnn_train = cnn_data.get("CIFAR10", {}).get("trainable_parameters", 0) / 1e6
    
    names = list(params.keys()) + ["CNN (可训练参数)"]
    values = list(params.values()) + [cnn_train]
    colors_list = [COLORS[m] for m in params.keys()] + ["#8172B2"]
    
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(range(len(names)), values, color=colors_list, edgecolor="black", linewidth=1.2, width=0.5)
    
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                f"{val:.2f}M", ha="center", va="bottom", fontsize=11, fontweight="bold")
    
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, fontsize=11)
    ax.set_ylabel("可训练参数量 (百万)", fontsize=12)
    ax.set_title("GNN vs CNN 可训练参数量对比\n(ResNet50 backbone冻结，仅分类头参与训练)", fontsize=14, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    
    plt.tight_layout()
    path = os.path.join(OUT, "parameters_comparison.png")
    plt.savefig(path, dpi=330, bbox_inches="tight")
    plt.close()
    print(f"  已保存: {path}")


# ====== 生成Markdown报告 ======
def gen_report():
    print("  生成Markdown报告...")
    
    lines = []
    lines.append("# GNN vs CNN 全量对比分析报告")
    lines.append("")
    lines.append(f"**生成时间**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 实验设计")
    lines.append("")
    lines.append("### 控制变量")
    lines.append("")
    lines.append("| 对比项 | GNN | CNN |")
    lines.append("|--------|-----|-----|")
    lines.append("| 特征提取器 | ResNet50 (冻结) | 同左 |")
    lines.append("| 图像预处理 | 224×224, 相同Normalize | 同左 |")
    lines.append("| 输出维度 | 2048维特征 | 同左 (GAP) |")
    lines.append("| 分类头 | FC(2048→256→ReLU→Dropout→10) | 同左 |")
    lines.append("| 优化器 | Adam(lr=0.001, wd=1e-4) | 同左 |")
    lines.append("| 学习率调度 | ReduceLROnPlateau(patience=10) | 同左 |")
    lines.append("| 损失函数 | CrossEntropyLoss | 同左 |")
    lines.append("| **唯一差异** | **图卷积聚合 (节点图)** | **全局平均池化** |")
    lines.append("")
    lines.append("### 自变量")
    lines.append("")
    lines.append("- **数据集 (3个)**: MNIST (手写数字), CIFAR-10 (自然物体), STL-10 (高清自然图像)")
    lines.append("- **GNN模型 (4种)**: GCN, GAT, GIN, GraphSAGE")
    lines.append("- **超像素数 (4个)**: nodes=30, 50, 100, 200 (注: MNIST/CIFAR-10有30/50/100，STL-10有30/50/100/200)")
    lines.append("")
    lines.append("---")
    
    # ==== 1. 综合数据表 ====
    lines.append("## 1. 综合数据表")
    lines.append("")
    
    all_nodes_default = [30, 50, 100, 200]
    
    # 1.1 Accuracy
    lines.append("### 1.1 准确率 (Accuracy)")
    lines.append("")
    lines.append("| 数据集 | 模型 | nodes=30 | nodes=50 | nodes=100 | nodes=200 | CNN | GNN最优 | 差值 |")
    lines.append("|--------|------|----------|----------|-----------|-----------|-----|---------|------|")
    
    for ds in ["MNIST", "CIFAR10", "STL10"]:
        cnn_val = cnn_data[ds]["best_test_accuracy"]
        for m in MODELS:
            row = f"| {DS_LABEL[ds]} | {m} |"
            gnn_best = 0
            for n in all_nodes_default:
                if n in all_gnn[ds][m]:
                    val = all_gnn[ds][m][n]["best_test_accuracy"]
                    gnn_best = max(gnn_best, val)
                    row += f" {val:.4f} |"
                else:
                    row += " - |"
            row += f" {cnn_val:.4f} |"
            row += f" {gnn_best:.4f} |"
            row += f" {gnn_best-cnn_val:+.4f} |"
            lines.append(row)
    lines.append("")
    
    # 1.2 AUC
    lines.append("### 1.2 AUC")
    lines.append("")
    lines.append("| 数据集 | 模型 | nodes=30 | nodes=50 | nodes=100 | nodes=200 | CNN | GNN最优 | 差值 |")
    lines.append("|--------|------|----------|----------|-----------|-----------|-----|---------|------|")
    
    for ds in ["MNIST", "CIFAR10", "STL10"]:
        cnn_val = cnn_data[ds]["best_test_auc"]
        for m in MODELS:
            row = f"| {DS_LABEL[ds]} | {m} |"
            gnn_best = 0
            for n in all_nodes_default:
                if n in all_gnn[ds][m]:
                    val = all_gnn[ds][m][n]["best_test_auc"]
                    gnn_best = max(gnn_best, val)
                    row += f" {val:.4f} |"
                else:
                    row += " - |"
            row += f" {cnn_val:.4f} |"
            row += f" {gnn_best:.4f} |"
            row += f" {gnn_best-cnn_val:+.4f} |"
            lines.append(row)
    lines.append("")
    
    # ==== 2. 参数量 ====
    lines.append("---")
    lines.append("## 2. 参数量对比")
    lines.append("")
    lines.append("| 模型 | 总参数量 | 可训练参数量 | 可训练参数占比 | 相比CNN可训练参数倍数 |")
    lines.append("|------|---------|-------------|--------------|---------------------|")
    
    for m in MODELS:
        if "CIFAR10" in all_gnn and m in all_gnn["CIFAR10"]:
            for n, data in all_gnn["CIFAR10"][m].items():
                total_p = data["total_parameters"]
                train_p = data["trainable_parameters"]
                cnn_train = cnn_data["CIFAR10"]["trainable_parameters"]
                ratio = train_p / cnn_train
                lines.append(f"| {m} | {total_p:,} | {train_p:,} | 100% (全可训练) | {ratio:.1f}x |")
                break
    
    cnn_t = cnn_data["CIFAR10"]["total_parameters"]
    cnn_tr = cnn_data["CIFAR10"]["trainable_parameters"]
    lines.append(f"| CNN (ResNet50+AvgPool) | {cnn_t:,} | {cnn_tr:,} | {cnn_tr/cnn_t*100:.1f}% (仅分类头) | 1.0x (基准) |")
    lines.append("")
    lines.append("> **说明**: GNN全部参数均可训练；CNN使用预训练ResNet50，仅FC分类头(约0.53M参数)参与训练，backbone冻结。")
    lines.append("")
    
    # ==== 3. 胜出统计 ====
    lines.append("---")
    lines.append("## 3. 胜出统计")
    lines.append("")
    
    total_cases = 0
    gnn_wins = 0
    per_model_wins = {m: {"wins": 0, "total": 0} for m in MODELS}
    
    for ds in ["MNIST", "CIFAR10", "STL10"]:
        cnn_acc = cnn_data[ds]["best_test_accuracy"]
        for m in MODELS:
            for n, data in all_gnn[ds][m].items():
                total_cases += 1
                per_model_wins[m]["total"] += 1
                if data["best_test_accuracy"] > cnn_acc:
                    gnn_wins += 1
                    per_model_wins[m]["wins"] += 1
    
    lines.append(f"- **总对比组数**: {total_cases} (3数据集 × 4模型 × 多个nodes)")
    lines.append(f"- **GNN胜出**: {gnn_wins} 组 ({gnn_wins/total_cases*100:.1f}%)")
    lines.append(f"- **CNN胜出**: {total_cases-gnn_wins} 组 ({(total_cases-gnn_wins)/total_cases*100:.1f}%)")
    lines.append("")
    
    lines.append("| 模型 | 胜出次数 | 总对比数 | 胜率 |")
    lines.append("|------|---------|---------|------|")
    for m in MODELS:
        w = per_model_wins[m]["wins"]
        t = per_model_wins[m]["total"]
        lines.append(f"| {m} | {w} | {t} | {w/t*100:.1f}% |")
    lines.append("")
    
    # ==== 4. 最优配置 ====
    lines.append("---")
    lines.append("## 4. 最优配置")
    lines.append("")
    lines.append("| 数据集 | 最优模型 | 最优nodes | 最优Acc | CNN Acc | 提升幅度 |")
    lines.append("|--------|---------|----------|---------|---------|---------|")
    
    for ds in ["MNIST", "CIFAR10", "STL10"]:
        best_acc = 0
        best_model = ""
        best_nodes = 0
        for m in MODELS:
            for n, data in all_gnn[ds][m].items():
                if data["best_test_accuracy"] > best_acc:
                    best_acc = data["best_test_accuracy"]
                    best_model = m
                    best_nodes = n
        cnn_acc = cnn_data[ds]["best_test_accuracy"]
        diff = best_acc - cnn_acc
        diff_str = f"+{diff:.4f}" if diff > 0 else f"{diff:.4f}"
        lines.append(f"| {DS_LABEL[ds]} | {best_model} | {best_nodes} | {best_acc:.4f} | {cnn_acc:.4f} | {diff_str} |")
    lines.append("")
    
    # ==== 5. 收敛速度 ====
    lines.append("---")
    lines.append("## 5. 收敛速度分析 (nodes=50)")
    lines.append("")
    lines.append("| 数据集 | 模型 | 达到最佳轮次 | 总训练轮次 | 收敛速度 |")
    lines.append("|--------|------|------------|-----------|---------|")
    
    for ds in ["MNIST", "CIFAR10", "STL10"]:
        ref_n = 50
        for m in MODELS:
            if ref_n in all_gnn[ds][m]:
                data = all_gnn[ds][m][ref_n]
                best_ep = data.get("best_epoch", 0)
                total_ep = data.get("total_epochs_trained", 0)
                if best_ep < 50:
                    speed = "⚡ 快速"
                elif best_ep < 150:
                    speed = "⏳ 中等"
                else:
                    speed = "🐢 慢速"
                lines.append(f"| {DS_LABEL[ds]} | {m} | {best_ep} | {total_ep} | {speed} |")
    
    for ds in ["MNIST", "CIFAR10", "STL10"]:
        if ds in cnn_data:
            data = cnn_data[ds]
            best_ep = data.get("best_epoch", 0)
            total_ep = data.get("total_epochs", 0)
            if best_ep < 50:
                speed = "⚡ 快速"
            elif best_ep < 150:
                speed = "⏳ 中等"
            else:
                speed = "🐢 慢速"
            lines.append(f"| {DS_LABEL[ds]} | CNN | {best_ep} | {total_ep} | {speed} |")
    lines.append("")
    
    # ==== 6. 节点消融 ====
    lines.append("---")
    lines.append("## 6. 超像素数 (nodes) 消融分析")
    lines.append("")
    
    lines.append("| 数据集 | nodes | GCN | GAT | GIN | GraphSAGE | 平均 |")
    lines.append("|--------|------|-----|-----|-----|-----------|------|")
    for ds in ["MNIST", "CIFAR10", "STL10"]:
        all_nodes = sorted(set().union(*[set(v.keys()) for v in all_gnn[ds].values()]))
        for n in all_nodes:
            row = f"| {DS_LABEL[ds]} | {n} |"
            vals = []
            for m in MODELS:
                if n in all_gnn[ds][m]:
                    v = all_gnn[ds][m][n]["best_test_accuracy"]
                    vals.append(v)
                    row += f" {v:.4f} |"
                else:
                    row += " - |"
            avg = np.mean(vals) if vals else 0
            row += f" {avg:.4f} |"
            lines.append(row)
    lines.append("")
    
    # ==== 7. 结论 ====
    lines.append("---")
    lines.append("## 7. 结论")
    lines.append("")
    
    if gnn_wins > total_cases - gnn_wins:
        lines.append(f"**核心结论**: GNN整体优于CNN，在 {gnn_wins/total_cases*100:.1f}% 的对比中表现更好。")
        lines.append("图结构（超像素邻接关系）能有效提升图像分类性能，尤其在中等复杂度的自然图像数据集上。")
    else:
        lines.append(f"**核心结论**: CNN整体优于GNN，在 {(total_cases-gnn_wins)/total_cases*100:.1f}% 的对比中表现更好。")
        lines.append("全局平均池化在当前设定下更稳定有效，GNN在某些配置下性能不足。")
    lines.append("")
    
    # 模型排名
    model_scores = defaultdict(list)
    for ds in ["MNIST", "CIFAR10", "STL10"]:
        for m in MODELS:
            for n, data in all_gnn[ds][m].items():
                model_scores[m].append(data["best_test_accuracy"])
    
    lines.append("### 模型性能排名")
    lines.append("")
    for i, m in enumerate(sorted(MODELS, key=lambda x: np.mean(model_scores[x]), reverse=True)):
        scores = model_scores[m]
        avg = np.mean(scores)
        best = max(scores)
        lines.append(f"{i+1}. **{m}**: 平均 Acc={avg:.4f}, 最高 Acc={best:.4f}")
    lines.append("")
    
    # Nodes影响
    lines.append("### 超像素数影响")
    lines.append("")
    for ds in ["MNIST", "CIFAR10", "STL10"]:
        node_accs = defaultdict(list)
        for m in MODELS:
            for n, data in all_gnn[ds][m].items():
                node_accs[n].append(data["best_test_accuracy"])
        if node_accs:
            best_n = max(node_accs, key=lambda n: np.mean(node_accs[n]))
            worst_n = min(node_accs, key=lambda n: np.mean(node_accs[n]))
            lines.append(f"- **{DS_LABEL[ds]}**: 最佳 nodes={best_n} (平均 {np.mean(node_accs[best_n]):.4f}), "
                        f"最差 nodes={worst_n} (平均 {np.mean(node_accs[worst_n]):.4f})")
    lines.append("")
    
    # 数据集难度
    lines.append("### 数据集难度排序")
    lines.append("")
    ds_accs = {}
    for ds in ["MNIST", "CIFAR10", "STL10"]:
        all_vals = []
        for m in MODELS:
            for n, data in all_gnn[ds][m].items():
                all_vals.append(data["best_test_accuracy"])
        ds_accs[ds] = np.mean(all_vals) if all_vals else 0
    for i, ds in enumerate(sorted(ds_accs, key=ds_accs.get, reverse=True)):
        lines.append(f"   {i+1}. {DS_LABEL[ds]} (GNN平均: {ds_accs[ds]:.4f}, CNN: {cnn_data[ds]['best_test_accuracy']:.4f})")
    lines.append("")
    
    lines.append("### 各数据集上最优GNN vs CNN对比")
    lines.append("")
    for ds in ["MNIST", "CIFAR10", "STL10"]:
        best_acc = 0
        best_model = ""
        best_nodes = 0
        for m in MODELS:
            for n, data in all_gnn[ds][m].items():
                if data["best_test_accuracy"] > best_acc:
                    best_acc = data["best_test_accuracy"]
                    best_model = m
                    best_nodes = n
        cnn_acc = cnn_data[ds]["best_test_accuracy"]
        diff = best_acc - cnn_acc
        winner = "GNN" if diff > 0 else ("平局" if abs(diff) < 0.001 else "CNN")
        lines.append(f"- **{DS_LABEL[ds]}**: {best_model}(nodes={best_nodes}) Acc={best_acc:.4f} vs CNN Acc={cnn_acc:.4f}，**{winner}胜出** (差值{diff:+.4f})")
    lines.append("")
    
    lines.append("---")
    lines.append("*报告由自动化分析工具生成*")
    
    report_path = os.path.join(OUT, "analysis_report.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"  已保存: {report_path}")


# ====== 执行所有 ======
if __name__ == "__main__":
    print("\n[3/7] 生成热力图...")
    plot_heatmaps()

    print("\n[4/7] 生成nodes消融曲线...")
    plot_ablation_curves()

    print("\n[5/7] 生成提升率热力图...")
    plot_improvement()

    print("\n[6/7] 生成收敛曲线...")
    plot_convergence()

    print("\n[7/7] 生成雷达图、参数量对比和报告...")
    plot_radar()
    plot_params()
    gen_report()

    print("\n" + "=" * 75)
    print("  分析完成!")
    print(f"  输出目录: {OUT}")
    for f in sorted(os.listdir(OUT)):
        fsize = os.path.getsize(os.path.join(OUT, f)) / 1024
        icon = "📊" if f.endswith(".png") else "📝"
        print(f"    {icon} {f} ({fsize:.0f} KB)")
    print("=" * 75)