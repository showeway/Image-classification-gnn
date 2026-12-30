# 基于图神经网络的图像分类 / Image Classification with Graph Neural Networks

[中文](#中文) | [English](#english)

---

<a id="中文"></a>
## 中文

### 项目简介

本项目将**图像分类**任务建模为**图（Graph）上的节点分类/图分类问题**，用图神经网络（GNN）与 CNN 进行公平对比。

核心流程：

```
图像 ──SLIC 超像素分割──▶ 多个超像素 ──区域邻接图(RAG)──▶ 图
        ResNet50 冻结特征提取 ──▶ 每个超像素(节点)的 2048 维特征
        GNN(GCN/GAT/GIN/GraphSAGE) ──▶ 全局平均池化 ──▶ 分类
```

- **数据集**：MNIST、CIFAR-10、STL-10
- **GNN 模型**：GCN、GAT、GIN、GraphSAGE
- **CNN 对照**：与 GNN 共享同一个冻结的 ResNet50 特征提取器（去掉图结构，改用全局平均池化），用于公平对比，验证 GNN 的效果
- **消融实验**：对比不同超像素节点数（默认 30 / 50 / 100，可在 `train_ablation.py` 中修改）对结果的影响
- **分析工具**：自动生成收敛曲线、热力图、雷达图、参数对比、消融曲线及分析报告

### 目录结构

```
crectivae/
├── pygnn/                      # GNN 主模块
│   ├── config.py               # 实验配置（数据集、模型、超参）
│   ├── resnet_extractor.py     # ResNet50 特征提取器
│   ├── graph_builder.py        # 图像 → 超像素图（SLIC + RAG）
│   ├── dataset_builder.py      # 数据集加载与图数据集构建
│   ├── gcn_model.py            # GCN 模型
│   ├── gat_model.py            # GAT 模型
│   ├── gin_model.py            # GIN 模型
│   ├── sage_model.py           # GraphSAGE 模型
│   ├── gnn_model.py            # 早期轻量 GNN 模型
│   ├── train_gcn.py            # 单独训练 GCN
│   ├── train_gat.py            # 单独训练 GAT
│   ├── train_gin.py            # 单独训练 GIN
│   ├── train_sage.py           # 单独训练 GraphSAGE
│   ├── train_light.py          # 单模型训练（按 config 中的 model_type 选择）
│   └── train_ablation.py       # 消融实验（不同 max_nodes × 4 个模型）
├── cnnmody/                    # CNN 对照模块
│   ├── cnn_models.py           # CNNControl：ResNet50 + 全局平均池化
│   ├── train_cnn_mnist.py      # MNIST 上训练 CNN
│   ├── train_cnn_cifar10.py    # CIFAR-10 上训练 CNN
│   ├── train_cnn_stl10.py      # STL-10 上训练 CNN
│   ├── train_cnn_all.py        # 三数据集对比训练
│   └── simpleCNN.py            # 简单 CNN 对比
├── tools/
│   ├── analyze_all.py          # 全面分析：GNN vs CNN 可视化与报告
│   └── result/                 # 分析生成的图表与报告（不纳入 Git）
├── data/                       # 数据集（不纳入 Git，需自行准备）
├── results/                    # 训练输出：权重、日志、摘要（不纳入 Git）
├── requirements.txt
└── .gitignore
```

### 环境依赖

```bash
pip install -r requirements.txt
```

> **提示**：`torch-geometric` 的安装与 PyTorch 版本相关，建议按官网
> <https://pytorch-geometric.readthedocs.io> 给出的命令安装。首次运行会自动下载
> ResNet50 预训练权重（需要联网）。

### 准备数据

数据集放在 `data/` 目录下（结构需与代码对应）：

| 数据集 | 目录 |
|---|---|
| MNIST | `data/MNIST_data/` |
| CIFAR-10 | `data/cifar-10-batches-py/` |
| STL-10 | `data/stl10_binary/` |

`data/` 已被 `.gitignore` 忽略，不会随仓库提交。

### 运行方式

> **注意**：`pygnn/` 与 `cnnmody/` 内的脚本使用同目录模块导入，请**先进入对应目录**再运行。

**训练 GNN 模型**（在 `pygnn/` 目录下）：

```bash
cd pygnn
python train_gcn.py      # 训练 GCN
python train_gat.py      # 训练 GAT
python train_gin.py      # 训练 GIN
python train_sage.py     # 训练 GraphSAGE
python train_light.py    # 按 config.py 中的 model_type 训练单个模型
python train_ablation.py # 消融实验：不同 max_nodes × 4 个模型
```

在启动前，可在 `pygnn/config.py` 中修改 `data_root`、`model_type`、`hidden_dim`、`epochs`、`max_nodes` 等超参数。

**训练 CNN 对照模型**（在 `cnnmody/` 目录下）：

```bash
cd cnnmody
python train_cnn_mnist.py    # MNIST
python train_cnn_cifar10.py  # CIFAR-10
python train_cnn_stl10.py    # STL-10
python train_cnn_all.py      # 三数据集依次对比训练
python simpleCNN.py          # 简单 CNN 对比
```

**生成分析报告**（在项目根目录下）：

```bash
python tools/analyze_all.py
```

输出位于 `tools/result/`，包含收敛曲线、准确率/AUC 热力图、模型参数对比、雷达图、消融曲线以及 `analysis_report.md`。

### 输出结果

训练结果保存在 `results/` 下，例如：

- `results/GNN-STL10/`、`GNN_CIFAR-10/`、`GNN_MINIST/` — GNN 各数据集结果
- `results/CNN_MNIST_*`、`CNN_CIFAR-10_*`、`CNN_STL10_*` — CNN 对照结果
- 每次训练生成一个实验目录，包含 `checkpoints/`（`best_model.pth`、`final_model.pth`）、
  `logs/training_log.json` 和 `training_summary.json`

### 许可

本项目仅用于学习与研究用途。

---

<a id="english"></a>
## English

### Overview

This project formulates **image classification as a graph problem** and compares Graph Neural Networks (GNNs) with CNNs on an equal footing.

Core pipeline:

```
Image ──SLIC superpixel segmentation──▶ superpixels ──Region Adjacency Graph──▶ Graph
        Frozen ResNet50 feature extraction ──▶ 2048-d feature per superpixel (node)
        GNN (GCN / GAT / GIN / GraphSAGE) ──▶ global mean pooling ──▶ classification
```

- **Datasets**: MNIST, CIFAR-10, STL-10
- **GNN models**: GCN, GAT, GIN, GraphSAGE
- **CNN baseline**: shares the same frozen ResNet50 feature extractor (no graph structure, global average pooling instead) for a fair comparison
- **Ablation study**: compares different numbers of superpixel nodes (30 / 50 / 100 by default; editable in `train_ablation.py`)
- **Analysis tool**: generates convergence curves, heatmaps, radar charts, parameter comparisons, ablation curves and a report

### Repository layout

```
crectivae/
├── pygnn/                      # GNN module
│   ├── config.py               # Experiment configuration (dataset, model, hyper-parameters)
│   ├── resnet_extractor.py     # ResNet50 feature extractor
│   ├── graph_builder.py        # Image → superpixel graph (SLIC + RAG)
│   ├── dataset_builder.py      # Dataset loading and graph dataset construction
│   ├── gcn_model.py            # GCN model
│   ├── gat_model.py            # GAT model
│   ├── gin_model.py            # GIN model
│   ├── sage_model.py           # GraphSAGE model
│   ├── gnn_model.py            # Early lightweight GNN model
│   ├── train_gcn.py            # Train GCN standalone
│   ├── train_gat.py            # Train GAT standalone
│   ├── train_gin.py            # Train GIN standalone
│   ├── train_sage.py           # Train GraphSAGE standalone
│   ├── train_light.py          # Train a single model selected by config.model_type
│   └── train_ablation.py       # Ablation study (various max_nodes × 4 models)
├── cnnmody/                    # CNN baseline module
│   ├── cnn_models.py           # CNNControl: ResNet50 + global average pooling
│   ├── train_cnn_mnist.py      # Train CNN on MNIST
│   ├── train_cnn_cifar10.py    # Train CNN on CIFAR-10
│   ├── train_cnn_stl10.py      # Train CNN on STL-10
│   ├── train_cnn_all.py        # Train and compare CNN across all three datasets
│   └── simpleCNN.py            # Simple CNN baseline
├── tools/
│   ├── analyze_all.py          # Full analysis: GNN vs CNN visualization and report
│   └── result/                 # Generated charts and reports (ignored by Git)
├── data/                       # Datasets (ignored by Git; prepare them yourself)
├── results/                    # Training outputs: weights, logs, summaries (ignored by Git)
├── requirements.txt
└── .gitignore
```

### Requirements

```bash
pip install -r requirements.txt
```

> **Note**: `torch-geometric` installation depends on your PyTorch version — follow the
> official instructions at <https://pytorch-geometric.readthedocs.io>. The pretrained
> ResNet50 weights are downloaded automatically on first run (requires internet access).

### Data preparation

Place the datasets under `data/` with the following layout:

| Dataset | Directory |
|---|---|
| MNIST | `data/MNIST_data/` |
| CIFAR-10 | `data/cifar-10-batches-py/` |
| STL-10 | `data/stl10_binary/` |

`data/` is ignored by `.gitignore` and will not be committed.

### Usage

> **Note**: scripts in `pygnn/` and `cnnmody/` import sibling modules, so **change into the
> corresponding directory first**.

**Train GNN models** (from within `pygnn/`):

```bash
cd pygnn
python train_gcn.py      # Train GCN
python train_gat.py      # Train GAT
python train_gin.py      # Train GIN
python train_sage.py     # Train GraphSAGE
python train_light.py    # Train a single model selected by model_type in config.py
python train_ablation.py # Ablation: various max_nodes × 4 models
```

Hyper-parameters such as `data_root`, `model_type`, `hidden_dim`, `epochs` and `max_nodes`
can be changed in `pygnn/config.py` before training.

**Train CNN baselines** (from within `cnnmody/`):

```bash
cd cnnmody
python train_cnn_mnist.py    # MNIST
python train_cnn_cifar10.py  # CIFAR-10
python train_cnn_stl10.py    # STL-10
python train_cnn_all.py      # Sequential comparison across all three datasets
python simpleCNN.py          # Simple CNN comparison
```

**Generate the analysis report** (from the project root):

```bash
python tools/analyze_all.py
```

Outputs go to `tools/result/`: convergence curves, accuracy/AUC heatmaps, parameter
comparisons, radar charts, ablation curves and `analysis_report.md`.

### Outputs

Training outputs are stored under `results/`, for example:

- `results/GNN-STL10/`, `GNN_CIFAR-10/`, `GNN_MINIST/` — GNN results per dataset
- `results/CNN_MNIST_*`, `CNN_CIFAR-10_*`, `CNN_STL10_*` — CNN baseline results
- Each run creates an experiment directory containing `checkpoints/` (`best_model.pth`,
  `final_model.pth`), `logs/training_log.json` and `training_summary.json`

### License

This project is for learning and research purposes only.
