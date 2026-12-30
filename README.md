# 用图神经网络做图像分类

[中文](#中文) | [English](#english)

---

<a id="中文"></a>
## 中文

这是我自己做的一个图像分类实验项目。想法很简单：不把图片直接当图像喂给卷积网络，而是先用 SLIC 把图片切成一个个超像素，再用区域邻接图（RAG）把超像素连成一张图，每个超像素作为一个节点，用 ResNet50 给节点提特征，最后交给 GNN 做分类。

同一个 ResNet50 也被拿来做 CNN 的对照——区别只是 CNN 那边不做图，直接全局平均池化接分类头。这样两边用的特征提取器完全一样，比出来的差距就只来自"到底用没用图结构"。

看起来像这样：

```
图片 → SLIC 超像素 → 区域邻接图(RAG) → 每个节点的 2048 维特征 → GNN → 全局平均池化 → 分类
```

项目里用到了四个图模型：GCN、GAT、GIN、GraphSAGE。数据集是 MNIST、CIFAR-10 和 STL-10。

### 里面有什么

- `pygnn/` 是主体。`graph_builder.py` 负责把图片变成图，`dataset_builder.py` 负责加载数据集并套上这个转换，`gcn_model.py` / `gat_model.py` / `gin_model.py` / `sage_model.py` 是四个模型，`train_*.py` 是对应的训练脚本。`train_ablation.py` 用来跑消融实验，会依次试不同的超像素数（默认 30 / 50 / 100）和四个模型的组合。
- `cnnmody/` 是对照组。`cnn_models.py` 里的 `CNNControl` 和 GNN 共用同一个冻结的 ResNet50，去掉了图结构。三个 `train_cnn_*.py` 分别对应三个数据集，`train_cnn_all.py` 会连着跑完三个，`simpleCNN.py` 是另一个简单 CNN 的对比。
- `tools/analyze_all.py` 把 `results/` 里的结果汇总起来画图，输出收敛曲线、热力图、雷达图这些，最后生成一份 `analysis_report.md`。
- `data/` 和 `results/` 都不进 Git。前者是数据集，后者是训练产生的权重和日志，体积太大。

### 跑起来

先装依赖：

```bash
pip install -r requirements.txt
```

`torch-geometric` 的版本和 PyTorch 绑得比较紧，装不上就照官网那边的命令来。另外第一次运行会自动下载 ResNet50 的预训练权重，要联网。

数据放到 `data/` 下，目录名要对应上：

```
data/MNIST_data/            # MNIST
data/cifar-10-batches-py/   # CIFAR-10
data/stl10_binary/          # STL-10
```

然后训练 GNN（注意要先 cd 进 `pygnn/`，脚本里的 import 是相对当前目录的）：

```bash
cd pygnn
python train_gat.py          # 换成 train_gcn.py / train_gin.py / train_sage.py 都行
python train_ablation.py     # 消融实验
```

跑之前想改超参就去 `pygnn/config.py`。目前默认是 MNIST 的配置，用别的数据集记得把 `data_root` 换掉。MNIST 那边默认 `max_nodes=30`，因为手写数字比较干净，不需要切得太碎；换成 CIFAR 或 STL 的时候一般要调大一些。

CNN 对照在 `cnnmody/` 下，同样要先 cd 进去：

```bash
cd cnnmody
python train_cnn_mnist.py
python train_cnn_cifar10.py
python train_cnn_stl10.py
```

最后做分析，在项目根目录跑：

```bash
python tools/analyze_all.py
```

图会输出到 `tools/result/`。

### 几个可能会踩的坑

- MNIST 是单通道的，但 ResNet50 要三通道输入，代码里用 `repeat(3, 1, 1)` 把灰度图复制成了三通道，改数据预处理的时候别把这一步删了。
- 训练脚本里的 import 都是 `from xxx_model import ...` 这种写法，不在对应目录下跑会直接报找不到模块。
- `config.py` 里现在写死的是 MNIST 的 `data_root`，切数据集的时候只改 `model_type` 不够。

### 结果

每次训练会在 `results/` 下建一个带时间戳的目录，里面是 `checkpoints/`（`best_model.pth`、`final_model.pth`）、`logs/training_log.json` 和 `training_summary.json`。GNN 的结果在 `GNN-STL10/`、`GNN_CIFAR-10/`、`GNN_MINIST/` 这几个目录里，CNN 的是 `CNN_MNIST_*` 这种带日期的。

### 许可证

随便用，学习研究用途就行。

---

<a id="english"></a>
## English

This is a small image classification project I put together. The idea is straightforward: instead of feeding images straight into a convnet, I first run SLIC to split the image into superpixels, connect them into a region adjacency graph (RAG), take each superpixel as a node, extract node features with ResNet50, and let a GNN do the classification.

The same ResNet50 is used for the CNN baseline too — the only difference is that the CNN skips the graph and just does global average pooling before the classifier. Since both sides share the exact same feature extractor, any gap in the results comes from whether the graph structure helps.

So the pipeline is:

```
image → SLIC superpixels → RAG → 2048-d feature per node → GNN → global average pooling → classifier
```

There are four graph models in here: GCN, GAT, GIN and GraphSAGE. The datasets are MNIST, CIFAR-10 and STL-10.

### What's in here

- `pygnn/` is the main part. `graph_builder.py` turns an image into a graph, `dataset_builder.py` loads the datasets and applies that transform, and `gcn_model.py` / `gat_model.py` / `gin_model.py` / `sage_model.py` are the four models with matching `train_*.py` scripts. `train_ablation.py` runs the ablation study over different superpixel counts (30 / 50 / 100 by default) and all four models.
- `cnnmody/` is the baseline. `CNNControl` in `cnn_models.py` shares the same frozen ResNet50 as the GNN but drops the graph. The three `train_cnn_*.py` scripts cover the three datasets, `train_cnn_all.py` runs them back to back, and `simpleCNN.py` is a plain CNN for comparison.
- `tools/analyze_all.py` pulls everything from `results/` and draws convergence curves, heatmaps, radar charts and so on, and writes out `analysis_report.md`.
- `data/` and `results/` are not in Git. One is the datasets, the other is checkpoints and logs — both way too big.

### Running it

Install the dependencies first:

```bash
pip install -r requirements.txt
```

`torch-geometric` is pretty tightly coupled to the PyTorch version, so if it won't install, follow the official instructions. The ResNet50 weights are downloaded automatically on the first run, so you'll need internet access.

The datasets go under `data/` with these directory names:

```
data/MNIST_data/            # MNIST
data/cifar-10-batches-py/   # CIFAR-10
data/stl10_binary/          # STL-10
```

To train a GNN (cd into `pygnn/` first — the imports are relative to the working directory):

```bash
cd pygnn
python train_gat.py          # or train_gcn.py / train_gin.py / train_sage.py
python train_ablation.py     # ablation study
```

Hyper-parameters live in `pygnn/config.py`. It's currently set up for MNIST, so remember to change `data_root` when you switch datasets. MNIST uses `max_nodes=30` by default since handwritten digits are pretty clean and don't need fine segmentation; for CIFAR or STL you'll usually want to bump that up.

The CNN baselines are under `cnnmody/`, again after cd'ing in:

```bash
cd cnnmody
python train_cnn_mnist.py
python train_cnn_cifar10.py
python train_cnn_stl10.py
```

Then run the analysis from the project root:

```bash
python tools/analyze_all.py
```

Charts end up in `tools/result/`.

### A few gotchas

- MNIST is single-channel but ResNet50 wants 3 channels, so the preprocessing repeats the grayscale image with `repeat(3, 1, 1)`. Don't drop that if you touch the transform.
- The training scripts import sibling modules like `from xxx_model import ...`, so running them from the wrong directory will fail with a module-not-found error.
- `config.py` currently hardcodes MNIST's `data_root`. Switching `model_type` alone is not enough when you change datasets.

### Results

Each run creates a timestamped directory under `results/` containing `checkpoints/` (`best_model.pth`, `final_model.pth`), `logs/training_log.json` and `training_summary.json`. GNN results are in `GNN-STL10/`, `GNN_CIFAR-10/` and `GNN_MINIST/`, and the CNN ones are the dated `CNN_MNIST_*` style folders.

### License

Do whatever you want with it — it's just for learning and research.
