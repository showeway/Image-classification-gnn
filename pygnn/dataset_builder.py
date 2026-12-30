import os
import random
import torch
from torchvision import datasets, transforms
from torch_geometric.loader import DataLoader
from graph_builder import image_to_graph
from tqdm import tqdm
from config import config

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def build_dataset():
    data_root = config.get('data_root', os.path.join(PROJECT_ROOT, 'data', 'stl10_binary'))
    
    # # 训练集使用数据增强
    # train_transform = transforms.Compose([
    #     transforms.Resize((224, 224)),
    #     transforms.RandomHorizontalFlip(p=0.5),
    #     transforms.RandomRotation(10),
    #     transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    #     transforms.ToTensor(),
    #     transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    #     ])
    # MInist
    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Lambda(lambda x: x.repeat(3, 1, 1)),   # ← 新增：灰度→3通道
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    # # 测试集不使用数据增强
    # test_transform = transforms.Compose([
    #     transforms.Resize((224, 224)),
    #     transforms.ToTensor(),
    #     transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    # ])
     
    #Minist
    test_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Lambda(lambda x: x.repeat(3, 1, 1)),   # ← 新增
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # # 加载数据集
    # # CIFAR-10 的加载方式
    # train_dataset = datasets.CIFAR10(root=data_root, train=True, download=True, transform=train_transform)
    # test_dataset = datasets.CIFAR10(root=data_root, train=False, download=True, transform=test_transform)
    

    #MINIST 的加载方式
    train_dataset = datasets.MNIST(root=data_root, train=True, download=True, transform=train_transform)
    test_dataset = datasets.MNIST(root=data_root, train=False, download=True, transform=test_transform)

    #STL_10 的加载方式
    # train_dataset = datasets.STL10(root=data_root, split='train', 
    #                             download=True, transform=train_transform)
    # test_dataset = datasets.STL10(root=data_root, split='test', 
    #                             download=True, transform=test_transform)

    # 从配置中读取采样数量
    train_per_class = config.get('train_samples_per_class')
    test_per_class = config.get('test_samples_per_class')

    # 固定随机种子，保证可重复性
    random.seed(42)



    #STL_10
    # # 辅助函数：按类别采样
    # def sample_indices(dataset, samples_per_class):
    #     labels = dataset.labels
    #     class_indices = {i: [] for i in range(10)}
    #     for idx, label in enumerate(labels):
    #         class_indices[label].append(idx)

    #     selected = []
    #     for c in range(10):
    #         indices = class_indices[c]
    #         if samples_per_class is None or samples_per_class >= len(indices):
    #             # 使用全部样本
    #             selected.extend(indices)
    #         else:
    #             chosen = random.sample(indices, samples_per_class)
    #             selected.extend(chosen)
    #     return selected

    def sample_indices(dataset, samples_per_class):
        if hasattr(dataset, 'targets'):          # CIFAR-10 / MNIST 用 targets
            labels = dataset.targets
        elif hasattr(dataset, 'labels'):         # STL10 用 labels
            labels = dataset.labels
        else:
            raise AttributeError("数据集没有 labels 或 targets 属性")
        
        num_classes = len(set(labels))
        class_indices = {i: [] for i in range(num_classes)}
        
        for idx, label in enumerate(labels):
            # 如果 label 是 tensor 类型，转成整数
            if hasattr(label, 'item'):
                label = label.item()
            class_indices[label].append(idx)

        selected = []
        for c in range(num_classes):
            indices = class_indices[c]
            if samples_per_class is None or samples_per_class >= len(indices):
                selected.extend(indices)
            else:
                chosen = random.sample(indices, samples_per_class)
                selected.extend(chosen)
        return selected
    # def sample_indices(dataset, samples_per_class):
    # # 根据数据集类型获取标签（兼容 STL10 和 CIFAR-10）
    #     if hasattr(dataset, 'targets'):          # CIFAR-10 用 targets
    #         labels = dataset.targets
    #     elif hasattr(dataset, 'labels'):         # STL10 用 labels
    #         labels = dataset.labels
    #     else:
    #         raise AttributeError("数据集没有 labels 或 targets 属性")
        
    #     # 自动获取类别数
    #     num_classes = len(set(labels))
    #     class_indices = {i: [] for i in range(num_classes)}
        
    #     for idx, label in enumerate(labels):
    #         class_indices[label].append(idx)

    #     selected = []
    #     for c in range(num_classes):
    #         indices = class_indices[c]
    #         if samples_per_class is None or samples_per_class >= len(indices):
    #             selected.extend(indices)
    #         else:
    #             chosen = random.sample(indices, samples_per_class)
    #             selected.extend(chosen)
    #     return selected
    
    # 训练集索引
    if train_per_class is not None:
        train_indices = sample_indices(train_dataset, train_per_class)
    else:
        train_indices = list(range(len(train_dataset)))  # 全部

    # 测试集索引
    if test_per_class is not None:
        test_indices = sample_indices(test_dataset, test_per_class)
    else:
        test_indices = list(range(len(test_dataset)))    # 全部

    # 构建图数据
    train_graphs = []
    for idx in tqdm(train_indices, desc="Building training graphs"):
        img, label = train_dataset[idx]
        train_graphs.append(image_to_graph(img, label, max_nodes=config['max_nodes']))

    test_graphs = []
    for idx in tqdm(test_indices, desc="Building test graphs"):
        img, label = test_dataset[idx]
        test_graphs.append(image_to_graph(img, label, max_nodes=config['max_nodes']))

    # 创建 DataLoader
    train_loader = DataLoader(train_graphs, batch_size=config['batch_size'], shuffle=True)
    test_loader = DataLoader(test_graphs, batch_size=config['batch_size'], shuffle=False)

    return train_loader, test_loader

