import sys
import os

# 项目根目录：crectivae/（向上两级，而非三级）
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

import torch
import numpy as np
from skimage.segmentation import slic
from skimage import graph
import torchvision.models as models
import torch.nn as nn
from torch_geometric.data import Data

class FeatureExtractor(nn.Module):
    def __init__(self):
        super().__init__()
        resnet = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
        self.features = nn.Sequential(*list(resnet.children())[:-2])
        for param in self.features.parameters():
            param.requires_grad = False

    def forward(self, x):
        return self.features(x)

_device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
_feature_extractor = FeatureExtractor().to(_device)
_feature_extractor.eval()

def image_to_graph(image, label, max_nodes=50):
    """
    将图像转换为PyG图数据，确保边索引合法。
    优化：使用ResNet50，改进SLIC参数，添加边权重
    """
    image_np = image.permute(1, 2, 0).numpy()
    
    # 改进SLIC参数，获得更好的超像素分割
    segments = slic(image_np, 
                    n_segments=max_nodes, 
                    compactness=20, 
                    sigma=1,
                    start_label=0)

    # 确保 segments 标签连续
    unique_labels = np.unique(segments)
    if len(unique_labels) != len(set(unique_labels)):
        label_map = {old: new for new, old in enumerate(unique_labels)}
        segments = np.vectorize(label_map.get)(segments)
        unique_labels = np.unique(segments)

    # 构建区域邻接图
    rag = graph.rag_mean_color(image_np, segments)

    # 使用ResNet50提取特征
    with torch.no_grad():
        img_tensor = image.unsqueeze(0).to(_device)
        feature_map = _feature_extractor(img_tensor)
        feature_map = feature_map.squeeze(0).permute(1, 2, 0).cpu().numpy()

    Hf, Wf, C = feature_map.shape
    H, W, _ = image_np.shape

    # 获取所有区域标签，并建立到连续索引的映射
    regions = list(rag.nodes)           # 原始标签列表
    region_to_idx = {reg: idx for idx, reg in enumerate(regions)}

    # 构建节点特征
    node_features = []
    for region in regions:
        mask = segments == region
        coords = np.argwhere(mask)
        
        # 调整坐标到特征图尺寸
        coords = coords * [Hf / H, Wf / W]
        coords = coords.astype(int)
        
        # 确保坐标在有效范围内
        coords[:, 0] = np.clip(coords[:, 0], 0, Hf - 1)
        coords[:, 1] = np.clip(coords[:, 1], 0, Wf - 1)
        
        feats = []
        for y, x in coords:
            feats.append(feature_map[y, x])

        if len(feats) == 0:
            # 如果区域太小，使用零向量
            feats.append(np.zeros(C))

        # 使用区域的平均特征作为节点特征
        node_features.append(np.mean(feats, axis=0))

    x = torch.tensor(np.array(node_features), dtype=torch.float)
    num_nodes = x.size(0)

    # 构建边索引和边权重（使用映射后的连续索引）
    edges = []
    edge_weights = []
    
    for u, v in rag.edges:
        if u not in region_to_idx or v not in region_to_idx:
            print(f"警告: 边({u},{v})中的节点不在region_to_idx中，跳过")
            continue
        
        # 添加双向边
        edges.append([region_to_idx[u], region_to_idx[v]])
        edges.append([region_to_idx[v], region_to_idx[u]])
        
        # 获取边权重（基于颜色相似度）
        weight = rag[u][v]['weight']
        # 归一化权重到[0, 1]范围
        normalized_weight = 1.0 / (1.0 + weight)
        edge_weights.append([normalized_weight])
        edge_weights.append([normalized_weight])

    if edges:
        edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
        edge_attr = torch.tensor(edge_weights, dtype=torch.float)
    else:
        edge_index = torch.empty((2, 0), dtype=torch.long)
        edge_attr = None

    # 验证
    if edge_index.numel() > 0:
        max_idx = edge_index.max().item()
        min_idx = edge_index.min().item()
        assert min_idx >= 0, f"边索引最小值 {min_idx} < 0"
        assert max_idx < num_nodes, f"边索引最大值 {max_idx} >= 节点数 {num_nodes}"
        
        # 验证边权重
        if edge_attr is not None:
            assert edge_attr.size(0) == edge_index.size(1), "边权重数量与边数量不匹配"

    y = torch.tensor([label], dtype=torch.long)
    
    # 验证当前图的边索引合法性
    if edge_index.numel() > 0:
        local_max = edge_index.max().item()
        local_min = edge_index.min().item()
        assert local_min >= 0, f"[图像标签 {label}] 局部边索引最小值 {local_min} < 0"
        assert local_max < x.size(0), f"[图像标签 {label}] 局部边索引最大值 {local_max} >= 节点数 {x.size(0)}"
    else:
        print(f"[图像标签 {label}] 无边，节点数 {x.size(0)}")
    
    # 创建图数据对象
    if edge_attr is not None:
        return Data(x=x, edge_index=edge_index, edge_attr=edge_attr, y=y)
    else:
        return Data(x=x, edge_index=edge_index, y=y)

# 辅助函数：批量处理图像
def batch_images_to_graphs(images, labels, max_nodes=50):
    """
    批量将图像转换为图数据
    """
    graphs = []
    for img, label in zip(images, labels):
        graph_data = image_to_graph(img, label, max_nodes)
        graphs.append(graph_data)
    return graphs

# 测试函数
def test_graph_builder():
    """
    测试图构建功能
    """
    import torchvision.transforms as transforms
    from torchvision.datasets import STL10
    
    # 创建测试图像
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor()
    ])
    
    dataset = STL10(root=os.path.join(project_root, 'data', 'STL10'), split='test', download=True, transform=transform)
    img, label = dataset[0]
    
    # 构建图
    graph_data = image_to_graph(img, label, max_nodes=30)
    
    print(f"测试图像标签: {label}")
    print(f"图节点数: {graph_data.num_nodes}")
    print(f"图边数: {graph_data.num_edges}")
    print(f"节点特征维度: {graph_data.x.shape}")
    
    if hasattr(graph_data, 'edge_attr') and graph_data.edge_attr is not None:
        print(f"边权重维度: {graph_data.edge_attr.shape}")
        print(f"边权重范围: [{graph_data.edge_attr.min():.4f}, {graph_data.edge_attr.max():.4f}]")
    
    return graph_data

if __name__ == '__main__':
    # 测试
    test_graph = test_graph_builder()
    print("图构建测试完成！")