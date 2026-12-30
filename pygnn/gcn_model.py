"""GCN (Graph Convolutional Network) 模型"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, global_mean_pool, BatchNorm


class GCNModel(nn.Module):
    """
    图卷积网络模型
    最经典的GNN模型，基于度的归一化聚合邻居信息
    GCN的核心公式: h_i^{(k+1)} = σ( Σ (1/√(d_i d_j)) * W * h_j^{(k)} )
    其中 d_i, d_j 是节点度数，所有邻居权重由度数决定（不可学习）
    """
    def __init__(self, in_dim=2048, hidden=256, num_classes=10, dropout=0.5):
        super().__init__()
        
        # 特征降维层：2048维 → 512维
        self.feature_projection = nn.Linear(in_dim, 512)
        self.bn0 = BatchNorm(512)
        
        # GCN卷积层
        self.conv1 = GCNConv(512, hidden)
        self.bn1 = BatchNorm(hidden)
        
        self.conv2 = GCNConv(hidden, hidden)
        self.bn2 = BatchNorm(hidden)
        
        self.conv3 = GCNConv(hidden, hidden)
        self.bn3 = BatchNorm(hidden)
        
        # 分类头
        self.fc1 = nn.Linear(hidden, hidden)
        self.bn4 = BatchNorm(hidden)
        self.fc2 = nn.Linear(hidden, num_classes)
        
        self.dropout = nn.Dropout(dropout)

    def forward(self, data):
        x, edge_index, batch = data.x, data.edge_index, data.batch
        
        # 特征降维
        x = self.feature_projection(x)
        x = self.bn0(x)
        x = F.relu(x)
        x = self.dropout(x)

        # GCN层1
        x = self.conv1(x, edge_index)
        x = self.bn1(x)
        x = F.relu(x)
        x = self.dropout(x)
        
        # GCN层2
        x = self.conv2(x, edge_index)
        x = self.bn2(x)
        x = F.relu(x)
        x = self.dropout(x)
        
        # GCN层3
        x = self.conv3(x, edge_index)
        x = self.bn3(x)
        x = F.relu(x)
        
        # 全局平均池化
        x = global_mean_pool(x, batch)
        
        # 分类
        x = self.fc1(x)
        x = self.bn4(x)
        x = F.relu(x)
        x = self.dropout(x)
        x = self.fc2(x)
        
        return F.log_softmax(x, dim=1)
