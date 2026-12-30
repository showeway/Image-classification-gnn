"""GAT (Graph Attention Network) 模型"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv, global_mean_pool, BatchNorm


class GATModel(nn.Module):
    """
    图注意力网络模型
    使用多头注意力机制，自适应学习邻居节点的重要性
    """
    def __init__(self, in_dim=2048, hidden=256, num_classes=10, dropout=0.5):
        super().__init__()
        
        # 特征降维层：2048维 → 512维
        self.feature_projection = nn.Linear(in_dim, 512)
        self.bn0 = BatchNorm(512)
        
        # GAT卷积层（渐进式注意力头）
        # 第一层：4头注意力，从512维学到256*4维
        self.conv1 = GATConv(512, hidden, heads=4, dropout=0.2)
        self.bn1 = BatchNorm(hidden * 4)
        
        # 第二层：4头注意力
        self.conv2 = GATConv(hidden * 4, hidden, heads=4, dropout=0.2)
        self.bn2 = BatchNorm(hidden * 4)
        
        # 第三层：2头注意力（高层聚焦）
        self.conv3 = GATConv(hidden * 4, hidden, heads=2, dropout=0.2)
        self.bn3 = BatchNorm(hidden * 2)
        
        # 分类头
        self.fc1 = nn.Linear(hidden * 2, hidden)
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

        # GAT层1
        x = self.conv1(x, edge_index)
        x = self.bn1(x)
        x = F.elu(x)
        x = self.dropout(x)
        
        # GAT层2
        x = self.conv2(x, edge_index)
        x = self.bn2(x)
        x = F.elu(x)
        x = self.dropout(x)
        
        # GAT层3
        x = self.conv3(x, edge_index)
        x = self.bn3(x)
        x = F.elu(x)
        
        # 全局平均池化：节点特征 → 图特征
        x = global_mean_pool(x, batch)
        
        # 分类
        x = self.fc1(x)
        x = self.bn4(x)
        x = F.relu(x)
        x = self.dropout(x)
        x = self.fc2(x)
        
        return F.log_softmax(x, dim=1)
