"""GraphSAGE (Graph Sample and Aggregation) 模型"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv, global_mean_pool, BatchNorm


class GraphSAGEModel(nn.Module):
    """
    GraphSAGE模型
    通过采样邻居并进行聚合来学习节点表示，效率高，适合大规模图
    GraphSAGE的核心公式: h_i^{(k+1)} = W * [h_i^{(k)} || AGG({h_j^{(k)}, j∈N(i)})]
    AGG可以是: mean / max / sum / LSTM
    """
    def __init__(self, in_dim=2048, hidden=256, num_classes=10, dropout=0.5):
        super().__init__()
        
        # 特征降维层
        self.feature_projection = nn.Linear(in_dim, 512)
        self.bn0 = BatchNorm(512)
        
        # GraphSAGE卷积层（使用平均聚合）
        self.conv1 = SAGEConv(512, hidden, aggr='mean')
        self.bn1 = BatchNorm(hidden)
        
        self.conv2 = SAGEConv(hidden, hidden, aggr='mean')
        self.bn2 = BatchNorm(hidden)
        
        self.conv3 = SAGEConv(hidden, hidden, aggr='mean')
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

        # GraphSAGE层1
        x = self.conv1(x, edge_index)
        x = self.bn1(x)
        x = F.relu(x)
        x = self.dropout(x)
        
        # GraphSAGE层2
        x = self.conv2(x, edge_index)
        x = self.bn2(x)
        x = F.relu(x)
        x = self.dropout(x)
        
        # GraphSAGE层3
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
