"""GIN (Graph Isomorphism Network) 模型"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GINConv, global_mean_pool, BatchNorm


class GINModel(nn.Module):
    """
    图同构网络模型
    使用MLP作为更新函数，理论上表达能力最强（与WL-test等价）
    GIN的核心公式: h_i^{(k+1)} = MLP((1+ε) * h_i^{(k)} + Σ_{j∈N(i)} h_j^{(k)})
    """
    def __init__(self, in_dim=2048, hidden=256, num_classes=10, dropout=0.5):
        super().__init__()
        
        # 特征降维层
        self.feature_projection = nn.Linear(in_dim, 512)
        self.bn0 = BatchNorm(512)
        
        # GIN卷积层（每层内置MLP作为更新函数）
        # 第一层
        nn1 = nn.Sequential(
            nn.Linear(512, hidden),
            nn.BatchNorm1d(hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
        )
        self.conv1 = GINConv(nn1, train_eps=True)  # train_eps: 可学习的ε参数
        self.bn1 = BatchNorm(hidden)
        
        # 第二层
        nn2 = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.BatchNorm1d(hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
        )
        self.conv2 = GINConv(nn2, train_eps=True)
        self.bn2 = BatchNorm(hidden)
        
        # 第三层
        nn3 = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.BatchNorm1d(hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
        )
        self.conv3 = GINConv(nn3, train_eps=True)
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

        # GIN层1
        x = self.conv1(x, edge_index)
        x = self.bn1(x)
        x = F.relu(x)
        x = self.dropout(x)
        
        # GIN层2
        x = self.conv2(x, edge_index)
        x = self.bn2(x)
        x = F.relu(x)
        x = self.dropout(x)
        
        # GIN层3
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
