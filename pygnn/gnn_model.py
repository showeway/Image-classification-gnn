import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv, global_mean_pool, BatchNorm

class LightGNN(nn.Module):
    def __init__(self, in_dim=2048, hidden=256, num_classes=10, dropout=0.5):
        super().__init__()
        
        # 降维层，将2048维降到512维
        self.feature_projection = nn.Linear(in_dim, 512)
        self.bn0 = BatchNorm(512)
        
        # 第一层
        self.conv1 = GATConv(512, hidden, heads=4, dropout=0.2)
        self.bn1 = BatchNorm(hidden * 4)
        
        self.conv2 = GATConv(hidden * 4, hidden, heads=4, dropout=0.2)
        self.bn2 = BatchNorm(hidden * 4)
        
        self.conv3 = GATConv(hidden * 4, hidden, heads=2, dropout=0.2)
        self.bn3 = BatchNorm(hidden * 2)
        
        # 全连接层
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

        # 第一层
        x = self.conv1(x, edge_index)
        x = self.bn1(x)
        x = F.elu(x)
        x = self.dropout(x)
        
        # 第二层
        x = self.conv2(x, edge_index)
        x = self.bn2(x)
        x = F.elu(x)
        x = self.dropout(x)
        
        # 第三层
        x = self.conv3(x, edge_index)
        x = self.bn3(x)
        x = F.elu(x)
        
        # 全局池化
        x = global_mean_pool(x, batch)
        
        # 全连接层
        x = self.fc1(x)
        x = self.bn4(x)
        x = F.relu(x)
        x = self.dropout(x)
        
        x = self.fc2(x)
        
        return F.log_softmax(x, dim=1)

