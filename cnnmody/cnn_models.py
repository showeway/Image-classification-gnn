"""
CNN对照模型 - 与GNN共享ResNet50特征提取器
用于公平对比验证GNN的优越性
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models


class CNNControl(nn.Module):
    """
    GNN的公平对照模型
    - 使用和GNN完全相同的ResNet50特征提取器（冻结）
    - 去掉图结构，用全局平均池化代替
    - 分类头结构和GNN一致
    """
    def __init__(self, num_classes=10, dropout=0.5):
        super().__init__()
        
        # 和GNN完全一样的ResNet50特征提取器（冻结）
        resnet = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
        self.features = nn.Sequential(*list(resnet.children())[:-2])
        for param in self.features.parameters():
            param.requires_grad = False
        
        # 分类头（和GNN的FC结构保持一致）
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc1 = nn.Linear(2048, 256)
        self.bn = nn.BatchNorm1d(256)
        self.fc2 = nn.Linear(256, num_classes)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x):
        # ResNet50特征提取（和GNN完全相同）
        x = self.features(x)           # (B, 2048, 7, 7)
        x = self.global_pool(x)        # (B, 2048, 1, 1)
        x = x.view(x.size(0), -1)      # (B, 2048)
        x = self.dropout(F.relu(self.bn(self.fc1(x))))
        x = self.dropout(x)
        x = self.fc2(x)
        return x
