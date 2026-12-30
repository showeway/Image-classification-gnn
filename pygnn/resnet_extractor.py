import torch
import torch.nn as nn
import torchvision.models as models

class FeatureExtractor(nn.Module):
    def __init__(self):
        super().__init__()
        # 使用ResNet50获取更丰富的特征
        resnet = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
        
        # 移除最后的全连接层和平均池化层
        self.features = nn.Sequential(*list(resnet.children())[:-2])

        # 冻结参数（节省显存）
        for param in self.features.parameters():
            param.requires_grad = False

    def forward(self, x):
        return self.features(x)