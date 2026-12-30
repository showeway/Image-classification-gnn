import os

# 项目根目录（自动定位：crectivae/），不依赖硬编码绝对路径
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# config = {
#     'data_root': os.path.join(PROJECT_ROOT, 'data', 'cifar-10-batches-py'),
#     'model_type': 'GAT',      # 可选: GCN, GAT, GIN, GraphSAGE（单模型训练用）
#     'hidden_dim': 256,  
#     'num_classes': 10,
#     'learning_rate': 0.001,  
#     'batch_size': 64,  
#     'epochs': 500,  
#     'max_nodes': 50, 
#     'save_every': 10,
#     'train_samples_per_class': 1000,  
#     'test_samples_per_class': 800,   
#     'dropout': 0.5,
#     'weight_decay': 1e-4,
#     'patience': 100,  
# }

config = {
    'data_root': os.path.join(PROJECT_ROOT, 'data', 'MNIST_data'),
    'model_type': 'GAT',
    'hidden_dim': 256,
    'num_classes': 10,           # MNIST 也是10类(0-9)
    'learning_rate': 0.001,
    'batch_size': 64,
    'epochs': 500,
    'max_nodes': 30,             # MNIST是简单手写体，30个超像素就够了
    'save_every': 10,
    'train_samples_per_class': 1000,   # 每类1000张，总共10000张（MNIST有60000训练集，取一部分加快速度）
    'test_samples_per_class': 1000,    # 每类1000张，总共10000张
    'dropout': 0.5,
    'weight_decay': 1e-4,
    'patience': 100,
}