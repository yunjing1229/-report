# 实验7 ResNet残差网络
## 一、实验目的
本次实验基于 ResNet-18 官方网络架构及其预训练权重，以 MNIST/FashionMNIST 数据集为分类任务构建分类模型。通过加载预训练的 ResNet-18 模型，加深对残差网络结构特点及迁移学习基本原理的理解，掌握在 PyTorch 中加载预训练模型、替换分类头、微调训练与结果可视化的完整流程。
## 二、实验环境与内容
框架：PyTorch

设备：GPU（CUDA）优先，否则 CPU

主要库：torch、torchvision、torchsummary、matplotlib、sklearn、seaborn、numpy

## 三、实验原理
### 3.1 残差网络（ResNet）
<img width="1438" height="397" alt="image" src="https://github.com/user-attachments/assets/063b5c2a-ba15-4414-8c3b-d740fa737ee2" />


### 3.2 迁移学习
迁移学习利用在大规模数据集（ImageNet）上预训练得到的通用特征，将其迁移到小规模目标任务上。常用策略包括：

特征提取：冻结 backbone，仅训练分类头；

微调（Fine-tuning）：以较小学习率更新全部或部分参数。

本实验采用微调策略，将 model.fc 替换为 10 类线性层，预训练模型用 lr=1e-4，无预训练模型用 lr=1e-3。

## 四、实验内容与代码
### 4.1 主实验：预训练 ResNet-18 训练与评估
#### 4.1.1 导入必要库
```
import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import Subset, DataLoader
from torchvision import datasets, transforms, models
```
#### 4.1.2 设置超参数与设备
```
# ============ 2. 超参数与设备 ============
batch_size = 16
epochs = 10
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
os.makedirs("res", exist_ok=True)          # [修改] 提前创建保存目录，避免 savefig 报错
```
#### 4.1.3 加载数据与预处理
由于 ResNet-18 预训练权重在 ImageNet 上训练，标准输入为 3×224×224，因此需对 28×28 单通道 MNIST 图像做预处理：

```
# ============ 3. 数据加载与预处理 ============
transform = transforms.Compose([
    transforms.Resize(224),
    transforms.Grayscale(num_output_channels=3),   # 单通道 -> 三通道，匹配预训练权重
    transforms.ToTensor()
])

train_full = datasets.FashionMNIST(root='data', train=True,  download=True, transform=transform)
test_full  = datasets.FashionMNIST(root='data', train=False, download=True, transform=transform)

n = 5                                   # 使用 1/n 的数据
rng = np.random.default_rng(42)
train_idx = rng.choice(len(train_full), len(train_full) // n, replace=False)
test_idx  = rng.choice(len(test_full),  len(test_full)  // n, replace=False)

train_dataset = Subset(train_full, train_idx)
test_dataset  = Subset(test_full,  test_idx)

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
test_loader  = DataLoader(test_dataset,  batch_size=batch_size, shuffle=False)
```
#### 4.1.4 导入官方模型并替换分类头
```
# ============ 4. 导入官方模型 ============
model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
model.fc = nn.Linear(model.fc.in_features, 10)     # 替换分类头为 10 类
model = model.to(device)
optimizer = optim.Adam(model.parameters(), lr=1e-4)
summary(model, input_size=(3, 224, 224))
```
