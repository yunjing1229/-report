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
