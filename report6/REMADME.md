# 实验六：基于 Inception-v3 的迁移学习图像分类
## 一、实验目的
了解并掌握预训练卷积神经网络（Inception-v3）的加载与使用方法；

学会使用 PyTorch 的 torchvision.models 导入官方预训练权重；

掌握迁移学习的基本流程：替换分类头、冻结/微调参数、训练与测试；

在 Fashion-MNIST 数据集上完成 10 类服装图像的分类任务，并分析训练过程与结果。

# 二、实验内容与步骤
## 2.1 导入依赖包
实验基于 PyTorch 框架，使用 torchvision 提供的官方 Inception-v3 模型及预训练权重，并用 torchsummary 查看网络结构。
```
#%%
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import Subset
from torchsummary import summary
import numpy as np

batch_size = 16
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
```
