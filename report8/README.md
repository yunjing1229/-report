# 实验八：自编码器（Autoencoder）

> 基于 PyTorch 的全连接自编码器，在 MNIST 数据集上完成图像压缩与重建实验

---

## 目录

- [一、实验目的](#一实验目的)
- [二、实验内容](#二实验内容)
  - [1. 导入必要库](#1-导入必要库)
  - [2. 定义自编码器模型](#2-定义自编码器模型)
  - [3. 实例化模型、损失函数与优化器](#3-实例化模型损失函数与优化器)
  - [4. 载入 MNIST 数据集](#4-载入-mnist-数据集)
  - [5. 训练模型](#5-训练模型)
  - [6. 可视化重建图像](#6-可视化重建图像)
- [三、实验结果与分析](#三实验结果与分析)
  - [1. 训练损失变化](#1-训练损失变化)
  - [2. 重建图像可视化分析](#2-重建图像可视化分析)
  - [3. 结构特点总结](#3-结构特点总结)
  - [4. 实验结论](#4-实验结论)

---

## 一、实验目的

本次实验基于 PyTorch 深度学习框架，构建一个全连接自编码器（Autoencoder），以 MNIST 手写数字数据集为对象完成图像重建任务。实验通过搭建“编码器—解码器”结构，将 28×28 的输入图像压缩到低维潜在空间后再重建，旨在加深对无监督学习、特征压缩与图像重建基本原理的理解，并掌握自编码器的训练流程与重建效果的可视化方法。

---

## 二、实验内容

### 1. 导入必要库

| 库 | 作用 |
|---|---|
| `torch` | PyTorch 核心库，提供张量操作与 GPU 加速 |
| `torch.nn` | 神经网络模块，包含各种层、损失函数和模型定义类 |
| `torch.optim` | 优化算法模块，提供 SGD、Adam 等优化器 |
| `torchvision.datasets` | 官方数据集加载（如 MNIST） |
| `torchvision.transforms` | 数据预处理和增强工具 |
| `torch.utils.data.DataLoader` | 批量读取与打乱数据 |
| `matplotlib.pyplot` | 数据可视化库，用于绘制图表和图像显示 |

```python
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
```

### 2. 定义自编码器模型

自编码器由编码器和解码器两部分组成：

- **编码层**：将展平后的 28×28=784 维输入逐步压缩为 128 维、64 维，使用 ReLU 激活函数，得到低维潜在表示
- **解码层**：将 64 维潜在表示逐步还原为 128 维、784 维，最后一层使用 Sigmoid 函数以确保输出像素值落在 0 到 1 之间，与输入数据分布匹配

```python
class Autoencoder(nn.Module):
    def __init__(self):
        super(Autoencoder, self).__init__()
        # 编码层
        self.encoder = nn.Sequential(
            nn.Linear(28 * 28, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU()
        )
        # 解码层
        self.decoder = nn.Sequential(
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Linear(128, 28 * 28),
            nn.Sigmoid()
        )

    def forward(self, x):
        x = self.encoder(x)
        x = self.decoder(x)
        return x
