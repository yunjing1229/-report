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
  ```

  ### 3. 实例化模型、损失函数与优化器

本节完成模型实例化、损失函数定义与优化器配置：

- **模型实例化**：创建 `Autoencoder` 对象，包含编码器与解码器两部分
- **损失函数**：采用均方误差（`MSELoss`），衡量重建图像与原始图像在像素层面的差异，适用于连续像素值的回归/重建任务
- **优化器**：采用 `Adam` 优化器，学习率设为 `1e-3`，用于更新编码器与解码器中的全部可训练参数

```python
model = Autoencoder()
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=1e-3)
```
### 4. 载入 MNIST 数据集

使用 `torchvision.datasets.MNIST` 加载 MNIST 手写数字训练集，并通过 `transforms.ToTensor()` 将 PIL 图像转换为张量，同时把像素值归一化到 0~1 区间，便于网络输入与 MSE 损失计算。

- **数据预处理**：`transforms.ToTensor()`，将 28×28 灰度图转为 `[1, 28, 28]` 张量，像素值归一化到 0~1
- **数据集**：`MNIST`，`root='./data'`，`train=True`，首次运行自动下载
- **数据加载器**：`DataLoader`，`batch_size=64`，`shuffle=True`，训练时按批次打乱读取

```python
transform = transforms.Compose([transforms.ToTensor()])
train_dataset = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
```
### 5. 训练模型

训练轮数设为 20 轮。每个 batch 的处理流程如下：

1. 从 `train_loader` 取出 `inputs`，丢弃标签（自编码器不需要类别标签）
2. 将 `[batch_size, 1, 28, 28]` 的图像展平为 `[batch_size, 784]`
3. 前向传播：`outputs = model(inputs)`，得到重建输出
4. 计算重建损失：`loss = criterion(outputs, inputs)`，标签即输入本身
5. `optimizer.zero_grad()` 清零上一步梯度
6. `loss.backward()` 反向传播计算梯度
7. `optimizer.step()` 更新编码器与解码器参数

每轮训练结束后打印当前 epoch 的损失值，用于观察收敛情况。

```python
num_epochs = 20
for epoch in range(num_epochs):
    for data in train_loader:
        inputs, _ = data
        inputs = inputs.view(inputs.size(0), -1)  # 展平图片

        # 前向传播
        outputs = model(inputs)
        loss = criterion(outputs, inputs)

        # 反向传播和优化
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

print(f'Epoch [{epoch+1}/{num_epochs}], Loss: {loss.item():.4f}')
```
### 6. 可视化重建图像

定义 `visualize_reconstruction` 函数，用于将模型重建结果与原始图像并列展示：

- `model.eval()`：切换为评估模式，关闭 Dropout / BatchNorm 的训练态行为
- `images.view(images.size(0), -1)`：将 `[N, 1, 28, 28]` 展平为 `[N, 784]`
- `with torch.no_grad()`：关闭梯度计算，仅做前向推理，节省显存并加速
- `reconstructions = model(images)`：得到重建输出
- `reconstructions.view(..., 1, 28, 28)`：将重建结果还原为图像格式
- `plt.subplot(2, rows, ...)`：绘制 2 行 × rows 列子图，上行为原始图像、下行为重建图像，逐列对比

```python
def visualize_reconstruction(model, images, rows=10):
    model.eval()  # 将模型设置为评估模式
    images = images.view(images.size(0), -1)  # 展平图片
    with torch.no_grad():
        reconstructions = model(images)

    # 将重建的图像转换回图片格式
    reconstructions = reconstructions.view(reconstructions.size(0), 1, 28, 28)
    plt.figure(figsize=(15, 5))
    for i in range(rows):
        plt.subplot(2, rows, i+1)
        plt.imshow(images[i].reshape(28, 28), cmap='gray')
        plt.axis('off')
        plt.subplot(2, rows, rows+i+1)
        plt.imshow(reconstructions[i].reshape(28, 28), cmap='gray')
        plt.axis('off')
    plt.show()
```
最后从训练集中取一个 batch 的图像并可视化重建结果：
```
python
images, _ = next(iter(train_loader))
visualize_reconstruction(model, images, rows=5)
```

运行结果：
<img width="474" height="603" alt="c1c5db305a679e4ea893fcbd12a04ca" src="https://github.com/user-attachments/assets/76343a57-9b27-4537-b934-71cc7a9f29db" />
<img width="1204" height="519" alt="329b780d44de00a5cb144d1586e21d1" src="https://github.com/user-attachments/assets/489031ef-417d-4f0e-b988-362403bbcee4" />




## 三、实验结果与分析

### 1. 训练损失变化

训练过程中每轮输出一次损失值（20 轮）。随着训练进行，MSE 损失持续下降并逐渐收敛到较低水平，说明编码器能够将输入图像压缩为 64 维潜在表示，解码器也能较好地由该表示恢复原始像素信息，模型学习到了数据的主要结构特征。

### 2. 重建图像可视化分析

通过 `visualize_reconstruction` 输出的对比图可以看到：
<img width="1204" height="519" alt="329b780d44de00a5cb144d1586e21d1" src="https://github.com/user-attachments/assets/aa6f1b03-e745-42d0-b0c7-a861b0b6f793" />


> 上行为原始 MNIST 图像，下行为自编码器重建图像（rows=5）

- 重建图像整体上保留了原始数字的轮廓与笔画走势，数字形状清晰可辨，说明自编码器成功学到了 MNIST 数据的低维流形结构
- 由于潜在空间维度从 784 被压缩到 64，部分细节（如笔画边缘的锐利度、细小断裂处）存在一定模糊和损失，这是有损压缩的必然结果
- 模型使用 Sigmoid 输出层，重建像素值严格落在 0~1 之间，与输入像素分布一致，避免了像素越界带来的重建失真

**图中样本逐列对比**：

| 列 | 原始数字 | 重建效果 |
|---|---|---|
| 1 | 8 | 轮廓保留完整，交叉处略模糊 |
| 2 | 1 | 竖笔清晰，边缘轻微柔化 |
| 3 | 6 | 环形结构完整，笔画粗细基本一致 |
| 4 | 0 | 闭合环清晰，上下边缘略有模糊 |
| 5 | 6 | 弯曲走势保留，尾部细节略平滑 |

从图中可见，5 个样本的重建结果均能辨认出与原图一致的数字类别，说明 64 维潜在表示保留了足够的类别与形状信息；同时重建图像的笔画边缘比原图更平滑、少量细节丢失，体现了有损压缩的典型特征。

### 3. 结构特点总结

| 对比项 | 实验 7（ResNet 分类） | 实验 8（自编码器重建） |
|---|---|---|
| 学习范式 | 有监督学习 | 无监督学习（标签即输入） |
| 任务类型 | 分类 | 回归 / 重建 |
| 损失函数 | 交叉熵 | MSE |
| 是否使用预训练权重 | 是（迁移学习） | 否 |
| 模型结构 | 8 个 BasicBlock 残差模块 | 4 层全连接，编码解码对称 |
| 关键中间结构 | 残差连接 | 64 维瓶颈层 |
| 主要应用 | 类别判别 | 特征提取、降维、图像去噪 |

- 自编码器属于无监督学习范式：不需要类别标签，训练目标就是重构输入本身，这与实验 7 的有监督分类任务形成鲜明对比
- 编码器与解码器结构基本对称，中间的 64 维瓶颈层是信息压缩的关键，其维度决定了对输入信息保留程度的取舍
- 损失函数采用 MSE 而非交叉熵，是因为输出为连续像素值，属于回归任务而非分类任务
- 与实验 7 的 ResNet 迁移学习相比，自编码器不涉及预训练权重，模型轻量、训练成本低，但更适合特征提取、降维与图像去噪等重建类任务，而非类别判别

### 4. 实验结论

本实验成功构建并训练了基于全连接层的自编码器，在 MNIST 数据集上实现了有效的图像压缩与重建。通过 20 轮训练，MSE 损失稳定收敛，重建图像能够清晰还原数字的主体形态，验证了“编码—瓶颈—解码”结构在无监督特征学习中的有效性。
