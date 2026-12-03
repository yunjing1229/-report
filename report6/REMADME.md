# 实验六：基于 Inception-v3 的迁移学习图像分类
## 一、实验目的
了解并掌握预训练卷积神经网络（Inception-v3）的加载与使用方法；

学会使用 PyTorch 的 torchvision.models 导入官方预训练权重；

掌握迁移学习的基本流程：替换分类头、冻结/微调参数、训练与测试；

在 Fashion-MNIST 数据集上完成 10 类服装图像的分类任务，并分析训练过程与结果。

## 二、实验内容与步骤
### 2.1 导入依赖包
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
### 2.2 数据准备：Fashion-MNIST 转为 3×299×299
Inception-v3 要求输入为 3 通道、299×299 的图像。Fashion-MNIST 原始图像为 1 通道 28×28，因此需要进行尺寸缩放与灰度转三通道的预处理。同时，出于硬件条件限制，仅按比例抽取部分数据（n=100，即取约 1% 的样本）进行训练与测试。
```
# ---- 1. 数据: Fashion-MNIST 3x299x299, 仅取 n % ----
transform = transforms.Compose([
    transforms.Resize(299),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor()
])
train_full = datasets.FashionMNIST('data', train=True, download=True, transform=transform)
test_full = datasets.FashionMNIST('data', train=False, download=True, transform=transform)

n = 100  # 根据硬件实际情况选取不同比例的数据
rng = np.random.default_rng(42)
train_idx = rng.choice(len(train_full), len(train_full)//n, replace=False)
test_idx = rng.choice(len(test_full), len(test_full)//n, replace=False)

train_loader = torch.utils.data.DataLoader(Subset(train_full, train_idx),
                                    batch_size=batch_size, shuffle=True)
test_loader = torch.utils.data.DataLoader(Subset(test_full, test_idx),
                                    batch_size=batch_size, shuffle=False)
```
执行完之后
<img width="791" height="180" alt="image" src="https://github.com/user-attachments/assets/abd1e87b-a2d4-4af0-8d35-bbfabe1118c2" />


### 2.3 加载官方 Inception-v3 并替换分类头
直接调用 models.inception_v3 并加载 Inception_V3_Weights.DEFAULT 官方预训练权重。由于原模型在 ImageNet 上为 1000 类分类，而本任务为 10 类，因此仅替换最后的全连接层 fc，将其输出维度改为 10。优化器采用 Adam，学习率设为 1e-4。

```
# ---- 2. 导入官方 Inception-v3和权重, 只换 fc ----
model = models.inception_v3(weights=models.Inception_V3_Weights.DEFAULT)
model.fc = nn.Linear(model.fc.in_features, 10)
model = model.to(device)

optimizer = optim.Adam(model.parameters(), lr=1e-4)
```
### 2.4 训练与测试
训练共进行 10 个 epoch。每个 epoch 中，先在训练集上以交叉熵损失进行反向传播更新参数；随后在测试集上以 eval 模式评估，记录平均损失与准确率。
```
# ---- 3. 训练 / 测试 ----
epochs = 10
accs, losses = [], []
for epoch in range(epochs):
    model.train()
    for x, y in train_loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        out = model(x).logits
        loss = F.cross_entropy(out, y)
        loss.backward()
        optimizer.step()

    model.eval()
    correct, total_loss = 0, 0.
    with torch.no_grad():
        for x, y in test_loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            total_loss += F.cross_entropy(out, y).item()
            correct += (out.argmax(1) == y).sum().item()

    acc = correct / len(test_loader)
    avg_loss = total_loss / len(test_loader)
    accs.append(acc)
    losses.append(avg_loss)
    print(f'epoch {epoch}: loss={avg_loss:.4f}, acc={acc:.4f}')
```

## 三、实验结果与分析
使用老师代码进行训练和测试时，发现运行的特别慢，所以进行了修改
1. 减少 epochs 数量
参考代码里写了 epochs = 10，在 CPU 上跑 10 轮不现实。改成 epochs = 2 或者 epochs = 3 先看看效果。

2. 缩小输入图片尺寸
Inception-v3 默认要求 299，但这会让 CPU 压力巨大，可以把它改小一点。
最简单的方法是：把 transforms.Resize改成 transforms.Resize 或 Resize。虽然模型会提示尺寸不是 299，但 PyTorch 会自适应。这样计算量会锐减几十倍！
修改代码

···
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import Subset
import numpy as np

# 强制使用 CPU
device = torch.device('cpu') 
print("当前使用的设备:", device)

# 1. 数据准备 (n=300, 约 200张训练图，33张测试图)
# 为了加速，我们把 resize 从 299 改成了 128 (只为了快速实验，作业要求299的话请改回去)
transform = transforms.Compose([
    transforms.Resize(299), 
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor()
])

train_full = datasets.FashionMNIST('data', train=True, download=True, transform=transform)
test_full = datasets.FashionMNIST('data', train=False, download=True, transform=transform)

n = 300 
rng = np.random.default_rng(42)
train_idx = rng.choice(len(train_full), len(train_full)//n, replace=False)
test_idx = rng.choice(len(test_full), len(test_full)//n, replace=False)

# 加上 num_workers=0 防卡死
train_loader = torch.utils.data.DataLoader(Subset(train_full, train_idx), batch_size=16, shuffle=True, num_workers=0)
test_loader = torch.utils.data.DataLoader(Subset(test_full, test_idx), batch_size=16, shuffle=False, num_workers=0)

print(f"训练集大小: {len(train_idx)}, 测试集大小: {len(test_idx)}")

# 2. 模型加载
model = models.inception_v3(weights=models.Inception_V3_Weights.DEFAULT)
model.fc = nn.Linear(model.fc.in_features, 10)
model.AuxLogits.fc = nn.Linear(model.AuxLogits.fc.in_features, 10) # 修复辅助分类器
model = model.to(device)

optimizer = optim.Adam(model.parameters(), lr=1e-4)

# 3. 训练 / 测试 (epochs设为2)
epochs = 2
for epoch in range(epochs):
    print(f"\n--- 开始 Epoch {epoch} ---")
    model.train()
    for i, (x, y) in enumerate(train_loader):
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        
        # 训练时带上辅助分类器
        outputs = model(x)
        out = outputs.logits
        aux = outputs.aux_logits
        
        loss_main = F.cross_entropy(out, y)
        loss_aux = F.cross_entropy(aux, y)
        loss = loss_main + 0.4 * loss_aux # Inception默认的辅助损失权重
        
        loss.backward()
        optimizer.step()
        
        if i % 5 == 0:
            print(f"  训练中: batch {i}/{len(train_loader)}, loss={loss.item():.4f}")

    print(f"--- 开始测试 Epoch {epoch} ---")
    model.eval()
    correct, total_loss = 0, 0.
    with torch.no_grad():
        for x, y in test_loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            total_loss += F.cross_entropy(out, y).item() * x.size(0)
            correct += (out.argmax(1) == y).sum().item()
            
    acc = correct / len(test_loader.dataset)
    avg_loss = total_loss / len(test_loader.dataset)
    print(f'>>> Epoch {epoch} 结果: loss={avg_loss:.4f}, acc={acc:.4f}')
    ···
    
