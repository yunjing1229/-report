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
```
# ============================================================
# 实验7：ResNet-18（主实验）—— 加速版
# 改动：cudnn.benchmark / DataLoader 多进程 / pin_memory /
#       batch 增大 / 混合精度（GPU 时）/ 原生 summary
# ============================================================
import os, time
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


# ---- 原生 summary（零依赖）----
def summary(model, input_size=(3, 224, 224), device=None, batch_size=1, **kwargs):
    if device is None:
        device = next(model.parameters()).device
    device = torch.device(device)
    model = model.to(device); model.eval()
    hooks, records = [], []
    def _hook(name):
        def fn(m, i, o):
            if isinstance(o, torch.Tensor):
                records.append((name, tuple(o.shape[1:]), sum(p.numel() for p in m.parameters())))
            else:
                records.append((name, str(type(o)), sum(p.numel() for p in m.parameters())))
        return fn
    for name, m in model.named_modules():
        if len(list(m.children())) == 0 and not isinstance(m, nn.Identity):
            hooks.append(m.register_forward_hook(_hook(name)))
    with torch.no_grad():
        model(torch.randn(batch_size, *input_size, device=device))
    for h in hooks: h.remove()
    print("=" * 70)
    print(f"{'Layer (type)':<30}{'Output Shape':<25}{'Param #':>10}")
    print("=" * 70)
    total = 0
    for name, shape, n in records:
        total += n
        print(f"{name:<30}{str(shape):<25}{n:>10,}")
    print("=" * 70)
    print(f"Total params: {total:,}")
    print(f"Trainable params: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    print(f"Non-trainable params: {sum(p.numel() for p in model.parameters() if not p.requires_grad):,}")
    print("=" * 70)
    return total


# ============ 超参数与设备 ============
batch_size = 64          # [加速] 16 -> 64（显存不足可改 32）
epochs = 10
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
torch.backends.cudnn.benchmark = True   # [加速] 自动选最快卷积算法
os.makedirs("res", exist_ok=True)
print(f"Using device: {device}, cuda={torch.cuda.is_available()}")

# ============ 数据 ============
transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=3),
    transforms.Resize(224),             # 预训练权重必须 224
    transforms.ToTensor()
])
train_full = datasets.FashionMNIST(root='data', train=True,  download=True, transform=transform)
test_full  = datasets.FashionMNIST(root='data', train=False, download=True, transform=transform)

n = 5
rng = np.random.default_rng(42)
train_idx = rng.choice(len(train_full), len(train_full) // n, replace=False)
test_idx  = rng.choice(len(test_full),  len(test_full)  // n, replace=False)
train_dataset = Subset(train_full, train_idx)
test_dataset  = Subset(test_full,  test_idx)

# [加速] num_workers / pin_memory；Windows 下 num_workers 太大可能报错，用 2
num_workers = 2 if os.name == 'nt' else 4
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,
                          num_workers=num_workers, pin_memory=(device.type == 'cuda'))
test_loader  = DataLoader(test_dataset,  batch_size=batch_size, shuffle=False,
                          num_workers=num_workers, pin_memory=(device.type == 'cuda'))

# ============ 模型 ============
try:
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
except AttributeError:
    model = models.resnet18(pretrained=True)
model.fc = nn.Linear(model.fc.in_features, 10)
model = model.to(device)
optimizer = optim.Adam(model.parameters(), lr=1e-4)

summary(model, input_size=(3, 224, 224), batch_size=1)

# [加速] GPU 时启用混合精度
use_amp = (device.type == 'cuda')
scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

# ============ 训练与测试 ============
accs, losses = [], []
all_preds, all_labels = [], []

t_start = time.time()
for epoch in range(epochs):
    model.train()
    for x, y in train_loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        optimizer.zero_grad()
        with torch.cuda.amp.autocast(enabled=use_amp):
            out = model(x)
            loss = F.cross_entropy(out, y)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

    model.eval()
    correct, total_loss = 0, 0.0
    all_preds, all_labels = [], []
    with torch.no_grad():
        for x, y in test_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.cuda.amp.autocast(enabled=use_amp):
                out = model(x)
            total_loss += F.cross_entropy(out, y, reduction='sum').item()
            preds = out.argmax(1)
            correct += (preds == y).sum().item()
            all_preds.extend(preds.detach().cpu().numpy())
            all_labels.extend(y.detach().cpu().numpy())

    acc = correct / len(test_dataset)
    avg_loss = total_loss / len(test_dataset)
    accs.append(acc); losses.append(avg_loss)
    print(f"Epoch [{epoch+1}/{epochs}] Loss: {avg_loss:.4f} Acc: {acc:.4f} "
          f"({time.time()-t_start:.1f}s)")

# ============ 可视化 ============
plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
plt.plot(losses, marker='o'); plt.title("Test Loss Curve"); plt.xlabel("Epoch"); plt.ylabel("Loss")
plt.subplot(1, 2, 2)
plt.plot(accs, marker='o'); plt.title("Test Accuracy Curve"); plt.xlabel("Epoch"); plt.ylabel("Accuracy")
plt.tight_layout(); plt.savefig("res/resnet18_loss_acc.png"); plt.show()

class_names = ['0','1','2','3','4','5','6','7','8','9']
cm = confusion_matrix(all_labels, all_preds)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=class_names, yticklabels=class_names)
plt.xlabel("Predicted Label"); plt.ylabel("True Label"); plt.title("Confusion Matrix")
plt.tight_layout(); plt.savefig("res/resnet18_confusion_matrix.png"); plt.show()
```
### 4.2 迁移学习对比实验（code2.py）

```
# ============================================================
# 实验7：ResNet-18 迁移学习对比 —— 加速版
# 改动：无预训练模型用 32x32 + conv1 stride=1 + 去 maxpool
#       有预训练模型仍用 224；cudnn/AMP/DataLoader 优化
# ============================================================
import os, time
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import Subset, DataLoader
from torchvision import datasets, transforms, models

# 复用原生 summary（与 main.py 相同，略；实际使用时粘贴 main.py 的 summary 函数）
# from main import summary   # 或直接复制过来

def summary(model, input_size=(3, 224, 224), device=None, batch_size=1, **kwargs):
    if device is None: device = next(model.parameters()).device
    device = torch.device(device); model = model.to(device); model.eval()
    hooks, records = [], []
    def _hook(name):
        def fn(m, i, o):
            if isinstance(o, torch.Tensor):
                records.append((name, tuple(o.shape[1:]), sum(p.numel() for p in m.parameters())))
            else:
                records.append((name, str(type(o)), sum(p.numel() for p in m.parameters())))
        return fn
    for name, m in model.named_modules():
        if len(list(m.children())) == 0 and not isinstance(m, nn.Identity):
            hooks.append(m.register_forward_hook(_hook(name)))
    with torch.no_grad(): model(torch.randn(batch_size, *input_size, device=device))
    for h in hooks: h.remove()
    print("=" * 70)
    print(f"{'Layer (type)':<30}{'Output Shape':<25}{'Param #':>10}")
    print("=" * 70)
    total = 0
    for name, shape, n in records:
        total += n; print(f"{name:<30}{str(shape):<25}{n:>10,}")
    print("=" * 70); print(f"Total params: {total:,}"); print("=" * 70)
    return total


# ============ 超参数与设备 ============
batch_size = 64
epochs = 10
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
torch.backends.cudnn.benchmark = True
os.makedirs("res", exist_ok=True)
num_workers = 2 if os.name == 'nt' else 4
pin = (device.type == 'cuda')
print(f"Using device: {device}, cuda={torch.cuda.is_available()}")

# ============ 两套数据：224（预训练用） / 32（无预训练用） ============
tf_224 = transforms.Compose([
    transforms.Grayscale(3), transforms.Resize(224), transforms.ToTensor()
])
tf_32 = transforms.Compose([
    transforms.Grayscale(3), transforms.Resize(32), transforms.ToTensor()
])
train_224 = datasets.FashionMNIST('data', train=True,  download=True, transform=tf_224)
test_224  = datasets.FashionMNIST('data', train=False, download=True, transform=tf_224)
train_32  = datasets.FashionMNIST('data', train=True,  download=True, transform=tf_32)
test_32   = datasets.FashionMNIST('data', train=False, download=True, transform=tf_32)

n = 10
rng = np.random.default_rng(42)
train_idx = rng.choice(len(train_224), len(train_224) // n, replace=False)
test_idx  = rng.choice(len(test_224),  len(test_224)  // n, replace=False)

train_ds_224 = Subset(train_224, train_idx); test_ds_224 = Subset(test_224, test_idx)
train_ds_32  = Subset(train_32,  train_idx); test_ds_32  = Subset(test_32,  test_idx)

train_loader_224 = DataLoader(train_ds_224, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=pin)
test_loader_224  = DataLoader(test_ds_224,  batch_size=batch_size, shuffle=False,
                              num_workers=num_workers, pin_memory=pin)
train_loader_32  = DataLoader(train_ds_32,  batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=pin)
test_loader_32   = DataLoader(test_ds_32,   batch_size=batch_size, shuffle=False,
                              num_workers=num_workers, pin_memory=pin)


def build_resnet18_small():
    """无预训练模型：32x32 输入，conv1 改 3x3 stride1 + 去 maxpool"""
    model = models.resnet18(weights=None)
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    model.fc = nn.Linear(model.fc.in_features, 10)
    return model


def train_model(use_pretrained=True):
    if use_pretrained:
        print("\n=== 使用预训练权重（224x224，lr=1e-4）===")
        try:
            model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        except AttributeError:
            model = models.resnet18(pretrained=True)
        lr = 1e-4
        train_loader, test_loader, test_ds, in_size = train_loader_224, test_loader_224, test_ds_224, (3, 224, 224)
    else:
        print("\n=== 不使用预训练权重（32x32，lr=1e-3，改 conv1/去 maxpool）===")
        model = build_resnet18_small()
        lr = 1e-3
        train_loader, test_loader, test_ds, in_size = train_loader_32, test_loader_32, test_ds_32, (3, 32, 32)

    if use_pretrained:
        model.fc = nn.Linear(model.fc.in_features, 10)
    model = model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    summary(model, input_size=in_size, batch_size=1)

    use_amp = (device.type == 'cuda')
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    accs, losses = [], []
    for epoch in range(epochs):
        model.train()
        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad()
            with torch.cuda.amp.autocast(enabled=use_amp):
                out = model(x); loss = F.cross_entropy(out, y)
            scaler.scale(loss).backward(); scaler.step(optimizer); scaler.update()

        model.eval()
        correct, total_loss = 0, 0.0
        all_preds, all_labels = [], []
        with torch.no_grad():
            for x, y in test_loader:
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                with torch.cuda.amp.autocast(enabled=use_amp):
                    out = model(x)
                total_loss += F.cross_entropy(out, y, reduction='sum').item()
                preds = out.argmax(1)
                correct += (preds == y).sum().item()
                all_preds.extend(preds.detach().cpu().numpy())
                all_labels.extend(y.detach().cpu().numpy())

        acc = correct / len(test_ds)
        avg_loss = total_loss / len(test_ds)
        accs.append(acc); losses.append(avg_loss)
        print(f"Epoch [{epoch+1}/{epochs}] Loss: {avg_loss:.4f} Acc: {acc:.4f}")

    return accs, losses, model, all_labels, all_preds


# ============ 运行对比 ============
t0 = time.time()
accs_no, losses_no, model_no, labels_no, preds_no = train_model(use_pretrained=False)
t_no = time.time() - t0
t0 = time.time()
accs_pt, losses_pt, model_pt, labels_pt, preds_pt = train_model(use_pretrained=True)
t_pt = time.time() - t0
print(f"\n无预训练用时: {t_no:.1f}s, 有预训练用时: {t_pt:.1f}s")

# ============ 对比可视化 ============
plt.figure(figsize=(14, 5))
plt.subplot(1, 2, 1)
plt.plot(losses_pt, 'o-', label='With Pretrained Weights (224)',    color='red')
plt.plot(losses_no, 's-', label='Without Pretrained Weights (32)', color='green')
plt.title("Test Loss Curve Comparison", fontsize=14, fontweight='bold')
plt.xlabel("Epoch"); plt.ylabel("Loss"); plt.legend(); plt.grid(True, alpha=0.3)
plt.subplot(1, 2, 2)
plt.plot(accs_pt, 'o-', label='With Pretrained Weights (224)',    color='red')
plt.plot(accs_no, 's-', label='Without Pretrained Weights (32)', color='green')
plt.title("Test Accuracy Curve Comparison", fontsize=14, fontweight='bold')
plt.xlabel("Epoch"); plt.ylabel("Accuracy"); plt.legend(); plt.grid(True, alpha=0.3)
plt.tight_layout(); plt.savefig("res/resnet18_loss_acc_comparison.png"); plt.show()
```

## 五 实验结果
### 主试验
<img width="901" height="722" alt="6a43b3208e315715b948220b951b6dc" src="https://github.com/user-attachments/assets/2391df18-463a-4907-a881-7631dde2a70b" />
<img width="885" height="801" alt="9a2f21fa7261a04832c3c82fd57bc2d" src="https://github.com/user-attachments/assets/5a8fcf92-ae4b-4826-a65c-890839da8ed1" />
<img width="967" height="570" alt="95859d20ae7219c1183deeaa6a49ab3" src="https://github.com/user-attachments/assets/e853518f-a7ac-4a64-9059-a02754b2283a" />

损失值曲线和准确率曲线
<img width="1298" height="519" alt="image" src="https://github.com/user-attachments/assets/601f4528-69d4-4f70-b6e9-9eeb81240cf0" />

混淆矩阵
<img width="999" height="743" alt="image" src="https://github.com/user-attachments/assets/cee7dc88-5efa-43c2-804d-6e566a70f263" />


### 迁移学习对比
<img width="402" height="148" alt="image" src="https://github.com/user-attachments/assets/efbb67d8-2874-4db6-9e6a-2b03f1eaecb7" />
<img width="428" height="82" alt="image" src="https://github.com/user-attachments/assets/815c6b23-337f-4dca-b56c-fa2ed63718fc" />
<img width="376" height="145" alt="ed75ae8002a27d86ca4cd80bbc9b3a9" src="https://github.com/user-attachments/assets/62833efb-46fd-4b43-ab99-2953c4f64821" />

<img width="187" height="78" alt="image" src="https://github.com/user-attachments/assets/33eac0e1-f3d6-4c36-9634-d8a785fef05b" />

从训练日志和 Loss/Accuracy 曲线可以看到：

预训练模型在较少 epoch 内收敛较快，前期 loss 快速下降、accuracy 快速上升，说明预训练权重提供了良好的初始特征，迁移学习在小数据场景下优势明显。

无预训练模型从随机初始化开始，收敛较慢，loss 波动较大，accuracy 上升相对缓慢，需要更多 epoch 或更大学习率才能达到较好效果。

后期曲线出现轻微波动，主要是因为训练/测试数据只随机抽取了一部分，样本覆盖不完整，属于正常现象。

整体上，预训练模型测试准确率明显高于无预训练模型，验证了迁移学习能利用大规模数据学到的通用特征，在小数据集上快速获得较好性能。

## 六、实验心得与总结
通过本次实验，我对 ResNet 残差网络结构和迁移学习有了更直观的认识。

在模型结构方面，通过 summary 打印的网络结构可以看出，ResNet-18 由多层卷积和多个残差块组成。虽然结构中没有直接显示跳跃连接，但残差连接实际封装在 BasicBlock 内部。通过残差结构，网络在不断加深的同时仍能保持较好的训练效果，这也解释了为什么通道数逐步增大、特征图尺寸逐步减小，但模型依然可以稳定训练。

在训练结果上，使用预训练权重的 ResNet-18 在较少训练轮次和小数据下就能取得较高分类准确率，整体表现稳定；后期准确率轻微波动，主要是训练数据随机抽取一部分导致的，属于正常现象。通过混淆矩阵可以发现大多数类别都能被正确分类，只有少数外观相似的类别之间存在误判，整体分类效果比较理想。

在迁移学习对比实验中，有无预训练权重的差异非常明显。使用预训练权重的模型训练初期就有较好性能，而不使用预训练权重的模型收敛较慢、准确率较低。这说明迁移学习能够充分利用大规模数据集上学到的通用特征，在小数据集任务中具有明显优势。

本次实验也让我体会到实际训练中工程细节的重要性：CPU 环境下 224×224 的 ResNet-18 计算量很大，需要合理调整输入尺寸、batch size、数据量和 num_workers 等参数；同时要注意 AMP、DataLoader 在 Windows/Jupyter 下的兼容问题。通过分段调试、逐步缩小规模，我学会了定位训练卡住的原因，也提升了自己训练深度学习模型的实际能力。

总体来看，本次实验让我对 ResNet 网络结构和迁移学习方法有了更清楚的理解，为后续相关实验和课程学习打下了基础。








