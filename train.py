# ==========================================================
#  step4: 用 PyTorch 训练一个神经网络识别手写数字（MNIST）
#  运行前必须先装库:  pip install torch torchvision -i https://pypi.tuna.tsinghua.edu.cn/simple
#  运行: python step4_mnist.py
#  第一次运行会自动下载约 11MB 的数据到 ./data 目录
# ==========================================================
import os

# 【这台机器专用】系统里留着一套失效的代理变量（127.0.0.1:7897，代理软件没开），
# 下载 MNIST 时 urllib 会去连它而失败，所以先摘掉。
# 如果你以后需要走代理，把下面这 3 行删掉即可。
for _k in list(os.environ):
    if "proxy" in _k.lower():
        del os.environ[_k]

import torch
torch.manual_seed(0)
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

# ---------- 1. 数据 ----------
train_tf = transforms.Compose([
    transforms.RandomRotation(15),
    transforms.RandomAffine(0, translate=(0.1, 0.1)),
    transforms.ToTensor(),
])
test_tf = transforms.ToTensor()

train_set = datasets.MNIST("./data", train=True,  download=True, transform=train_tf)
test_set  = datasets.MNIST("./data", train=False, download=True, transform=test_tf)
train_set = torch.utils.data.Subset(train_set, range(1000))   # 只留 1000 张图

train_loader = DataLoader(train_set, batch_size=64,   shuffle=True)   # 每批 64 张，打乱
test_loader  = DataLoader(test_set,  batch_size=1000, shuffle=False)

# ---------- 2. 模型：784 -> 128 -> 10 ----------
class mlp(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1=nn.Linear(784,128)
        self.relu=nn.ReLU()
        self.fc2=nn.Linear(128,128)
        self.fc3=nn.Linear(128,10)

    def forward(self,x):
        x=x.flatten(1)
        h=self.relu(self.fc1(x))
        h=self.relu(self.fc2(h))
        h=self.relu(h)
        return self.fc3(h)

model=mlp()

opt = torch.optim.Adam(model.parameters(), lr=1e-3)   # 优化器：帮你更新参数
loss_fn = nn.CrossEntropyLoss()                       # 分类任务的标准损失

# ---------- 3. 训练 ----------
EPOCHS = 20
for epoch in range(EPOCHS):
    model.train()                                     # 切换到训练模式
    for x, y in train_loader:
        loss = loss_fn(model(x), y)                   # 前向 + 算损失
        opt.zero_grad()                               # 清空上一轮的梯度
        loss.backward()                               # 反向传播（自动求导）
        opt.step()                                    # 更新参数

    # 每个 epoch 结束，在测试集上验一次
    model.eval()                                      # 切换到评估模式
    correct = 0
    with torch.no_grad():                             # 评估不需要梯度
        for x, y in test_loader:
            correct += (model(x).argmax(1) == y).sum().item()
    acc = correct / len(test_set)
    print(f"epoch {epoch + 1}/{EPOCHS}  train_loss={loss.item():.4f}  test_acc={acc * 100:.2f}%")

# ---------- 4. 拿几个样本看看它对不对 ----------
model.eval()
x, y = next(iter(test_loader))
with torch.no_grad():
    pred = model(x).argmax(1)
for i in range(8):
    mark = "OK " if pred[i] == y[i] else "WRONG"
    print(f"{mark}  true={y[i].item()}  pred={pred[i].item()}")

# ---------- 5. 画出来看看（这一段删掉也不影响训练）----------
# try:
#     import matplotlib.pyplot as plt
#     fig, axes = plt.subplots(2, 4, figsize=(9, 5))
#     for ax, img, t, p in zip(axes.ravel(), x, y, pred):
#         ax.imshow(img.squeeze().numpy(), cmap="gray")
#         ax.set_title(f"true {t.item()} / pred {p.item()}")
#         ax.axis("off")
#     plt.tight_layout()
#     plt.savefig("mnist_predictions.png", dpi=110)
#     plt.show()
# except Exception as e:
#     print("(plot skipped:", e, ")")
