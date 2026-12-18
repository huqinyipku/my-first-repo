# ============================================================
#  Day 3: FashionMNIST + 验证集 + 早停
#
#  昨天：MNIST + 固定 5 轮
#  今天：换一个难得多的数据集 + 用验证集决定什么时候停
#
#  任务：把下面 6 个 TODO 填完，跑通
#  验收：
#    1) 看到 "early stop at epoch X"
#    2) 最后打印 final test acc，应在 85% 以上
#    3) 能解释：为什么不能用测试集来决定什么时候停
#
#  运行：python day3_fashion.py
# ============================================================

import torch
from torch import nn
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

torch.manual_seed(0)
tf = transforms.ToTensor()

# ---------- TODO 1：数据 ----------
# 用 datasets.FashionMNIST 替换 MNIST（API 和 MNIST 完全一样）
#   train_full: train=True,  download=True, transform=tf
#   test_set  : train=False, download=True, transform=tf
# 数据已经下载好在 ./data/FashionMNIST，不用重下
train_full=datasets.FashionMNIST("./data/FashionMNIST",train=True,download=True,transform=tf)
test_set=datasets.FashionMNIST("./data/FashionMNIST",train=False,download=True,transform=tf)

# ---------- TODO 2：切出验证集 ----------
# 从 train_full 里切 50000 张训练 + 10000 张验证
# 提示：train_set, val_set = random_split(train_full, [50000, 10000])
train_set,val_set=random_split(train_full,[50000,10000])


# ---------- TODO 3：三个 DataLoader ----------
# train_loader: train_set, batch_size=64,   shuffle=True
# val_loader  : val_set,   batch_size=1000, shuffle=False
# test_loader : test_set,  batch_size=1000, shuffle=False
train_loader=DataLoader(train_set,batch_size=64,shuffle=True)
val_loader=DataLoader(val_set,batch_size=1000,shuffle=False)
test_loader=DataLoader(test_set,batch_size=1000,shuffle=False)

# ---------- 模型（昨天你写的，直接用，不用改）----------
class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(784, 256)
        self.fc2 = nn.Linear(256, 128)
        self.fc3 = nn.Linear(128, 10)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = x.flatten(1)
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        return self.fc3(x)


model = MLP()
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
loss_fn = nn.CrossEntropyLoss()

# ---------- TODO 4：带验证的训练循环 ----------
# 最多跑 15 个 epoch
# 每个 epoch 做两件事：
#   a) 训练一遍：model.train()，遍历 train_loader，四步照旧
#   b) 在 val_loader 上算 val_loss 和 val_acc：model.eval() + torch.no_grad()
# 打印：epoch / train_loss / val_loss / val_acc
#
# val_loss 的算法：把每个 batch 的 loss.item() 乘以这个 batch 的样本数，
#                  全部加起来之后再除以 len(val_set)
best_val_loss=float("inf")
patience=0
epochs=15
for epoch in range(epochs):
    model.train()
    for x,y in train_loader:
        loss=loss_fn(model(x),y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        correct=0
        val_loss=0.0
        for x,y in val_loader:
            out=model(x)
            val_loss+=loss_fn(out,y).item()*len(y)
            correct+=(out.argmax(1)==y).sum().item()
    val_loss=val_loss/len(val_set)
    val_acc=correct/len(val_set)
    print(f"epoch {epoch+1}  val_loss={val_loss:.4f}  val_acc={val_acc*100:.2f}%")


# ---------- TODO 5：早停 ----------
# 规则：
#   - 记 best_val_loss、patience 两个变量（一开始 best_val_loss = 很大，patience = 0）
#   - 如果这轮的 val_loss 比 best_val_loss 小：
#         更新 best_val_loss，patience 归零，并把当前权存下来
#         torch.save(model.state_dict(), "best_fashion.pt")
#   - 否则 patience += 1；当 patience 到 3 时：
#         打印 "early stop at epoch X"，然后 break
#
# 注意：必须用 torch.save 存文件，不要写 best = model.state_dict()
#       （那样拿到的是引用，后面的训练会把"最好"的权重覆盖掉）
    if val_loss<best_val_loss:
        best_val_loss=val_loss
        patience=0
        torch.save(model.state_dict(), "best_fashion.pt")
    else:
        patience+=1
        if patience>=3:
            print(f"early stop at epoch {epoch+1}")
            break

# ---------- TODO 6：用最好的模型测一次 ----------
# model.load_state_dict(torch.load("best_fashion.pt"))
# 在 test_loader 上算准确率，打印 "final test acc = xx.xx%"
# 测试集只在最后用这一次
model.load_state_dict(torch.load("best_fashion.pt"))
model.eval()
with torch.no_grad():
    correct=0
    for x,y in test_loader:
        out=model(x)
        correct+=(out.argmax(1)==y).sum().item()
    final_test_acc=correct/len(test_set)
    print(f"final test acc={final_test_acc*100:.2f}%")

# ============================================================
#  卡住了再看下面的提示，一次只看一条
#
#  提示 A（TODO 2 之后）：
#     len(train_full) 是 60000；random_split 会随机打乱再切
#
#  提示 B（TODO 4 验证部分）：
#     correct = 0
#     for x, y in val_loader:
#         out = model(x)
#         val_loss += loss_fn(out, y).item() * len(y)
#         correct += (out.argmax(1) == y).sum().item()
#     val_acc = correct / len(val_set)
#
#  提示 C（TODO 5）：
#     if val_loss < best_val_loss:
#         ...
#     else:
#         patience += 1
#         if patience >= 3: break
# ============================================================
