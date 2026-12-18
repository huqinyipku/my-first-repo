# ============================================================
#  Day 4：卷积神经网络（CNN）
#
#  昨天：MLP 在 FashionMNIST 上，验证集最好 89.31%，测试 88.42%
#  今天：把模型换成 CNN，数据、训练流程、早停全部照旧
#
#  要填的只有两处：
#    ①  fc1 的输入维度（???）
#    ②  forward 里的数据流（现在写的是 raise NotImplementedError）
#
#  验收：final test acc > 90%（昨天是 88.42%）
#  跑法：python day4_cnn.py
# ============================================================

import torch
from torch import nn
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

torch.manual_seed(0)
tf = transforms.ToTensor()

train_full = datasets.FashionMNIST("./data", train=True,  download=True, transform=tf)
test_set   = datasets.FashionMNIST("./data", train=False, download=True, transform=tf)
train_set, val_set = random_split(train_full, [50000, 10000])

train_loader = DataLoader(train_set, batch_size=64,   shuffle=True)
val_loader   = DataLoader(val_set,   batch_size=1000, shuffle=False)
test_loader  = DataLoader(test_set,  batch_size=1000, shuffle=False)


class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        # 参数：(输入通道数, 输出通道数, 卷积核大小, padding)
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, padding=1)    # 1 通道 -> 16 通道
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)   # 16 -> 32
        self.pool = nn.MaxPool2d(2)                                # 宽高减半
        self.fc1 = nn.Linear(32*49, 64)                              # TODO ①：??? 填数字
        self.fc2 = nn.Linear(64, 10)
        self.relu = nn.ReLU()
        self.flat = nn.Flatten()

    def forward(self, x):
        x=self.pool(self.relu(self.conv1(x)))
        x=self.pool(self.relu(self.conv2(x)))
        x=self.flat(x)
        x=self.relu(self.fc1(x))
        return self.fc2(x)


model = CNN()
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
loss_fn = nn.CrossEntropyLoss()

# ================== 以下是昨天写好的，不用改 ==================

best_val_loss = float("inf")
patience = 0
epochs = 15

for epoch in range(epochs):
    model.train()
    for x, y in train_loader:
        loss = loss_fn(model(x), y)
        opt.zero_grad()
        loss.backward()
        opt.step()

    model.eval()
    with torch.no_grad():
        correct = 0
        val_loss = 0.0
        for x, y in val_loader:
            out = model(x)
            val_loss += loss_fn(out, y).item() * len(y)
            correct += (out.argmax(1) == y).sum().item()
    val_loss = val_loss / len(val_set)
    val_acc = correct / len(val_set)
    print(f"epoch {epoch+1}  val_loss={val_loss:.4f}  val_acc={val_acc*100:.2f}%")

    if val_loss < best_val_loss:
        best_val_loss = val_loss
        patience = 0
        torch.save(model.state_dict(), "best_cnn.pt")
    else:
        patience += 1
        if patience >= 3:
            print(f"early stop at epoch {epoch+1}")
            break

model.load_state_dict(torch.load("best_cnn.pt"))
model.eval()
with torch.no_grad():
    correct = 0
    for x, y in test_loader:
        out = model(x)
        correct += (out.argmax(1) == y).sum().item()
    final_test_acc = correct / len(test_set)
    print(f"final test acc = {final_test_acc*100:.2f}%")


# ============================================================
#  提示（卡住再看，一次只看一条）
#
#  提示 1：形状怎么流（自己推一遍）
#     x            (B, 1, 28, 28)
#     conv1(x)     (B, 16, 28, 28)   padding=1 所以宽高不变
#     pool(...)    (B, 16, 14, 14)   除以 2
#     conv2(...)   (B, 32, 14, 14)   通道 16 -> 32，宽高不变
#     pool(...)    (B, 32, 7, 7)     再除以 2
#     flat(x)      (B, 32*7*7)       = (B, 1568)
#
#  提示 2：forward 一共 5 行
#     x = self.pool(self.relu(self.conv1(x)))
#     x = self.pool(self.relu(self.conv2(x)))
#     x = self.flat(x)
#     x = self.relu(self.fc1(x))
#     return self.fc2(x)
#
#  提示 3：
#     fc1 的输入 = flat 之后的数字 = 32 * 7 * 7 = 1568
# ============================================================
