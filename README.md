# MNIST 实验

我的第一个深度学习实验：识别手写数字（0~9）。

## 结果

| 配置 | 测试准确率 | 说明 |
|---|---|---|
| 随机猜 | 10.0% | 10 个类别乱猜 |
| 基线 MLP（6 万张，3 轮） | 待填 | Linear(784,128) + ReLU + Linear(128,10) |
| 只用 1000 张图，20 轮 | 待填 | 过拟合实验 |

## 我发现了什么

- 待填（比如：数据量比模型结构更重要）

## 怎么跑

```
pip install torch torchvision -i https://pypi.tuna.tsinghua.edu.cn/simple
python train.py
```
