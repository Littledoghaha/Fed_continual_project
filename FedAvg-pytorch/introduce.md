# Federated-Learning-PyTorch 项目介绍

## 项目概述

这是一个基于PyTorch实现的联邦学习（Federated Learning）项目，实现了经典的联邦学习论文：[Communication-Efficient Learning of Deep Networks from Decentralized Data](https://arxiv.org/abs/1602.05629)。

项目支持在MNIST、Fashion MNIST和CIFAR10数据集上进行实验，包括IID（独立同分布）和non-IID（非独立同分布）数据分布。实验使用简单的MLP和CNN模型来展示联邦学习范式的有效性。

## 环境要求

- Python 3
- PyTorch
- Torchvision

## 安装依赖

首先，确保你有Python 3环境。然后安装所需的包：

```bash
pip install -r requirments.txt
```

这个命令会安装以下包：
- torch：PyTorch深度学习框架
- torchvision：PyTorch的计算机视觉库
- numpy<2：数值计算库（版本小于2）
- matplotlib：绘图库
- tensorboardX：TensorBoard的可视化工具

## 数据准备

数据会自动从torchvision下载。如果你想使用自己的数据集，请将其放在`data/`目录下，并编写相应的PyTorch Dataset包装器。

## 运行实验

项目包含两种实验类型：baseline实验（传统集中式训练）和federated实验（联邦学习训练）。

### Baseline实验（传统训练）

Baseline实验在传统方式下训练单个模型。

**在CPU上运行MNIST数据集的MLP模型，训练10个epoch：**
```bash
python src/baseline_main.py --model=mlp --dataset=mnist --epochs=10
```

**在GPU上运行（假设gpu:0可用）：**
```bash
python src/baseline_main.py --model=mlp --dataset=cifar --gpu=0 --epochs=10
```

### Federated实验（联邦学习）

Federated实验使用多个本地模型训练全局模型。

**在CIFAR数据集上运行CNN模型，IID数据分布：**
```bash
python src/federated_main.py --model=cnn --dataset=cifar --gpu=0 --iid=1 --epochs=10
```

**在non-IID数据分布下运行相同实验：**
```bash
python src/federated_main.py --model=cnn --dataset=cifar --gpu=0 --iid=0 --epochs=10
```

## 参数说明

### 通用参数
- `--dataset`：数据集选择。默认'mnist'。选项：'mnist', 'fmnist', 'cifar'
- `--model`：模型选择。默认'mlp'。选项：'mlp', 'cnn'
- `--gpu`：GPU设备ID。默认None（使用CPU）。可以设置为特定GPU ID，如0
- `--epochs`：训练轮数（对于federated是全局轮数）
- `--lr`：学习率。默认0.01
- `--verbose`：详细日志输出。默认激活，设为0关闭
- `--seed`：随机种子。默认1

### Federated专用参数
- `--iid`：数据分布。默认1（IID）。设为0为non-IID
- `--num_users`：用户数量。默认100
- `--frac`：用于federated更新的用户比例。默认0.1
- `--local_ep`：每个用户的本地训练epoch数。默认10
- `--local_bs`：每个用户的本地batch大小。默认10
- `--unequal`：在non-IID设置中，数据分割方式。默认0（等分）。设为1为不等分

## 实验结果示例

### Baseline实验结果（MNIST，10个epoch）
| 模型 | 测试准确率 |
|------|------------|
| MLP  | 92.71%    |
| CNN  | 98.42%    |

### Federated实验结果（MNIST，10个全局epoch）
| 模型 | IID准确率 | Non-IID准确率 |
|------|-----------|---------------|
| MLP  | 88.38%   | 73.49%       |
| CNN  | 97.28%   | 75.94%       |

## 注意事项

- 确保PyTorch版本与你的CUDA版本兼容（如果使用GPU）
- 对于大型数据集如CIFAR，建议使用GPU加速
- 可以根据需要调整参数来模拟不同的实验条件