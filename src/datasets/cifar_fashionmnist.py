"""
负责：
下载 / 读取 CIFAR-10、FashionMNIST
定义 transform
返回 train/val/test dataset
"""
import os
import torch
from torchvision import datasets, transforms
from torch.utils.data import Subset

# ================= 数据预处理 =================
def get_cifar10_transforms():
    train_transform = transforms.Compose(
        [
            transforms.RandomCrop(32, padding=4),  # 先填充4像素，再随机裁剪回32×32，增加平移不变性
            transforms.RandomHorizontalFlip(),  # 随机水平翻转，增加数据多样性
            transforms.ToTensor(),  # 转为张量，像素值从[0,255]归一化到[0,1]
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),  # Normalize(mean, std) 标准化到均值0、标准差1，加速训练收敛
        ]
    )
    test_transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
        ]
    )
    return train_transform, test_transform

def get_fashionmnist_transforms():
    """
    FashionMNIST 原始图像是 1×28×28 的灰度图，
    但当前项目中的 SimpleCNN 默认输入是 3×32×32。
    所以这里需要先把 FashionMNIST：
    1. resize 到 32×32
    2. 从单通道灰度图转成 3 通道图像
    这样就能直接复用当前模型结构，不用额外改模型。
    """
    train_transform = transforms.Compose(
        [
            transforms.Resize((32, 32)),  # 把原始 28×28 图像缩放到 32×32，和 CIFAR-10 输入尺寸一致
            transforms.RandomCrop(32, padding=4),  # 先填充4像素，再随机裁剪回32×32，增加平移不变性
            transforms.RandomHorizontalFlip(),  # 随机水平翻转，增加数据多样性（服饰图像可适度使用）
            transforms.RandomRotation(10),  # 随机旋转 ±10 度，增强模型对轻微旋转的鲁棒性
            transforms.Grayscale(num_output_channels=3),  # 把单通道灰度图复制成 3 通道，适配当前 CNN 输入
            transforms.ToTensor(),  # 转为张量，像素值从[0,255]归一化到[0,1]
            transforms.Normalize((0.2860, 0.2860, 0.2860), (0.3530, 0.3530, 0.3530)),  # 使用 FashionMNIST 常用均值和标准差做标准化；因为复制成3通道，所以3个通道相同
        ]
    )
    test_transform = transforms.Compose(
        [
            transforms.Resize((32, 32)),  # 测试集同样调整到 32×32
            transforms.Grayscale(num_output_channels=3),  # 测试集同样转成 3 通道
            transforms.ToTensor(),
            transforms.Normalize((0.2860, 0.2860, 0.2860), (0.3530, 0.3530, 0.3530)),
        ]
    )
    return train_transform, test_transform

def split_indices(n, val_ratio=0.1, seed=42):
    """
    将样本索引随机划分为 train / val
    """
    g = torch.Generator().manual_seed(seed) # 创建随机数生成器
    indices = torch.randperm(n, generator=g).tolist() # torch.randperm(n)表示生成一个 0 ~ n-1 的随机排列。
    train_size = int(n * (1 - val_ratio)) # 设置训练集的大小
    train_indices = indices[:train_size] # 然后根据索引indices切分
    val_indices = indices[train_size:]
    return train_indices, val_indices

def load_cifar10(root="/root/autodl-tmp/test/src/data", val_ratio=0.1, seed=42,
                 train_transform=None, test_transform=None):
    """
    加载 CIFAR-10，并从训练集中分出验证集
    Returns:
        train_set, val_set, test_set
    """
    if train_transform is None or test_transform is None:
        train_transform, test_transform = get_cifar10_transforms()
    # 先下载一次基础数据，用于切分索引
    base_train = datasets.CIFAR10(
        root=root,
        train=True,
        download=True,
        transform=None
    )
    test_set = datasets.CIFAR10(
        root=root,
        train=False,
        download=True,
        transform=test_transform
    )
    train_indices, val_indices = split_indices(len(base_train), val_ratio=val_ratio, seed=seed)
    # 分别构造训练集和验证集，使用不同 transform
    train_base = datasets.CIFAR10(
        root=root,
        train=True,
        download=False,
        transform=train_transform
    )
    val_base = datasets.CIFAR10(
        root=root,
        train=True,
        download=False,
        transform=test_transform
    )
    train_set = Subset(train_base, train_indices)
    val_set = Subset(val_base, val_indices)
    return train_set, val_set, test_set

def load_fashionmnist(root="/root/autodl-tmp/test/src/data", val_ratio=0.1, seed=42,
                      train_transform=None, test_transform=None):
    """
    加载 FashionMNIST，并从训练集中分出验证集
    Returns:
        train_set, val_set, test_set
    """
    if train_transform is None or test_transform is None:
        train_transform, test_transform = get_fashionmnist_transforms()
    # 先下载一次基础数据，用于切分索引
    base_train = datasets.FashionMNIST(
        root=root,
        train=True,
        download=True,
        transform=None
    )
    test_set = datasets.FashionMNIST(
        root=root,
        train=False,
        download=True,
        transform=test_transform
    )
    train_indices, val_indices = split_indices(len(base_train), val_ratio=val_ratio, seed=seed)
    # 分别构造训练集和验证集，使用不同 transform
    train_base = datasets.FashionMNIST(
        root=root,
        train=True,
        download=False,
        transform=train_transform
    )
    val_base = datasets.FashionMNIST(
        root=root,
        train=True,
        download=False,
        transform=test_transform
    )
    train_set = Subset(train_base, train_indices)
    val_set = Subset(val_base, val_indices)
    return train_set, val_set, test_set

# def load_all_datasets(root="/root/autodl-tmp/test/src/data", val_ratio=0.1, seed=42):
    """
    加载所有数据集
    Returns:
        cifar_train, cifar_val, cifar_test, fashionmnist_train, fashionmnist_val, fashionmnist_test
    """
    cifar_train, cifar_val, cifar_test = load_cifar10(
        root=os.path.join(root, "cifar-10-batches-py"), val_ratio=val_ratio, seed=seed
    )
    fashionmnist_train, fashionmnist_val, fashionmnist_test = load_fashionmnist(
        root=os.path.join(root, "fashionmnist"), val_ratio=val_ratio, seed=seed
    )
    return cifar_train, cifar_val, cifar_test, fashionmnist_train, fashionmnist_val, fashionmnist_test