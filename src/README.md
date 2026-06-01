# 基于轻量级联邦持续学习的算法项目代码

**快速开始**

1. 创建虚拟环境并安装依赖：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

2. 准备数据：把数据放到 `data/`
3. 运行示例：

```powershell
python main.py --config config_cifar10.json
python experiments/centralized.py
python experiments/fedavg.py
```

4. 输出：结果和模型通常写到 `results_new/` 下的时间戳目录。

---

文件/模块速记（一行说明）

- `main.py`: 程序入口，读取 `--config` 并分发到对应实验流程。
- `logger.py`: 简单日志封装与保存策略。
- `requirements.txt`: 依赖包列表。
- `run_command.txt`: 常用运行命令备忘。
- `core/continual.py`: 持续学习训练流程实现。
- `core/fedavg.py`: FedAvg 联邦训练实现与聚合逻辑。
- `core/fed_continual.py`: 联邦+持续学习的训练流程。
- `core/model.py`: 模型定义（标准网络/工具函数）。
- `core/train_eval.py`: train/validate 的通用函数。
- `datasets/data_split.py`: 数据集划分（训练/验证/测试、客户端分配）。
- `datasets/data_loader.py`: 客户端/服务端的数据加载器封装。
- `datasets/cifar_fashionmnist.py`: CIFAR/FashionMNIST 特定预处理与加载。
- `datasets/cifar_svhn.py`: CIFAR/SVHN 加载器。之前是针对Svhn进行了处理，后因特殊原因放弃，代码保留。
- `datasets/client_dataloader.py`: 每个客户端的小批量加载器。
- `experiments/centralized.py`: 集中式训练实验脚本（单机）。
- `experiments/fedavg.py`: 联邦训练实验脚本（使用 `core/fedavg.py`）。
- `experiments/federated_continual.py`: 联邦持续学习对比实验脚本。
- `data/`: 原始/示例数据存放（注意 `.gitignore` 已忽略大文件如 `.mat`）。
- `results_original/`和 `results_new/`: 训练输出（模型、日志、曲线）。
