# 简单介绍

src为“基于轻量级联邦持续学习的算法”项目代码

FedAvg-pytorch为传统联邦学习算法FedAvg的复现代码

onlineFCL为面向在线持续学习的算法复现代码

本文实验的参数为
{
  "dataset": "cifar10/FashionMNIST",
  "num_clients": 3,
  "num_rounds": 150,
  "local_epochs": 5,
  "train_batch_size": 32,
  "test_batch_size": 32,
  "lr": 0.001,
  "weight_decay": 0.0,
  "seed": 42,
  "device": "cuda:0",
  "use_replay": true,
  "replay_fraction": 0.2,
  "lambda_l1": 0.0001,
  "lambda_mask": 0.0001,
  "task_classes": [
    [0,1,2],[3,4,5],[6,7,8,9]
  ]
}

对比实验的参数为
  --dataset_name cifar10/FashionMNIST
  --n_clients 3
  --n_tasks 3/5
  --optimizer adam
  --batch_size 32
  --lr 0.001
  --local_epochs 5
  --max_iters_per_task 100
  --n_runs 1
