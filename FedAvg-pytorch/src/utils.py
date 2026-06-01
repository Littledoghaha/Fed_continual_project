#!/usr/bin/env python
# -*- coding: utf-8 -*-
# Python version: 3.6

import copy
import torch
from torchvision import datasets, transforms

from sampling import mnist_iid, mnist_noniid, mnist_noniid_unequal
from sampling import cifar_iid, cifar_noniid

from sampling import build_task_class_groups
from sampling import iid_by_class_groups
from sampling import get_task_indices_by_class_groups
from sampling import print_task_user_distribution


def get_dataset(args):
    """
    Returns train and test datasets and user groups.

    如果 args.task_split != 'none':
        返回:
            train_dataset,
            test_dataset,
            task_user_groups,
            test_task_indices,
            class_groups

    否则保持原来的普通联邦学习划分:
        返回:
            train_dataset,
            test_dataset,
            user_groups
    """

    # =========================
    # 1. 加载数据集
    # =========================

    if args.dataset == 'cifar':
        data_dir = '../data/cifar/'

        apply_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5),
                                 (0.5, 0.5, 0.5))
        ])

        train_dataset = datasets.CIFAR10(
            data_dir,
            train=True,
            download=True,
            transform=apply_transform
        )

        test_dataset = datasets.CIFAR10(
            data_dir,
            train=False,
            download=True,
            transform=apply_transform
        )

    elif args.dataset == 'fmnist':
        data_dir = '../data/fmnist/'

        apply_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.2860,), (0.3530,))
        ])

        train_dataset = datasets.FashionMNIST(
            data_dir,
            train=True,
            download=True,
            transform=apply_transform
        )

        test_dataset = datasets.FashionMNIST(
            data_dir,
            train=False,
            download=True,
            transform=apply_transform
        )

    elif args.dataset == 'mnist':
        data_dir = '../data/mnist/'

        apply_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))
        ])

        train_dataset = datasets.MNIST(
            data_dir,
            train=True,
            download=True,
            transform=apply_transform
        )

        test_dataset = datasets.MNIST(
            data_dir,
            train=False,
            download=True,
            transform=apply_transform
        )

    else:
        raise ValueError(f"Unsupported dataset: {args.dataset}")

    # =========================
    # 2. 连续任务 IID 划分
    # =========================
    # 如果设置了 --task_split 3,3,4 或 --task_split 2,2,2,2,2
    # 就进入这个逻辑。

    if hasattr(args, 'task_split') and args.task_split != 'none':
        class_groups = build_task_class_groups(
            task_split=args.task_split,
            num_classes=args.num_classes
        )

        task_user_groups = iid_by_class_groups(
            dataset=train_dataset,
            num_users=args.num_users,
            class_groups=class_groups,
            seed=args.seed
        )

        test_task_indices = get_task_indices_by_class_groups(
            dataset=test_dataset,
            class_groups=class_groups
        )

        print_task_user_distribution(
            dataset=train_dataset,
            task_user_groups=task_user_groups,
            class_groups=class_groups
        )

        return train_dataset, test_dataset, task_user_groups, test_task_indices, class_groups

    # =========================
    # 3. 原始普通划分逻辑
    # =========================

    if args.dataset == 'cifar':
        if args.iid:
            user_groups = cifar_iid(train_dataset, args.num_users)
        else:
            if args.unequal:
                raise NotImplementedError()
            else:
                user_groups = cifar_noniid(train_dataset, args.num_users)

    elif args.dataset in ['mnist', 'fmnist']:
        if args.iid:
            user_groups = mnist_iid(train_dataset, args.num_users)
        else:
            if args.unequal:
                user_groups = mnist_noniid_unequal(
                    train_dataset,
                    args.num_users
                )
            else:
                user_groups = mnist_noniid(
                    train_dataset,
                    args.num_users
                )

    return train_dataset, test_dataset, user_groups


def average_weights(w):
    """
    Returns the average of the weights.
    """
    w_avg = copy.deepcopy(w[0])
    for key in w_avg.keys():
        for i in range(1, len(w)):
            w_avg[key] += w[i][key]
        w_avg[key] = torch.div(w_avg[key], len(w))
    return w_avg


def exp_details(args):
    print('\nExperimental details:')
    print(f'    Model     : {args.model}')
    print(f'    Optimizer : {args.optimizer}')
    print(f'    Learning  : {args.lr}')
    print(f'    Global Rounds per Task : {args.epochs}\n')

    print('    Federated parameters:')

    if hasattr(args, 'task_split') and args.task_split != 'none':
        print(f'    Continual Task Split : {args.task_split}')
        print('    IID within each task')
    else:
        if args.iid:
            print('    IID')
        else:
            print('    Non-IID')

    print(f'    Number of users    : {args.num_users}')
    print(f'    Fraction of users  : {args.frac}')
    print(f'    Local Batch size   : {args.local_bs}')
    print(f'    Local Epochs       : {args.local_ep}\n')
    return