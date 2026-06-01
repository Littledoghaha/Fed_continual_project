#!/usr/bin/env python
# -*- coding: utf-8 -*-
# Python version: 3.6


import numpy as np
from torchvision import datasets, transforms


def mnist_iid(dataset, num_users):
    """
    Sample I.I.D. client data from MNIST dataset
    :param dataset:
    :param num_users:
    :return: dict of image index
    """
    num_items = int(len(dataset)/num_users)
    dict_users, all_idxs = {}, [i for i in range(len(dataset))]
    for i in range(num_users):
        dict_users[i] = set(np.random.choice(all_idxs, num_items,
                                             replace=False))
        all_idxs = list(set(all_idxs) - dict_users[i])
    return dict_users


def mnist_noniid(dataset, num_users):
    """
    Sample non-I.I.D client data from MNIST dataset
    :param dataset:
    :param num_users:
    :return:
    """
    # 60,000 training imgs -->  200 imgs/shard X 300 shards
    num_shards, num_imgs = 200, 300
    idx_shard = [i for i in range(num_shards)]
    dict_users = {i: np.array([]) for i in range(num_users)}
    idxs = np.arange(num_shards*num_imgs)
    labels = dataset.train_labels.numpy()

    # sort labels
    idxs_labels = np.vstack((idxs, labels))
    idxs_labels = idxs_labels[:, idxs_labels[1, :].argsort()]
    idxs = idxs_labels[0, :]

    # divide and assign 2 shards/client
    for i in range(num_users):
        rand_set = set(np.random.choice(idx_shard, 2, replace=False))
        idx_shard = list(set(idx_shard) - rand_set)
        for rand in rand_set:
            dict_users[i] = np.concatenate(
                (dict_users[i], idxs[rand*num_imgs:(rand+1)*num_imgs]), axis=0)
    return dict_users


def mnist_noniid_unequal(dataset, num_users):
    """
    Sample non-I.I.D client data from MNIST dataset s.t clients
    have unequal amount of data
    :param dataset:
    :param num_users:
    :returns a dict of clients with each clients assigned certain
    number of training imgs
    """
    # 60,000 training imgs --> 50 imgs/shard X 1200 shards
    num_shards, num_imgs = 1200, 50
    idx_shard = [i for i in range(num_shards)]
    dict_users = {i: np.array([]) for i in range(num_users)}
    idxs = np.arange(num_shards*num_imgs)
    labels = dataset.train_labels.numpy()

    # sort labels
    idxs_labels = np.vstack((idxs, labels))
    idxs_labels = idxs_labels[:, idxs_labels[1, :].argsort()]
    idxs = idxs_labels[0, :]

    # Minimum and maximum shards assigned per client:
    min_shard = 1
    max_shard = 30

    # Divide the shards into random chunks for every client
    # s.t the sum of these chunks = num_shards
    random_shard_size = np.random.randint(min_shard, max_shard+1,
                                          size=num_users)
    random_shard_size = np.around(random_shard_size /
                                  sum(random_shard_size) * num_shards)
    random_shard_size = random_shard_size.astype(int)

    # Assign the shards randomly to each client
    if sum(random_shard_size) > num_shards:

        for i in range(num_users):
            # First assign each client 1 shard to ensure every client has
            # atleast one shard of data
            rand_set = set(np.random.choice(idx_shard, 1, replace=False))
            idx_shard = list(set(idx_shard) - rand_set)
            for rand in rand_set:
                dict_users[i] = np.concatenate(
                    (dict_users[i], idxs[rand*num_imgs:(rand+1)*num_imgs]),
                    axis=0)

        random_shard_size = random_shard_size-1

        # Next, randomly assign the remaining shards
        for i in range(num_users):
            if len(idx_shard) == 0:
                continue
            shard_size = random_shard_size[i]
            if shard_size > len(idx_shard):
                shard_size = len(idx_shard)
            rand_set = set(np.random.choice(idx_shard, shard_size,
                                            replace=False))
            idx_shard = list(set(idx_shard) - rand_set)
            for rand in rand_set:
                dict_users[i] = np.concatenate(
                    (dict_users[i], idxs[rand*num_imgs:(rand+1)*num_imgs]),
                    axis=0)
    else:

        for i in range(num_users):
            shard_size = random_shard_size[i]
            rand_set = set(np.random.choice(idx_shard, shard_size,
                                            replace=False))
            idx_shard = list(set(idx_shard) - rand_set)
            for rand in rand_set:
                dict_users[i] = np.concatenate(
                    (dict_users[i], idxs[rand*num_imgs:(rand+1)*num_imgs]),
                    axis=0)

        if len(idx_shard) > 0:
            # Add the leftover shards to the client with minimum images:
            shard_size = len(idx_shard)
            # Add the remaining shard to the client with lowest data
            k = min(dict_users, key=lambda x: len(dict_users.get(x)))
            rand_set = set(np.random.choice(idx_shard, shard_size,
                                            replace=False))
            idx_shard = list(set(idx_shard) - rand_set)
            for rand in rand_set:
                dict_users[k] = np.concatenate(
                    (dict_users[k], idxs[rand*num_imgs:(rand+1)*num_imgs]),
                    axis=0)

    return dict_users


def cifar_iid(dataset, num_users):
    """
    Sample I.I.D. client data from CIFAR10 dataset
    :param dataset:
    :param num_users:
    :return: dict of image index
    """
    num_items = int(len(dataset)/num_users)
    dict_users, all_idxs = {}, [i for i in range(len(dataset))]
    for i in range(num_users):
        dict_users[i] = set(np.random.choice(all_idxs, num_items,
                                             replace=False))
        all_idxs = list(set(all_idxs) - dict_users[i])
    return dict_users


def cifar_noniid(dataset, num_users):
    """
    Sample non-I.I.D client data from CIFAR10 dataset
    :param dataset:
    :param num_users:
    :return:
    """
    num_shards, num_imgs = 200, 250
    idx_shard = [i for i in range(num_shards)]
    dict_users = {i: np.array([]) for i in range(num_users)}
    idxs = np.arange(num_shards*num_imgs)
    # labels = dataset.train_labels.numpy()
    labels = np.array(dataset.train_labels)

    # sort labels
    idxs_labels = np.vstack((idxs, labels))
    idxs_labels = idxs_labels[:, idxs_labels[1, :].argsort()]
    idxs = idxs_labels[0, :]

    # divide and assign
    for i in range(num_users):
        rand_set = set(np.random.choice(idx_shard, 2, replace=False))
        idx_shard = list(set(idx_shard) - rand_set)
        for rand in rand_set:
            dict_users[i] = np.concatenate(
                (dict_users[i], idxs[rand*num_imgs:(rand+1)*num_imgs]), axis=0)
    return dict_users

def get_dataset_labels(dataset):
    """
    兼容 MNIST / FashionMNIST / CIFAR10 的标签读取方式。
    新版 torchvision 一般是 dataset.targets。
    老版可能是 dataset.train_labels。
    """
    if hasattr(dataset, 'targets'):
        labels = dataset.targets
    elif hasattr(dataset, 'train_labels'):
        labels = dataset.train_labels
    elif hasattr(dataset, 'labels'):
        labels = dataset.labels
    else:
        raise AttributeError(
            "Cannot find labels in dataset. Expected targets/train_labels/labels."
        )

    if hasattr(labels, 'numpy'):
        labels = labels.numpy()

    return np.array(labels)


def build_task_class_groups(task_split, num_classes=10):
    """
    根据 task_split 生成连续任务的类别划分。

    例如:
        task_split = '3,3,4'
        返回:
        [[0,1,2], [3,4,5], [6,7,8,9]]

        task_split = '2,2,2,2,2'
        返回:
        [[0,1], [2,3], [4,5], [6,7], [8,9]]
    """
    if isinstance(task_split, str):
        split_nums = [int(x) for x in task_split.split(',')]
    else:
        split_nums = task_split

    if sum(split_nums) != num_classes:
        raise ValueError(
            f"task_split 的类别总数必须等于 num_classes。"
            f"当前 task_split={task_split}, sum={sum(split_nums)}, "
            f"num_classes={num_classes}"
        )

    class_groups = []
    start = 0
    for n in split_nums:
        class_groups.append(list(range(start, start + n)))
        start += n

    return class_groups


def get_task_indices_by_class_groups(dataset, class_groups):
    """
    根据每个任务的类别，取出对应的数据索引。
    返回:
        task_indices: list
        task_indices[task_id] = 当前任务对应的所有样本 index
    """
    labels = get_dataset_labels(dataset)
    task_indices = []

    for classes in class_groups:
        idxs = np.where(np.isin(labels, classes))[0]
        task_indices.append(np.array(idxs, dtype=np.int64))

    return task_indices


def iid_by_class_groups(dataset, num_users, class_groups, seed=1):
    """
    连续任务场景下的 IID 划分。

    逻辑:
        1. 先按 class_groups 划分任务；
        2. 每个任务内部，每个类别的数据尽量平均分给所有客户端；
        3. 因此每个客户端在当前任务里都有相同类别集合；
        4. 属于 IID-ish / class-balanced IID。

    返回:
        task_user_groups:
            list，长度为任务数。
            task_user_groups[task_id][user_id] = 当前任务下该客户端的数据索引集合。

    例如:
        task_user_groups[0][0] 表示 task 0 中 client 0 的训练样本索引。
    """
    rng = np.random.RandomState(seed)
    labels = get_dataset_labels(dataset)

    task_user_groups = []

    for task_id, classes in enumerate(class_groups):
        dict_users = {i: [] for i in range(num_users)}

        for cls in classes:
            cls_idxs = np.where(labels == cls)[0]
            cls_idxs = np.array(cls_idxs, dtype=np.int64)

            rng.shuffle(cls_idxs)

            # 将当前类别的数据尽量平均分给所有客户端
            split_idxs = np.array_split(cls_idxs, num_users)

            for user_id in range(num_users):
                dict_users[user_id].extend(split_idxs[user_id].tolist())

        # 每个客户端内部再 shuffle 一下
        for user_id in range(num_users):
            user_idxs = np.array(dict_users[user_id], dtype=np.int64)
            rng.shuffle(user_idxs)
            dict_users[user_id] = set(user_idxs.tolist())

        task_user_groups.append(dict_users)

    return task_user_groups


def print_task_user_distribution(dataset, task_user_groups, class_groups):
    """
    打印每个任务、每个客户端的类别分布，用于检查是否正确。
    """
    labels = get_dataset_labels(dataset)

    for task_id, user_groups in enumerate(task_user_groups):
        print("=" * 60)
        print(f"Task {task_id}, classes = {class_groups[task_id]}")
        print("=" * 60)

        for user_id, idxs in user_groups.items():
            idxs = list(idxs)
            user_labels = labels[idxs]
            unique, counts = np.unique(user_labels, return_counts=True)

            print(f"Client {user_id}: total {len(idxs)}")
            for cls, cnt in zip(unique, counts):
                print(f"  class {cls}: {cnt}")
            print("-" * 30)
            

if __name__ == '__main__':
    dataset_train = datasets.MNIST('./data/mnist/', train=True, download=True,
                                   transform=transforms.Compose([
                                       transforms.ToTensor(),
                                       transforms.Normalize((0.1307,),
                                                            (0.3081,))
                                   ]))
    num = 100
    d = mnist_noniid(dataset_train, num)
