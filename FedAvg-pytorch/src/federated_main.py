#!/usr/bin/env python
# -*- coding: utf-8 -*-
# Python version: 3.6

import os
import copy
import time
import pickle
import numpy as np
from tqdm import tqdm

import torch
from torch.utils.data import Subset
from tensorboardX import SummaryWriter

from options import args_parser
from update import LocalUpdate, test_inference
from models import MLP, CNNMnist, CNNFashion_Mnist, CNNCifar
from utils import get_dataset, average_weights, exp_details


def build_model(args, train_dataset):
    """
    根据参数构建模型。
    """
    if args.model == 'cnn':
        if args.dataset == 'mnist':
            global_model = CNNMnist(args=args)
        elif args.dataset == 'fmnist':
            global_model = CNNFashion_Mnist(args=args)
        elif args.dataset == 'cifar':
            global_model = CNNCifar(args=args)
        else:
            raise ValueError(f"Unsupported dataset for CNN: {args.dataset}")

    elif args.model == 'mlp':
        img_size = train_dataset[0][0].shape
        len_in = 1
        for x in img_size:
            len_in *= x

        global_model = MLP(
            dim_in=len_in,
            dim_hidden=64,
            dim_out=args.num_classes
        )

    else:
        raise ValueError(f"Error: unrecognized model {args.model}")

    return global_model


def train_one_federated_stage(args, global_model, train_dataset, user_groups,
                              logger, device, start_round=0, stage_name=''):
    """
    训练一个阶段。

    对普通 FedAvg：
        一个阶段就是完整训练。

    对连续任务：
        一个阶段就是一个 Task，例如 Task 0 / Task 1 / Task 2。
    """
    train_loss = []
    train_accuracy = []
    print_every = 2

    for epoch in tqdm(range(args.epochs)):
        local_weights, local_losses = [], []

        print(f'\n | {stage_name} Global Training Round : {epoch + 1} |\n')

        global_model.train()

        m = max(int(args.frac * args.num_users), 1)
        idxs_users = np.random.choice(
            range(args.num_users),
            m,
            replace=False
        )

        for idx in idxs_users:
            local_model = LocalUpdate(
                args=args,
                dataset=train_dataset,
                idxs=user_groups[idx],
                logger=logger
            )

            w, loss = local_model.update_weights(
                model=copy.deepcopy(global_model),
                global_round=start_round + epoch
            )

            local_weights.append(copy.deepcopy(w))
            local_losses.append(copy.deepcopy(loss))

        # 聚合客户端权重
        global_weights = average_weights(local_weights)

        # 更新全局模型
        global_model.load_state_dict(global_weights)

        loss_avg = sum(local_losses) / len(local_losses)
        train_loss.append(loss_avg)

        # 计算当前阶段所有客户端平均训练准确率
        list_acc, list_loss = [], []
        global_model.eval()

        for c in range(args.num_users):
            local_model = LocalUpdate(
                args=args,
                dataset=train_dataset,
                idxs=user_groups[c],
                logger=logger
            )

            acc, loss = local_model.inference(model=global_model)
            list_acc.append(acc)
            list_loss.append(loss)

        train_accuracy.append(sum(list_acc) / len(list_acc))

        if (epoch + 1) % print_every == 0:
            print(f' \nAvg Training Stats after {epoch + 1} global rounds:')
            print(f'Training Loss : {np.mean(np.array(train_loss))}')
            print('Train Accuracy: {:.2f}% \n'.format(
                100 * train_accuracy[-1]
            ))

    return global_model, train_loss, train_accuracy


if __name__ == '__main__':
    start_time = time.time()

    # define paths
    path_project = os.path.abspath('..')

    os.makedirs('../logs', exist_ok=True)
    os.makedirs('../save/objects', exist_ok=True)

    logger = SummaryWriter('../logs')

    args = args_parser()
    exp_details(args)

    # 设置随机种子
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)

    # 设置设备
    if args.gpu is not None:
        torch.cuda.set_device(int(args.gpu))

    device = 'cuda' if args.gpu is not None and torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")

    # load dataset and user groups
    dataset_result = get_dataset(args)

    # 如果是连续任务，get_dataset 返回 5 个值
    if len(dataset_result) == 5:
        train_dataset, test_dataset, task_user_groups, test_task_indices, class_groups = dataset_result
        continual_learning = True
    else:
        train_dataset, test_dataset, user_groups = dataset_result
        continual_learning = False

    # BUILD MODEL
    global_model = build_model(args, train_dataset)

    # Set the model to train and send it to device.
    global_model.to(device)
    global_model.train()
    print(global_model)

    # ==========================================================
    # 连续任务训练逻辑
    # ==========================================================
    if continual_learning:
        all_train_loss = []
        all_train_accuracy = []

        task_test_acc_list = []
        task_test_loss_list = []

        total_round_offset = 0

        for task_id, classes in enumerate(class_groups):
            print("\n" + "=" * 80)
            print(f"Start Continual Task {task_id + 1}/{len(class_groups)}")
            print(f"Classes in this task: {classes}")
            print("=" * 80)

            # 当前任务的用户划分
            user_groups = task_user_groups[task_id]

            # 当前任务对应的测试集
            task_test_dataset = Subset(
                test_dataset,
                list(test_task_indices[task_id])
            )

            stage_name = f"Task {task_id + 1}/{len(class_groups)}"

            global_model, train_loss, train_accuracy = train_one_federated_stage(
                args=args,
                global_model=global_model,
                train_dataset=train_dataset,
                user_groups=user_groups,
                logger=logger,
                device=device,
                start_round=total_round_offset,
                stage_name=stage_name
            )

            total_round_offset += args.epochs

            all_train_loss.append(train_loss)
            all_train_accuracy.append(train_accuracy)

            # 当前任务训练完成后，在当前任务测试集上测试
            task_test_acc, task_test_loss = test_inference(
                args,
                global_model,
                task_test_dataset
            )

            task_test_acc_list.append(task_test_acc)
            task_test_loss_list.append(task_test_loss)

            print(f'\n Results after Task {task_id + 1}:')
            print("|---- Current Task Train Accuracy: {:.2f}%".format(
                100 * train_accuracy[-1]
            ))
            print("|---- Current Task Test Accuracy: {:.2f}%".format(
                100 * task_test_acc
            ))

            # 可选：每个任务结束后，测试所有已经见过的任务
            print("\nEvaluation on seen tasks:")
            for seen_task_id in range(task_id + 1):
                seen_test_dataset = Subset(
                    test_dataset,
                    list(test_task_indices[seen_task_id])
                )

                seen_acc, seen_loss = test_inference(
                    args,
                    global_model,
                    seen_test_dataset
                )

                print("  Seen Task {} classes {} | Test Acc: {:.2f}%".format(
                    seen_task_id + 1,
                    class_groups[seen_task_id],
                    100 * seen_acc
                ))

        # 保存连续任务结果
        safe_task_split = args.task_split.replace(',', '-')

        file_name = '../save/objects/{}_{}_continual_{}_T[{}]_C[{}]_iid[{}]_E[{}]_B[{}].pkl'.format(
            args.dataset,
            args.model,
            args.epochs,
            safe_task_split,
            args.frac,
            args.iid,
            args.local_ep,
            args.local_bs
        )

        with open(file_name, 'wb') as f:
            pickle.dump(
                [
                    all_train_loss,
                    all_train_accuracy,
                    task_test_acc_list,
                    task_test_loss_list,
                    class_groups
                ],
                f
            )

        print("\n" + "=" * 80)
        print("Continual Learning Finished")
        print("=" * 80)

        for task_id, acc in enumerate(task_test_acc_list):
            print("Task {} classes {} | Final Test Acc after its training: {:.2f}%".format(
                task_id + 1,
                class_groups[task_id],
                100 * acc
            ))

    # ==========================================================
    # 普通单任务 FedAvg 训练逻辑
    # ==========================================================
    else:
        global_model, train_loss, train_accuracy = train_one_federated_stage(
            args=args,
            global_model=global_model,
            train_dataset=train_dataset,
            user_groups=user_groups,
            logger=logger,
            device=device,
            start_round=0,
            stage_name='Single Task'
        )

        # Test inference after completion of training
        test_acc, test_loss = test_inference(
            args,
            global_model,
            test_dataset
        )

        print(f' \n Results after {args.epochs} global rounds of training:')
        print("|---- Avg Train Accuracy: {:.2f}%".format(
            100 * train_accuracy[-1]
        ))
        print("|---- Test Accuracy: {:.2f}%".format(
            100 * test_acc
        ))

        # Saving the objects train_loss and train_accuracy:
        file_name = '../save/objects/{}_{}_{}_C[{}]_iid[{}]_E[{}]_B[{}].pkl'.format(
            args.dataset,
            args.model,
            args.epochs,
            args.frac,
            args.iid,
            args.local_ep,
            args.local_bs
        )

        with open(file_name, 'wb') as f:
            pickle.dump([train_loss, train_accuracy], f)

    print('\n Total Run Time: {0:0.4f}'.format(time.time() - start_time))

    # # PLOTTING (optional)
    # import matplotlib
    # import matplotlib.pyplot as plt
    # matplotlib.use('Agg')

    # # Plot Loss curve
    # plt.figure()
    # plt.title('Training Loss vs Communication rounds')
    # plt.plot(range(len(train_loss)), train_loss, color='r')
    # plt.ylabel('Training loss')
    # plt.xlabel('Communication Rounds')
    # plt.savefig('../save/fed_{}_{}_{}_C[{}]_iid[{}]_E[{}]_B[{}]_loss.png'.
    #             format(args.dataset, args.model, args.epochs, args.frac,
    #                    args.iid, args.local_ep, args.local_bs))
    
    # # Plot Average Accuracy vs Communication rounds
    # plt.figure()
    # plt.title('Average Accuracy vs Communication rounds')
    # plt.plot(range(len(train_accuracy)), train_accuracy, color='k')
    # plt.ylabel('Average Accuracy')
    # plt.xlabel('Communication Rounds')
    # plt.savefig('../save/fed_{}_{}_{}_C[{}]_iid[{}]_E[{}]_B[{}]_acc.png'.
    #             format(args.dataset, args.model, args.epochs, args.frac,
    #                    args.iid, args.local_ep, args.local_bs))
