"""
联邦持续学习核心算法模块

主要思想：
1. 按任务顺序依次训练：Task1 -> Task2 -> Task3 -> ...
2. 每个任务阶段内部执行标准 FedAvg：
   - 服务器下发全局模型
   - 客户端本地训练
   - 服务器聚合
3. 第一个任务正常训练
4. 后续任务若开启 replay，则从所有旧任务中抽取一部分样本进行经验重放
5. 每轮聚合后评估当前已见过的所有任务
6. 遗忘指标采用“旧任务平均遗忘”
"""

import os
import json
import random
import torch
import numpy as np
from torch.utils.data import Subset, ConcatDataset
from core.fedavg import fedavg_round
from core.train_eval import evaluate
from datasets.client_dataloader import build_client_loaders
from utils.results_standard import save_history_json
from utils.results_continual import save_continual_history_csv, plot_continual_history


def run_federated_continual_learning(global_model, tasks, config, save_dir):
    """
    联邦持续学习主流程（核心算法，通用 task 数版本）
    """

    def set_seed(seed=42):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

    set_seed(config["seed"])
    device = torch.device(config["device"] if torch.cuda.is_available() else "cpu")
    global_model = global_model.to(device)

    use_replay = config.get("use_replay", True)
    replay_fraction = config.get("replay_fraction", 0.2)
    num_tasks = len(tasks)
    save_interval = config.get("save_interval", 10)

    # replay / no_replay 用于文件命名，方便区分
    mode_name = "replay" if use_replay else "no_replay"

    # =========================
    # checkpoint 只保存在一个目录下
    # resume=True 时，自动加载这个文件
    # =========================
    checkpoint_dir = os.path.join(save_dir, "checkpoint")
    os.makedirs(checkpoint_dir, exist_ok=True)
    checkpoint_path = os.path.join(checkpoint_dir, "checkpoint_latest.pth")
    start_task_idx = 0
    start_round_idx = 1

    history = {
        "phase": [],
        "round": [],
        "forgetting": [],
    }
    for task_idx in range(num_tasks):
        history[f"task{task_idx + 1}_val_acc"] = []
        history[f"task{task_idx + 1}_test_acc"] = []

    task_reference_acc = {}

    # =========================
    # 自动恢复
    # =========================
    if config.get("resume", False) and os.path.exists(checkpoint_path):
        print(f"\n[Resume] Found checkpoint: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location=device)

        global_model.load_state_dict(checkpoint["model_state_dict"])
        start_task_idx = checkpoint.get("task_idx", 0)
        start_round_idx = checkpoint.get("round_idx", 0) + 1
        history = checkpoint.get("history", history)
        task_reference_acc = checkpoint.get("task_reference_acc", task_reference_acc)

        print(f"[Resume] Resume from Task {start_task_idx + 1}, Round {start_round_idx}")
    else:
        print("\n[Start] No checkpoint found, training from scratch.")

    def append_history(task_phase_name, round_idx, eval_results, forgetting_value):
        history["phase"].append(task_phase_name)
        history["round"].append(round_idx)
        history["forgetting"].append(forgetting_value)

        for eval_task_idx in range(num_tasks):
            val_key = f"task{eval_task_idx + 1}_val_acc"
            test_key = f"task{eval_task_idx + 1}_test_acc"

            if eval_task_idx in eval_results:
                history[val_key].append(eval_results[eval_task_idx]["val_acc"])
                history[test_key].append(eval_results[eval_task_idx]["test_acc"])
            else:
                history[val_key].append(None)
                history[test_key].append(None)

    def evaluate_seen_tasks(model, tasks, seen_task_ids, device):
        results = {}
        for tid in seen_task_ids:
            _, val_acc = evaluate(model, tasks[tid]["val_loader"], device)
            _, test_acc = evaluate(model, tasks[tid]["test_loader"], device)
            results[tid] = {"val_acc": val_acc, "test_acc": test_acc}
        return results

    def build_replay_dataset_from_previous_tasks(previous_tasks, replay_fraction, seed):
        replay_subsets = []
        random.seed(seed)

        for old_task in previous_tasks:
            all_indices = []
            for indices in old_task["client_indices"].values():
                all_indices.extend(indices)

            replay_size = max(1, int(len(all_indices) * replay_fraction))
            replay_indices = random.sample(all_indices, replay_size)

            replay_subset = Subset(old_task["train_dataset"], replay_indices)
            replay_subsets.append(replay_subset)

        if len(replay_subsets) == 1:
            return replay_subsets[0]
        return ConcatDataset(replay_subsets)

    def save_checkpoint(task_idx, round_idx, is_task_finished=False):
        if is_task_finished:
            save_task_idx = task_idx + 1
            save_round_idx = 0
        else:
            save_task_idx = task_idx
            save_round_idx = round_idx

        checkpoint = {
            "model_state_dict": global_model.state_dict(),
            "task_idx": save_task_idx,
            "round_idx": save_round_idx,
            "history": history,
            "task_reference_acc": task_reference_acc,
            "use_replay": use_replay,
            "replay_fraction": replay_fraction,
            "config": config,
        }

        # 最新断点，固定名字，专门用于 resume
        torch.save(checkpoint, checkpoint_path)

        # 额外保存一个备份，方便以后从某个轮次重跑
        if is_task_finished:
            backup_name = f"checkpoint_task{task_idx + 1}_finished.pth"
        else:
            backup_name = f"checkpoint_task{task_idx + 1}_round{round_idx}.pth"

        backup_path = os.path.join(checkpoint_dir, backup_name)
        torch.save(checkpoint, backup_path)

    # ==========================================================
    # 按任务顺序训练：Task1 -> Task2 -> Task3 -> ...
    # ==========================================================
    for task_idx in range(start_task_idx, num_tasks):
        current_task = tasks[task_idx]

        print("\n" + "=" * 60)
        print(f"Phase {task_idx + 1}: Federated Training on Task {task_idx + 1} {current_task['classes']}")
        print("=" * 60)

        current_client_datasets = current_task["client_datasets"]

        if task_idx == 0:
            mixed_client_datasets = current_client_datasets
        else:
            if use_replay:
                print("\nReplay enabled.")

                previous_tasks = tasks[:task_idx]
                replay_dataset = build_replay_dataset_from_previous_tasks(
                    previous_tasks=previous_tasks,
                    replay_fraction=replay_fraction,
                    seed=config["seed"]
                )
                print(f"Replay memory size: {len(replay_dataset)}")

                mixed_client_datasets = {}
                for client_id, current_subset in current_client_datasets.items():
                    mixed_dataset = ConcatDataset([current_subset, replay_dataset])
                    mixed_client_datasets[client_id] = mixed_dataset
            else:
                print("\nReplay disabled.")
                mixed_client_datasets = current_client_datasets

        current_client_loaders = build_client_loaders(
            mixed_client_datasets,
            batch_size=config["train_batch_size"]
        )

        round_start = start_round_idx if task_idx == start_task_idx else 1
        if round_start > config["num_rounds"]:
            print(f"[Resume] Task {task_idx + 1} already finished, skip.")
            continue

        for round_idx in range(round_start, config["num_rounds"] + 1):
            print(f"\n--- Round {round_idx}/{config['num_rounds']} ---")

            global_model = fedavg_round(
                global_model=global_model,
                client_loaders=current_client_loaders,
                device=device,
                local_epochs=config["local_epochs"],
                lr=config["lr"],
                weight_decay=config["weight_decay"],
                verbose=True,
            )

            seen_task_ids = list(range(task_idx + 1))
            eval_results = evaluate_seen_tasks(global_model, tasks, seen_task_ids, device)

            for tid in seen_task_ids:
                print(
                    f"Task {tid + 1} Val  Acc: {eval_results[tid]['val_acc']:.4f} | "
                    f"Test Acc: {eval_results[tid]['test_acc']:.4f}"
                )

            if task_idx == 0:
                forgetting = None
            else:
                forgetting_list = []
                for old_tid in range(task_idx):
                    ref_acc = task_reference_acc[old_tid]
                    cur_acc = eval_results[old_tid]["test_acc"]
                    forgetting_list.append(ref_acc - cur_acc)

                forgetting = sum(forgetting_list) / len(forgetting_list)
                print(f"Average Forgetting: {forgetting:.4f}")

            append_history(
                task_phase_name=f"Task{task_idx + 1}",
                round_idx=round_idx,
                eval_results=eval_results,
                forgetting_value=forgetting
            )

            if round_idx % save_interval == 0 or round_idx == config["num_rounds"]:
                print(f"Saving checkpoint at Task {task_idx + 1}, Round {round_idx}...")
                save_checkpoint(task_idx, round_idx, is_task_finished=False)

        final_eval = evaluate_seen_tasks(global_model, tasks, [task_idx], device)
        task_reference_acc[task_idx] = final_eval[task_idx]["test_acc"]
        print(f"\nTask {task_idx + 1} reference acc: {task_reference_acc[task_idx]:.4f}")

        save_checkpoint(task_idx, config["num_rounds"], is_task_finished=True)

    # =========================
    # 保存结果
    # =========================
    save_history_json(history, os.path.join(save_dir, f"fed_continual_{mode_name}_history.json"))
    save_continual_history_csv(history, os.path.join(save_dir, f"fed_continual_{mode_name}_history.csv"))

    experiment_name = f"fed_continual_{mode_name}"
    plot_continual_history(history, save_dir, experiment_name=experiment_name)

    torch.save(global_model.state_dict(), os.path.join(save_dir, f"fed_continual_{mode_name}_model.pth"))

    summary = {
        "experiment_name": f'{config["dataset"]}_fed_continual_{mode_name}',
        "use_replay": use_replay,
        "num_tasks": num_tasks,
        "num_rounds_per_phase": config["num_rounds"],
        "local_epochs": config["local_epochs"],
        "replay_fraction": replay_fraction if use_replay else 0.0,
        "task_reference_acc": task_reference_acc,
        "final_forgetting": history["forgetting"][-1] if len(history["forgetting"]) > 0 else None,
        "checkpoint_path": checkpoint_path,
    }

    for task_idx in range(num_tasks):
        key = f"task{task_idx + 1}_test_acc"
        summary[f"final_task{task_idx + 1}_test_acc"] = history[key][-1] if len(history[key]) > 0 else None

    final_task_accs = [
        summary[f"final_task{task_idx + 1}_test_acc"]
        for task_idx in range(num_tasks)
        if summary[f"final_task{task_idx + 1}_test_acc"] is not None
    ]
    summary["final_avg_test_acc"] = (
        sum(final_task_accs) / len(final_task_accs)
        if len(final_task_accs) > 0 else None
    )

    with open(os.path.join(save_dir, f"fed_continual_{mode_name}_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"\n✓ Results saved to: {save_dir}")
    return history, summary