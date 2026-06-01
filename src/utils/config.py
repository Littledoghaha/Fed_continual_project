# utils/config.py

import json
import os
from datetime import datetime


def load_config(config_path="/root/autodl-tmp/test/src/config.json"):
    with open(config_path, "r", encoding="utf-8") as f:
        return json.load(f)


def create_result_dir(dataset, method, resume=False, base_dir="results"):
    """
    创建结果目录。

    规则：
    - resume=False：新建一个时间戳目录
    - resume=True ：复用该 method 下最新的目录

    目录结构：
    results/dataset/method/timestamp/
    """
    dataset_dir = os.path.join(base_dir, dataset)
    method_dir = os.path.join(dataset_dir, method)
    os.makedirs(method_dir, exist_ok=True)

    if resume:
        # 找到该 method 下最新的目录
        subdirs = [
            d for d in os.listdir(method_dir)
            if os.path.isdir(os.path.join(method_dir, d))
        ]
        if subdirs:
            subdirs.sort()
            result_dir = os.path.join(method_dir, subdirs[-1])
        else:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            result_dir = os.path.join(method_dir, timestamp)
            os.makedirs(result_dir, exist_ok=True)
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        result_dir = os.path.join(method_dir, timestamp)
        os.makedirs(result_dir, exist_ok=True)

    return result_dir


def save_config_copy(config, result_dir):
    # 把本次实验使用的配置保存到结果目录，方便复现
    config_save_path = os.path.join(result_dir, "config.json")
    with open(config_save_path, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)