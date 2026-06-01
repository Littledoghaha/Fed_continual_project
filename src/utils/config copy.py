# 保存配置文件

import json
import os
from datetime import datetime


def load_config(config_path="/root/autodl-tmp/test/src/config.json"):
    with open(config_path, "r", encoding="utf-8") as f:
        return json.load(f)


def create_result_dir(dataset, method):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    dir_name = f"{dataset}_{method}_{timestamp}"
    result_dir = os.path.join("results", dir_name)
    os.makedirs(result_dir, exist_ok=True)
    return result_dir


def save_config_copy(config, result_dir):
    # 把本次实验使用的配置保存到结果目录，方便复现
    config_save_path = os.path.join(result_dir, "config.json")
    with open(config_save_path, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)