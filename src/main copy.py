"""
项目总入口。运行4个实验：
1. 集中式学习（baseline）
2. 联邦学习（baseline）
3. 持续学习（观察遗忘）
4. 联邦持续学习（核心）
"""
import sys
import os
import copy
from experiments.centralized import run_centralized
from experiments.continual import run_continual
from experiments.fedavg import run as run_fedavg
from experiments.federated_continual import run_federated_continual
from utils.config import load_config,create_result_dir,save_config_copy
from utils.results_continual import plot_continual_comparison

from logger import logger

def main():
    logger.info("Starting main script")
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    # config = load_config("/root/autodl-tmp/test/src/config.json")
    config_path = sys.argv[2] if len(sys.argv) > 2 else "/root/autodl-tmp/test/src/config.json"
    config = load_config(config_path)
    dataset = config["dataset"]
    
    
    if mode in ["centralized", "all"]:
        print("\n" + "="*60)
        print(f"Starting Experiment 1: Centralized Learning ({dataset.upper()})")
        print("="*60)
        result_dir = create_result_dir(dataset, "centralized")
        save_config_copy(config, result_dir)
        run_centralized(config, result_dir)
    logger.info(f"Completed Experiment 1: Centralized Learning ({dataset.upper()})")
    
    if mode in ["federated", "all"]:
        print("\n" + "="*60)
        print(f"Starting Experiment 2: Federated Learning ({dataset.upper()})")
        print("="*60)
        result_dir = create_result_dir(dataset, "federated")
        save_config_copy(config, result_dir)
        run_fedavg(config, result_dir)
    logger.info(f"Completed Experiment 2: Federated Learning ({dataset.upper()})")

    if mode in ["continual", "all"]:
        print("\n" + "="*60)
        print(f"Starting Experiment 3: Continual Learning ({dataset.upper()})")
        print("="*60)
        result_dir = create_result_dir(dataset, "continual")
        save_config_copy(config, result_dir)
        logger.info(f"Starting Experiment 3: Continual Learning ({dataset.upper()})")
        # 2. replay
        logger.info(f"Starting Experiment 3: Continual Learning with Replay ({dataset.upper()})")
        config_replay = copy.deepcopy(config)
        config_replay["use_replay"] = True
        replay_dir = os.path.join(result_dir, "replay")
        os.makedirs(replay_dir, exist_ok=True)
        history_replay, summary_replay = run_continual(config_replay, replay_dir)
        logger.info(f"Completed Experiment 3: Continual Learning with Replay ({dataset.upper()})")
        #  no replay
        logger.info(f"Starting Experiment 3: Continual Learning without Replay ({dataset.upper()})")
        config_no_replay = copy.deepcopy(config)
        config_no_replay["use_replay"] = False
        no_replay_dir = os.path.join(result_dir, "no_replay")
        os.makedirs(no_replay_dir, exist_ok=True)
        history_no_replay, summary_no_replay = run_continual(config_no_replay, no_replay_dir)
        logger.info(f"Completed Experiment 3: Continual Learning without Replay ({dataset.upper()})")

        # 3. comparison plot
        plot_continual_comparison(
            history_no_replay,
            history_replay,
            result_dir,
            experiment_name=f"continual_{dataset}"
        )
    
    # 联邦持续学习实验
    if mode in ["fed_continual", "all"]:
        logger.info(f"Starting Experiment 4: Federated Continual Learning ({dataset.upper()})")
        print("\n" + "="*60)
        print(f"Starting Experiment 4: Federated Continual Learning ({dataset.upper()})")
        print("="*60)
        result_dir = create_result_dir(dataset, "fed_continual")
        save_config_copy(config, result_dir)
        # replay
        logger.info(f"Starting Experiment 4: Federated Continual Learning with Replay ({dataset.upper()})")
        config_replay = copy.deepcopy(config)
        config_replay["use_replay"] = True
        replay_dir = os.path.join(result_dir, "replay")
        os.makedirs(replay_dir, exist_ok=True)
        history_replay, summary_replay = run_federated_continual(config_replay, replay_dir)

        # no replay
        logger.info(f"Starting Experiment 4: Federated Continual Learning without Replay ({dataset.upper()})")
        config_no_replay = copy.deepcopy(config)
        config_no_replay["use_replay"] = False
        no_replay_dir = os.path.join(result_dir, "no_replay")
        os.makedirs(no_replay_dir, exist_ok=True)
        history_no_replay, summary_no_replay = run_federated_continual(config_no_replay, no_replay_dir)

        plot_continual_comparison(
            history_no_replay,
            history_replay,
            result_dir,
            experiment_name=f"fed_continual_{dataset}"
        )
        logger.info(f"Completed Experiment 4: Federated Continual Learning ({dataset.upper()})")

if __name__ == "__main__":
    logger.info("Starting main script")
    main()
    logger.info("Main finished.")