"""
SRACE-v3 PPO training pipeline.

Supports:
- Configurable training timesteps
- Reproducible random seeds
- Parallel simulation environments
- Separate evaluation environments
- TensorBoard logging
- Periodic model checkpoints
- Best-model saving
- Training metadata
"""

import argparse
import json
import time
from pathlib import Path
from datetime import datetime

import numpy as np
import torch
import gymnasium
import stable_baselines3

from stable_baselines3 import PPO

from stable_baselines3.common.env_util import (
    make_vec_env
)

from stable_baselines3.common.callbacks import (
    CheckpointCallback,
    EvalCallback,
    CallbackList
)

from stable_baselines3.common.utils import (
    set_random_seed
)

from ml.gym_env import SRACEEnv

from ml.reward import REWARD_WEIGHTS


PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_ROOT = PROJECT_ROOT / "models/srace_v3"

LOG_ROOT = PROJECT_ROOT / "runs/ppo"


def parse_args():

    parser = argparse.ArgumentParser(
        description="Train SRACE-v3 PPO agent"
    )

    parser.add_argument(
        "--timesteps",
        type=int,
        default=10240
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42
    )

    parser.add_argument(
        "--n-envs",
        type=int,
        default=4
    )

    parser.add_argument(
        "--run-name",
        type=str,
        default=None
    )

    return parser.parse_args()


def main():

    args = parse_args()

    if args.timesteps <= 0:
        raise ValueError("Timesteps must be positive")

    if args.n_envs <= 0:
        raise ValueError("Number of environments must be positive")

    torch.set_num_threads(2)

    set_random_seed(args.seed)

    run_name = args.run_name or (
        f"ppo_seed{args.seed}_"
        f"{datetime.now():%Y%m%d_%H%M%S}"
    )

    model_dir = MODEL_ROOT / run_name
    log_dir = LOG_ROOT / run_name

    if model_dir.exists() or log_dir.exists():
        raise FileExistsError(
            f"Run already exists: {run_name}. "
            "Choose a different run name."
        )

    model_dir.mkdir(
        parents=True,
        exist_ok=False
    )

    log_dir.mkdir(
        parents=True,
        exist_ok=False
    )

    checkpoint_dir = model_dir / "checkpoints"
    best_model_dir = model_dir / "best_model"

    checkpoint_dir.mkdir()
    best_model_dir.mkdir()

    # Separate training and evaluation seeds.

    eval_seed = args.seed + 100000

    train_env = make_vec_env(
        SRACEEnv,
        n_envs=args.n_envs,
        seed=args.seed,
        monitor_dir=str(log_dir / "train_monitor"),
        env_kwargs={
            "scenario": "random"
        }
    )

    eval_env = make_vec_env(
        SRACEEnv,
        n_envs=1,
        seed=eval_seed,
        monitor_dir=str(log_dir / "eval_monitor"),
        env_kwargs={
            "scenario": "random"
        }
    )

    policy_kwargs = {
        "activation_fn": torch.nn.Tanh,
        "net_arch": {
            "pi": [128, 128],
            "vf": [128, 128]
        }
    }

    hyperparameters = {
        "learning_rate": 3e-4,
        "n_steps": 512,
        "batch_size": 128,
        "n_epochs": 10,
        "gamma": 0.99,
        "gae_lambda": 0.95,
        "clip_range": 0.2,
        "ent_coef": 0.01,
        "vf_coef": 0.5,
        "max_grad_norm": 0.5
    }

    model = PPO(
        policy="MlpPolicy",
        env=train_env,
        policy_kwargs=policy_kwargs,
        tensorboard_log=str(
            log_dir / "tensorboard"
        ),
        seed=args.seed,
        device="cpu",
        verbose=1,
        **hyperparameters
    )

    total_parameters = sum(
        p.numel()
        for p in model.policy.parameters()
        if p.requires_grad
    )

    print("\n" + "=" * 65)
    print("SRACE-v3 PPO TRAINING")
    print("=" * 65)

    print("Run:", run_name)
    print("Device:", model.device)
    print("Seed:", args.seed)
    print("Evaluation seed:", eval_seed)
    print("Training environments:", args.n_envs)
    print("Requested timesteps:", args.timesteps)

    print(
        "Observation space:",
        train_env.observation_space
    )

    print(
        "Action space:",
        train_env.action_space
    )

    print(
        "Trainable parameters:",
        total_parameters
    )

    print("\nNeural network architecture:")
    print(model.policy)

    print("\nReward weights:")
    print(REWARD_WEIGHTS)

    metadata = {
        "run_name": run_name,
        "seed": args.seed,
        "evaluation_seed": eval_seed,
        "requested_timesteps": args.timesteps,
        "n_envs": args.n_envs,
        "device": str(model.device),
        "trainable_parameters": total_parameters,
        "observation_shape": list(
            train_env.observation_space.shape
        ),
        "action_shape": list(
            train_env.action_space.shape
        ),
        "actor_layers": [128, 128],
        "critic_layers": [128, 128],
        "activation": "Tanh",
        "hyperparameters": hyperparameters,
        "reward_weights": REWARD_WEIGHTS,
        "torch_version": str(torch.__version__),
        "numpy_version": np.__version__,
        "gymnasium_version": gymnasium.__version__,
        "sb3_version": stable_baselines3.__version__
    }

    with open(
        log_dir / "training_config.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metadata,
            file,
            indent=4
        )

    checkpoint_callback = CheckpointCallback(
        save_freq=max(
            10240 // args.n_envs, 1
        ),
        save_path=str(checkpoint_dir),
        name_prefix="srace_ppo"
    )

    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=str(best_model_dir),
        log_path=str(log_dir / "evaluations"),
        eval_freq=max(
            2048 // args.n_envs, 1
        ),
        n_eval_episodes=7,
        deterministic=True,
        render=False,
        verbose=1
    )

    callbacks = CallbackList([
        checkpoint_callback,
        eval_callback
    ])

    start = time.perf_counter()

    try:

        model.learn(
            total_timesteps=args.timesteps,
            callback=callbacks,
            tb_log_name="PPO",
            progress_bar=False
        )

        final_path = model_dir / "final_model"

        model.save(str(final_path))

        elapsed = time.perf_counter() - start

        metadata.update({
            "actual_timesteps": model.num_timesteps,
            "training_seconds": elapsed,
            "final_model": str(final_path) + ".zip",
            "best_mean_reward": (
                float(eval_callback.best_mean_reward)
                if np.isfinite(eval_callback.best_mean_reward)
                else None
            )
        })

        with open(
            log_dir / "training_config.json",
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                metadata,
                file,
                indent=4
            )

        print("\n" + "=" * 65)
        print("PPO TRAINING COMPLETED")
        print("=" * 65)

        print(
            "Actual timesteps:",
            model.num_timesteps
        )

        print(
            "Training duration:",
            round(elapsed, 2),
            "seconds"
        )

        print(
            "Trainable parameters:",
            total_parameters
        )

        print(
            "Best evaluation reward:",
            eval_callback.best_mean_reward
        )

        print(
            "Final model:",
            str(final_path) + ".zip"
        )

        print(
            "Best model directory:",
            best_model_dir
        )

        print(
            "Training logs:",
            log_dir
        )

    except KeyboardInterrupt:

        interrupted_path = (
            model_dir / "interrupted_model"
        )

        model.save(str(interrupted_path))

        print(
            "\nTraining interrupted. Model saved:",
            interrupted_path
        )

    finally:

        train_env.close()
        eval_env.close()


if __name__ == "__main__":
    main()
