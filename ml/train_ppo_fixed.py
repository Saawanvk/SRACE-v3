"""
SRACE-v3 PPO training with fixed validation trajectories.

Records:
- Episode reward
- Energy consumption
- Occupied-step feasibility
- Occupant service
- Thermal discomfort
- Appliance switching
- Empty-room energy consumption
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from stable_baselines3 import PPO

from stable_baselines3.common.env_util import (
    make_vec_env
)

from stable_baselines3.common.callbacks import (
    BaseCallback
)

from stable_baselines3.common.utils import (
    set_random_seed
)

from ml.gym_env import SRACEEnv
from ml.reward import REWARD_WEIGHTS


ROOT = Path(__file__).resolve().parents[1]

SCENARIOS = [
    "empty",
    "sparse",
    "full",
    "stable",
    "arrivals",
    "departures",
    "dynamic"
]

VALIDATION_SEEDS = [
    300001,
    300002
]


def validate_policy(model):

    rewards = []
    energies = []
    switches = []
    empty_energies = []

    occupied_steps = 0
    feasible_steps = 0

    person_steps = 0
    served_person_steps = 0.0

    discomfort_sum = 0.0

    for scenario in SCENARIOS:

        for seed in VALIDATION_SEEDS:

            env = SRACEEnv(scenario=scenario)

            try:

                obs, _ = env.reset(seed=seed)

                done = False
                episode_reward = 0.0
                episode_energy = 0.0
                episode_switches = 0

                while not done:

                    action, _ = model.predict(
                        obs,
                        deterministic=True
                    )

                    obs, reward, terminated, truncated, info = (
                        env.step(action)
                    )

                    done = terminated or truncated

                    episode_reward += reward

                    episode_energy += info[
                        "energy_wh"
                    ]

                    episode_switches += info[
                        "switches"
                    ]

                    people = info["total_people"]

                    if people > 0:

                        occupied_steps += 1

                        feasible_steps += int(
                            info["feasible"]
                        )

                        person_steps += people

                        served_person_steps += (
                            people
                            * info[
                                "occupant_service_fraction"
                            ]
                        )

                        discomfort_sum += (
                            people
                            * info[
                                "weighted_discomfort_c"
                            ]
                        )

                rewards.append(episode_reward)
                energies.append(episode_energy)
                switches.append(episode_switches)

                if scenario == "empty":

                    empty_energies.append(
                        episode_energy
                    )

            finally:

                env.close()

    mean_energy = float(np.mean(energies))

    return {
        "mean_reward":
            float(np.mean(rewards)),

        "std_reward":
            float(np.std(rewards)),

        "mean_energy_wh":
            mean_energy,

        "energy_reduction_pct":
            100.0 * (1.0 - mean_energy / 345.0),

        "feasibility_pct":
            100.0 * feasible_steps
            / occupied_steps,

        "occupant_service_pct":
            100.0 * served_person_steps
            / person_steps,

        "weighted_discomfort_c":
            discomfort_sum / person_steps,

        "mean_switches":
            float(np.mean(switches)),

        "empty_room_energy_wh":
            float(np.mean(empty_energies))
    }


class FixedValidationCallback(BaseCallback):

    def __init__(
        self,
        model_dir,
        log_dir,
        interval=10240
    ):

        super().__init__(verbose=0)

        self.model_dir = model_dir
        self.log_dir = log_dir
        self.interval = interval

        self.last_validation = -interval

        self.best_reward = -np.inf

        self.best_service_key = (
            -np.inf,
            -np.inf,
            -np.inf
        )

        self.history = []

    def evaluate(self):

        steps = int(self.model.num_timesteps)

        if steps == self.last_validation:
            return

        metrics = validate_policy(self.model)

        row = {
            "timesteps": steps,
            **metrics
        }

        self.history.append(row)

        pd.DataFrame(
            self.history
        ).to_csv(
            self.log_dir / "fixed_validation.csv",
            index=False
        )

        self.last_validation = steps

        for key, value in metrics.items():

            self.logger.record(
                f"fixed_validation/{key}",
                value
            )

        self.logger.dump(step=steps)

        print("\n" + "=" * 65)
        print("FIXED VALIDATION:", steps)
        print("=" * 65)

        for key, value in metrics.items():

            print(f"{key}: {value:.4f}")

        # Preserve the highest-reward checkpoint.

        if metrics["mean_reward"] > self.best_reward:

            self.best_reward = metrics[
                "mean_reward"
            ]

            self.model.save(
                str(
                    self.model_dir
                    / "best_reward_model"
                )
            )

            print("Saved new best-reward model")

        # Independently preserve the strongest
        # service-compliance checkpoint.

        service_key = (
            metrics["feasibility_pct"],
            metrics["occupant_service_pct"],
            metrics["mean_reward"]
        )

        if service_key > self.best_service_key:

            self.best_service_key = service_key

            self.model.save(
                str(
                    self.model_dir
                    / "best_service_model"
                )
            )

            print("Saved new best-service model")

        self.model.save(
            str(
                self.model_dir
                / "checkpoints"
                / f"ppo_{steps}_steps"
            )
        )

    def _on_training_start(self):

        # Evaluate the untrained neural network.

        self.evaluate()

    def _on_rollout_start(self):

        # The previous rollout's gradient updates
        # have completed at this point.

        if (
            self.model.num_timesteps
            - self.last_validation
            >= self.interval
        ):

            self.evaluate()

    def _on_step(self):

        return True

    def _on_training_end(self):

        # Evaluate after the final gradient update.

        self.evaluate()


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--timesteps",
        type=int,
        default=102400
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42
    )

    parser.add_argument(
        "--run-name",
        type=str,
        required=True
    )

    args = parser.parse_args()

    if args.timesteps <= 0:

        raise ValueError(
            "Timesteps must be positive"
        )

    torch.set_num_threads(2)

    set_random_seed(args.seed)

    model_dir = (
        ROOT
        / "models/srace_v3"
        / args.run_name
    )

    log_dir = (
        ROOT
        / "runs/ppo"
        / args.run_name
    )

    if model_dir.exists() or log_dir.exists():

        raise FileExistsError(
            "Run already exists. "
            "Use a different run name."
        )

    model_dir.mkdir(parents=True)
    log_dir.mkdir(parents=True)

    (model_dir / "checkpoints").mkdir()

    env = make_vec_env(
        SRACEEnv,
        n_envs=4,
        seed=args.seed,
        monitor_dir=str(
            log_dir / "train_monitor"
        ),
        env_kwargs={
            "scenario": "random"
        }
    )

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
        "MlpPolicy",
        env,
        policy_kwargs={
            "activation_fn": torch.nn.Tanh,
            "net_arch": {
                "pi": [128, 128],
                "vf": [128, 128]
            }
        },
        seed=args.seed,
        device="cpu",
        verbose=1,
        tensorboard_log=str(
            log_dir / "tensorboard"
        ),
        **hyperparameters
    )

    callback = FixedValidationCallback(
        model_dir=model_dir,
        log_dir=log_dir,
        interval=10240
    )

    metadata = {
        "run_name": args.run_name,
        "seed": args.seed,
        "requested_timesteps": args.timesteps,
        "validation_seeds": VALIDATION_SEEDS,
        "validation_scenarios": SCENARIOS,
        "validation_interval": 10240,
        "n_envs": 4,
        "hyperparameters": hyperparameters,
        "reward_weights": REWARD_WEIGHTS,
        "actor_layers": [128, 128],
        "critic_layers": [128, 128],
        "trainable_parameters": sum(
            p.numel()
            for p in model.policy.parameters()
            if p.requires_grad
        )
    }

    config_file = (
        log_dir / "training_config.json"
    )

    with open(
        config_file,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metadata,
            file,
            indent=4
        )

    print("=" * 65)
    print("SRACE-v3 FIXED-VALIDATION PPO TRAINING")
    print("=" * 65)

    print("Run:", args.run_name)
    print("Training seed:", args.seed)
    print("Timesteps:", args.timesteps)
    print("Validation episodes:", 14)
    print("Trainable parameters:",
          metadata["trainable_parameters"])

    start = time.perf_counter()

    try:

        model.learn(
            total_timesteps=args.timesteps,
            callback=callback,
            tb_log_name="PPO",
            progress_bar=False
        )

        model.save(
            str(model_dir / "final_model")
        )

        elapsed = time.perf_counter() - start

        metadata.update({
            "actual_timesteps":
                model.num_timesteps,

            "training_seconds":
                elapsed,

            "best_validation_reward":
                float(callback.best_reward)
        })

        with open(
            config_file,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                metadata,
                file,
                indent=4
            )

        history = pd.DataFrame(
            callback.history
        )

        print("\n" + "=" * 65)
        print("FIXED VALIDATION LEARNING HISTORY")
        print("=" * 65)

        columns = [
            "timesteps",
            "mean_reward",
            "mean_energy_wh",
            "energy_reduction_pct",
            "feasibility_pct",
            "occupant_service_pct",
            "empty_room_energy_wh",
            "mean_switches"
        ]

        print(
            history[columns]
            .round(4)
            .to_string(index=False)
        )

        print("\nBest reward checkpoint:")

        print(
            history.loc[
                history["mean_reward"].idxmax()
            ].round(4).to_string()
        )

        print("\nBest service checkpoint:")

        print(
            history.sort_values(
                [
                    "feasibility_pct",
                    "occupant_service_pct",
                    "mean_reward"
                ],
                ascending=False
            ).iloc[0].round(4).to_string()
        )

        print("\nTraining duration:",
              round(elapsed, 2), "seconds")

        print("Models saved to:", model_dir)
        print("Logs saved to:", log_dir)

        print("\nFIXED-VALIDATION PPO TRAINING COMPLETED")

    except KeyboardInterrupt:

        model.save(
            str(
                model_dir
                / "interrupted_model"
            )
        )

        print("Interrupted model saved")

    finally:

        env.close()


if __name__ == "__main__":
    main()
