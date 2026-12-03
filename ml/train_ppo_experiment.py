"""
SRACE-v3 controlled PPO training experiments.

Reuses the fixed-validation training pipeline.

Training:
    Experimental occupancy and reward configuration.

Validation:
    Original environment and original reward.
"""

import argparse
import json
import sys

from pathlib import Path

from ml import train_ppo_fixed as trainer

from ml.gym_env import SRACEEnv

from ml.reward import REWARD_WEIGHTS

from ml.experimental_env import (
    ExperimentalSRACEEnv,
    EXPERIMENTS
)


ROOT = Path(__file__).resolve().parents[1]


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--experiment",
        choices=["A", "B"],
        required=True
    )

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
        required=True
    )

    args = parser.parse_args()

    experiment_config = (
        EXPERIMENTS[args.experiment]
    )

    def environment_factory(**kwargs):

        scenario = kwargs.get(
            "scenario", "random"
        )

        if scenario == "random":

            return ExperimentalSRACEEnv(
                experiment=args.experiment,
                **kwargs
            )

        # Fixed validation uses the original
        # environment and common reward.

        return SRACEEnv(**kwargs)

    original_factory = trainer.SRACEEnv

    original_weights = trainer.REWARD_WEIGHTS

    original_argv = sys.argv.copy()

    trainer.SRACEEnv = environment_factory

    trainer.REWARD_WEIGHTS = dict(
        experiment_config["weights"]
    )

    print("=" * 65)
    print("SRACE-v3 CONTROLLED PPO EXPERIMENT")
    print("=" * 65)

    print("Experiment:", args.experiment)
    print("Run:", args.run_name)
    print("Seed:", args.seed)

    print(
        "Balanced episode fraction:",
        experiment_config[
            "balanced_fraction"
        ]
    )

    print(
        "Training reward weights:",
        experiment_config["weights"]
    )

    print(
        "Validation reward weights:",
        REWARD_WEIGHTS
    )

    sys.argv = [
        original_argv[0],
        "--timesteps",
        str(args.timesteps),
        "--seed",
        str(args.seed),
        "--run-name",
        args.run_name
    ]

    try:

        trainer.main()

    finally:

        trainer.SRACEEnv = original_factory

        trainer.REWARD_WEIGHTS = (
            original_weights
        )

        sys.argv = original_argv

    log_dir = (
        ROOT
        / "runs/ppo"
        / args.run_name
    )

    config_path = (
        log_dir / "training_config.json"
    )

    if config_path.exists():

        with open(
            config_path,
            encoding="utf-8"
        ) as file:

            metadata = json.load(file)

        metadata.update({
            "experiment": args.experiment,
            "balanced_episode_fraction":
                experiment_config[
                    "balanced_fraction"
                ],
            "training_reward_weights":
                experiment_config["weights"],
            "validation_reward_weights":
                REWARD_WEIGHTS,
            "validation_environment":
                "Original SRACEEnv"
        })

        with open(
            config_path,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                metadata,
                file,
                indent=4
            )

    print("\nEXPERIMENT METADATA SAVED")


if __name__ == "__main__":
    main()
