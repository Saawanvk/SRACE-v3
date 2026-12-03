"""
SRACE-v3 experimental PPO environment.

Experiment A:
    Balanced occupancy sampling.

Experiment B:
    Balanced occupancy sampling and increased
    energy penalty.

Original physics and observation space are preserved.
"""

import numpy as np

from ml.gym_env import SRACEEnv
from ml.reward import REWARD_WEIGHTS


EXPERIMENTS = {
    "A": {
        "balanced_fraction": 0.5,
        "weights": {
            **REWARD_WEIGHTS
        }
    },
    "B": {
        "balanced_fraction": 0.5,
        "weights": {
            **REWARD_WEIGHTS,
            "energy": 2.0
        }
    }
}


class ExperimentalSRACEEnv(SRACEEnv):

    def __init__(
        self,
        experiment="A",
        **kwargs
    ):

        if experiment not in EXPERIMENTS:

            raise ValueError(
                f"Unknown experiment: {experiment}"
            )

        self.experiment = experiment

        self.experiment_config = (
            EXPERIMENTS[experiment]
        )

        self.reward_weights = dict(
            self.experiment_config["weights"]
        )

        super().__init__(**kwargs)

    def _generate_trajectory(self):

        # Explicit scenarios retain the original
        # occupancy generator.

        if self.scenario != "random":

            return super()._generate_trajectory()

        balanced_fraction = (
            self.experiment_config[
                "balanced_fraction"
            ]
        )

        if (
            self.np_random.random()
            >= balanced_fraction
        ):

            return super()._generate_trajectory()

        # Uniform sampling across occupancy categories.

        category = str(
            self.np_random.choice([
                "empty",
                "sparse",
                "medium",
                "crowded"
            ])
        )

        if category == "empty":

            n_occupied = 0

        elif category == "sparse":

            n_occupied = int(
                self.np_random.integers(1, 3)
            )

        elif category == "medium":

            n_occupied = int(
                self.np_random.integers(3, 5)
            )

        else:

            n_occupied = int(
                self.np_random.integers(5, 7)
            )

        people = self._sample_occupancy(
            n_occupied
        )

        self.active_scenario = (
            f"balanced_{category}"
        )

        trajectory = np.repeat(
            people[np.newaxis, :],
            self.max_steps + 1,
            axis=0
        )

        return trajectory.astype(np.int32)

    def step(self, action):

        (
            obs,
            original_reward,
            terminated,
            truncated,
            info
        ) = super().step(action)

        components = info[
            "reward_components"
        ]

        experimental_reward = -sum(
            self.reward_weights[key] * value
            for key, value in components.items()
        )

        info["original_reward"] = float(
            original_reward
        )

        info["experimental_reward"] = float(
            experimental_reward
        )

        info["experiment"] = self.experiment

        return (
            obs,
            float(experimental_reward),
            terminated,
            truncated,
            info
        )
