"""
Verify experimental PPO environments.
"""

import numpy as np
import pandas as pd

from stable_baselines3.common.env_checker import (
    check_env
)

from ml.gym_env import SRACEEnv

from ml.experimental_env import (
    ExperimentalSRACEEnv
)


print("=" * 65)
print("SRACE-v3 EXPERIMENTAL ENVIRONMENT TEST")
print("=" * 65)


for experiment in ["A", "B"]:

    env = ExperimentalSRACEEnv(
        experiment=experiment
    )

    check_env(env, warn=True)

    assert env.observation_space.shape == (42,)
    assert env.action_space.shape == (12,)

    env.close()

    print(
        f"[PASS] Experiment {experiment} "
        "environment compatibility"
    )


# Verify original physics and reward differences.

base = SRACEEnv(scenario="full")

env_a = ExperimentalSRACEEnv(
    experiment="A",
    scenario="full"
)

env_b = ExperimentalSRACEEnv(
    experiment="B",
    scenario="full"
)

try:

    obs_base, _ = base.reset(seed=42)
    obs_a, _ = env_a.reset(seed=42)
    obs_b, _ = env_b.reset(seed=42)

    np.testing.assert_allclose(
        obs_base, obs_a
    )

    np.testing.assert_allclose(
        obs_base, obs_b
    )

    rng = np.random.default_rng(123)

    for step in range(360):

        action = rng.integers(
            0, 2, size=12, dtype=np.int8
        )

        obs_base, r_base, _, _, info_base = (
            base.step(action)
        )

        obs_a, r_a, _, _, info_a = (
            env_a.step(action)
        )

        obs_b, r_b, _, _, info_b = (
            env_b.step(action)
        )

        np.testing.assert_allclose(
            obs_base, obs_a
        )

        np.testing.assert_allclose(
            obs_base, obs_b
        )

        assert np.isclose(r_base, r_a)

        energy_cost = info_base[
            "reward_components"
        ]["energy"]

        assert np.isclose(
            r_b,
            r_base - energy_cost
        )

        for key in [
            "energy_wh",
            "airflow",
            "lux",
            "actual_temps",
            "effective_temps",
            "co2",
            "occupancy"
        ]:

            np.testing.assert_allclose(
                info_base[key],
                info_a[key]
            )

            np.testing.assert_allclose(
                info_base[key],
                info_b[key]
            )

    print("[PASS] Experiment A preserves original reward")
    print("[PASS] Experiment B increases only energy penalty")
    print("[PASS] Both experiments preserve original physics")

finally:

    base.close()
    env_a.close()
    env_b.close()


# Verify empty-room reward.

for experiment in ["A", "B"]:

    env = ExperimentalSRACEEnv(
        experiment=experiment,
        scenario="empty"
    )

    env.reset(seed=42)

    _, reward_off, _, _, _ = env.step(
        np.zeros(12, dtype=np.int8)
    )

    env.reset(seed=42)

    _, reward_on, _, _, _ = env.step(
        np.ones(12, dtype=np.int8)
    )

    assert np.isclose(reward_off, 0.0)
    assert reward_off > reward_on

    expected = (
        -1.15 if experiment == "A"
        else -2.15
    )

    assert np.isclose(
        reward_on, expected
    )

    print(
        f"[PASS] Experiment {experiment}: "
        f"Empty OFF={reward_off:.4f}, "
        f"Empty ON={reward_on:.4f}"
    )

    env.close()


# Verify training occupancy reproducibility.

env_a = ExperimentalSRACEEnv(
    experiment="A"
)

env_b = ExperimentalSRACEEnv(
    experiment="B"
)

counts = np.zeros(4, dtype=np.int64)

try:

    for seed in range(400000, 400500):

        env_a.reset(seed=seed)
        env_b.reset(seed=seed)

        np.testing.assert_array_equal(
            env_a.occupancy_trajectory,
            env_b.occupancy_trajectory
        )

        trajectory = (
            env_a.occupancy_trajectory[
                :env_a.max_steps
            ]
        )

        occupied = (
            trajectory > 0
        ).sum(axis=1)

        counts[0] += (
            occupied == 0
        ).sum()

        counts[1] += (
            (occupied >= 1)
            & (occupied <= 2)
        ).sum()

        counts[2] += (
            (occupied >= 3)
            & (occupied <= 4)
        ).sum()

        counts[3] += (
            occupied >= 5
        ).sum()

finally:

    env_a.close()
    env_b.close()


assert counts.sum() == 180000

print(
    "[PASS] Experiments A and B use identical "
    "occupancy trajectories for identical seeds"
)

distribution = pd.DataFrame({
    "category": [
        "Empty",
        "Sparse",
        "Medium",
        "Crowded"
    ],
    "original_pct": [
        21.5466667,
        21.8733333,
        11.9533333,
        44.6266667
    ],
    "experimental_steps": counts,
    "experimental_pct":
        100.0 * counts / counts.sum()
})

print("\nEXPERIMENTAL OCCUPANCY DISTRIBUTION")

print(
    distribution.round(4)
    .to_string(index=False)
)

print("\n" + "=" * 65)
print("ALL EXPERIMENTAL ENVIRONMENT TESTS PASSED")
print("=" * 65)
