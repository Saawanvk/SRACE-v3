"""
Verification tests for the sequential controller.
"""

import numpy as np

from ml.gym_env import SRACEEnv
from ml.reward import calculate_reward
from core.coverage import CoverageResult

from optimizer.exhaustive_solver import (
    solve_exhaustive
)

from optimizer.sequential_controller import (
    SequentialController
)

from physics.thermal import (
    thermal_step,
    effective_temperature
)


def main():

    print("=" * 65)
    print("SRACE-v3 SEQUENTIAL CONTROLLER TESTS")
    print("=" * 65)

    env = SRACEEnv(scenario="dynamic")

    env.reset(seed=42)

    controller = SequentialController(env)

    rng = np.random.default_rng(123)

    assert controller.states.shape == (4096, 12)

    assert len(
        np.unique(controller.states, axis=0)
    ) == 4096

    print("[PASS] All 4096 unique actions generated")

    assert np.isclose(
        controller.power.max(),
        690.0
    )

    assert np.isclose(
        controller.power.min(),
        0.0
    )

    print("[PASS] Appliance power enumeration")

    # Compare vectorized physics with CoverageResult.

    coverage = CoverageResult(
        env.cfg,
        env.airflow_matrix,
        np.zeros_like(env.airflow_matrix),
        np.zeros_like(env.airflow_matrix),
        env.lux_matrix,
        set(range(env.n_zones))
    )

    for index in rng.integers(
        0, 4096, size=100
    ):

        action = controller.states[index]

        result = coverage.evaluate(action)

        np.testing.assert_allclose(
            result["airflow"],
            controller.airflow[index]
        )

        np.testing.assert_allclose(
            result["lux"],
            controller.lux[index]
        )

        assert np.isclose(
            result["total_watts"],
            controller.power[index]
        )

    print("[PASS] Vectorized physics matches coverage")

    # Compare reward calculations against original reward.

    reward_checks = 0

    for seed in range(10):

        env.reset(seed=seed)

        env.zone_people = rng.integers(
            0, 9, size=6
        ).astype(np.int32)

        env.appliance_states = rng.integers(
            0, 2, size=12
        ).astype(np.int8)

        costs = controller.reward_costs(env)

        next_temp = thermal_step(
            env.cfg,
            env.zone_people,
            env.zone_temps,
            seconds=5
        )

        for index in rng.integers(
            0, 4096, size=100
        ):

            action = controller.states[index]

            airflow = controller.airflow[index]

            lux = controller.lux[index]

            effective = effective_temperature(
                next_temp,
                airflow
            )

            original_reward = calculate_reward(
                appliance_states=action,
                prev_appliance_states=(
                    env.appliance_states
                ),
                appliance_watts=(
                    env.appliance_watts
                ),
                zone_people=env.zone_people,
                zone_effective_temps=effective,
                zone_airflow=airflow,
                zone_lux=lux,
                comfort_targets=(
                    env.comfort_targets
                )
            )

            np.testing.assert_allclose(
                -costs[index],
                original_reward,
                atol=1e-8
            )

            reward_checks += 1

    print(
        "[PASS] Original reward matched:",
        reward_checks,
        "actions"
    )

    # Test every possible occupied-zone pattern.

    hybrid_checks = 0

    for pattern in range(64):

        env.reset(seed=42)

        occupancy = np.array(
            [
                (pattern >> i) & 1
                for i in range(6)
            ],
            dtype=np.int32
        )

        env.zone_people = occupancy.copy()

        coverage = CoverageResult(
            env.cfg,
            env.airflow_matrix,
            np.zeros_like(env.airflow_matrix),
            np.zeros_like(env.airflow_matrix),
            env.lux_matrix,
            set(np.flatnonzero(occupancy))
        )

        exact = solve_exhaustive(coverage)

        action = controller.minimum_power(env)

        result = coverage.evaluate(action)

        assert result["feasible"]

        assert np.isclose(
            result["total_watts"],
            exact["total_watts"]
        )

        constrained = controller.reward_matched(
            env,
            constrained=True
        )

        assert coverage.evaluate(
            constrained
        )["feasible"]

        costs = controller.reward_costs(env)

        valid = controller.feasible_mask(
            occupancy
        )

        index = controller.action_index(
            constrained
        )

        assert np.isclose(
            costs[index],
            costs[valid].min()
        )

        unconstrained = controller.reward_matched(
            env,
            constrained=False
        )

        index = controller.action_index(
            unconstrained
        )

        assert np.isclose(
            costs[index],
            costs.min()
        )

        for _ in range(20):

            proposed = rng.integers(
                0, 2, size=12
            ).astype(np.int8)

            final = controller.hybrid(
                env,
                proposed
            )

            assert coverage.evaluate(
                final
            )["feasible"]

            if pattern == 0:

                assert final.sum() == 0

            elif coverage.evaluate(
                proposed
            )["feasible"]:

                np.testing.assert_array_equal(
                    final,
                    proposed
                )

            hybrid_checks += 1

    print(
        "[PASS] Exact minimum power:",
        "64 occupancy patterns"
    )

    print(
        "[PASS] Reward optimization:",
        "64 occupancy patterns"
    )

    print(
        "[PASS] Hybrid constraint enforcement:",
        hybrid_checks,
        "actions"
    )

    # Full dynamic episode with actual PPO model.

    from stable_baselines3 import PPO

    model = PPO.load(
        "models/srace_v3/"
        "extended_energy2_seed42/"
        "checkpoints/ppo_358400_steps.zip",
        device="cpu"
    )

    obs, _ = env.reset(seed=700001)

    steps = 0
    energy = 0.0
    reward_total = 0.0
    corrections = 0
    switches = 0

    done = False

    while not done:

        proposed, _ = model.predict(
            obs,
            deterministic=True
        )

        action = controller.hybrid(
            env,
            proposed
        )

        costs = controller.reward_costs(env)

        expected_reward = -costs[
            controller.action_index(action)
        ]

        corrections += int(
            controller.last_decision[
                "action_changed"
            ]
        )

        if env.zone_people.sum() == 0:
            assert action.sum() == 0

        obs, reward, terminated, truncated, info = (
            env.step(action)
        )

        assert info["feasible"]

        np.testing.assert_allclose(
            reward,
            expected_reward,
            atol=1e-8
        )

        energy += info["energy_wh"]

        reward_total += reward

        switches += info["switches"]

        steps += 1

        done = terminated or truncated

    assert steps == 360

    assert 0 <= energy <= 345.0 + 1e-8

    print("\nHYBRID PPO DYNAMIC EPISODE")

    print("Steps:", steps)

    print("Feasibility: 100%")

    print(
        "Energy:",
        round(energy, 4),
        "Wh"
    )

    print(
        "Energy reduction:",
        round(
            100 * (1 - energy / 345.0),
            4
        ),
        "%"
    )

    print("Corrected actions:", corrections)

    print("Appliance switches:", switches)

    print(
        "Episode reward:",
        round(reward_total, 4)
    )

    env.close()

    print("\nALL SEQUENTIAL CONTROLLER TESTS PASSED")


if __name__ == "__main__":
    main()
