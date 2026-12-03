"""
Compare original and stabilized hybrid PPO
on the existing real-image replay dataset.
"""

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import json
import time

import numpy as np
import pandas as pd
import torch

from stable_baselines3 import PPO

from ml import evaluate_real_images as replay

from ml.gym_env import SRACEEnv

from optimizer.sequential_controller import (
    SequentialController
)

from optimizer.stable_hybrid_controller import (
    StableHybridController
)


OUTPUT_DIR = (
    replay.ROOT
    / "runs/benchmarks/stable_hybrid_replay"
)

CONTROLLERS = [
    "Hybrid_PPO",
    "Stable_Hybrid_PPO"
]

MIN_DWELL_SECONDS = 60

MIN_REWARD_IMPROVEMENT = 0.02


def test_constraints():

    env = SRACEEnv(
        scenario="empty",
        max_steps=360
    )

    env.reset(seed=910000)

    engine = SequentialController(env)

    stable = StableHybridController(
        engine,
        min_dwell_seconds=MIN_DWELL_SECONDS,
        min_reward_improvement=(
            MIN_REWARD_IMPROVEMENT
        )
    )

    rng = np.random.default_rng(910001)

    checks = 0

    try:

        for pattern in range(64):

            occupancy = np.array([
                (pattern >> i) & 1
                for i in range(env.n_zones)
            ], dtype=np.int32)

            env.zone_people = occupancy

            for _ in range(20):

                env.appliance_states = rng.integers(
                    0, 2,
                    size=env.n_appliances,
                    dtype=np.int8
                )

                proposed = rng.integers(
                    0, 2,
                    size=env.n_appliances,
                    dtype=np.int8
                )

                stable.reset()

                stable.last_switch_step = (
                    env.step_count
                )

                action = stable.choose(
                    env,
                    proposed
                )

                assert env.action_space.contains(
                    action
                )

                assert engine.is_feasible(
                    action,
                    occupancy
                )

                if occupancy.sum() == 0:

                    assert not np.any(action)

                checks += 1

    finally:

        env.close()

    print(
        f"[PASS] {checks} randomized "
        "constraint checks"
    )


def main():

    torch.set_num_threads(2)

    start = time.perf_counter()

    print("=" * 75)
    print("SRACE-v3 HYBRID STABILITY EVALUATION")
    print("=" * 75)

    test_constraints()

    sequences = replay.load_sequences()

    model = PPO.load(
        str(replay.MODEL_PATH),
        device="cpu"
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=False
    )

    original_choose = replay.choose_action

    original_controllers = replay.CONTROLLERS

    original_hard = (
        replay.HARD_CONSTRAINT_CONTROLLERS
    )

    def choose_action(
        name,
        env,
        obs,
        engine,
        model
    ):

        if name != "Stable_Hybrid_PPO":

            return original_choose(
                name,
                env,
                obs,
                engine,
                model
            )

        if not hasattr(
            engine,
            "_stable_controller"
        ):

            engine._stable_controller = (
                StableHybridController(
                    engine,
                    min_dwell_seconds=(
                        MIN_DWELL_SECONDS
                    ),
                    min_reward_improvement=(
                        MIN_REWARD_IMPROVEMENT
                    )
                )
            )

        stable = engine._stable_controller

        proposed, _ = model.predict(
            obs,
            deterministic=True
        )

        action = stable.choose(
            env,
            np.asarray(
                proposed,
                dtype=np.int8
            )
        )

        return action, dict(
            stable.last_decision
        )

    replay.choose_action = choose_action

    replay.CONTROLLERS = CONTROLLERS

    replay.HARD_CONSTRAINT_CONTROLLERS = (
        CONTROLLERS
    )

    rows = []

    try:

        for controller in CONTROLLERS:

            for sequence, records in (
                sequences.items()
            ):

                result = replay.replay_sequence(
                    controller,
                    sequence,
                    records,
                    model
                )

                rows.extend(result)

                print(
                    f"{controller:22s} | "
                    f"Sequence {sequence} | "
                    f"Energy: "
                    f"{sum(r['energy_wh'] for r in result):.2f} Wh | "
                    f"Switches: "
                    f"{sum(r['switches'] for r in result)}"
                )

        df = pd.DataFrame(rows)

        assert len(df) == 1800

        replay.verify_pairing(df)

    finally:

        replay.choose_action = original_choose

        replay.CONTROLLERS = (
            original_controllers
        )

        replay.HARD_CONSTRAINT_CONTROLLERS = (
            original_hard
        )

    df.to_csv(
        OUTPUT_DIR / "step_results.csv",
        index=False
    )

    summary = pd.DataFrame({

        name: replay.summarize(
            df[df["controller"] == name]
        )

        for name in CONTROLLERS

    }).T

    summary.index.name = "controller"

    summary.to_csv(
        OUTPUT_DIR / "controller_summary.csv"
    )

    sequence_rows = []

    for (controller, sequence), group in (
        df.groupby(
            ["controller", "sequence"]
        )
    ):

        row = replay.summarize(group)

        row["controller"] = controller

        row["sequence"] = sequence

        sequence_rows.append(row)

    sequence_summary = pd.DataFrame(
        sequence_rows
    ).set_index(
        ["controller", "sequence"]
    )

    sequence_summary.to_csv(
        OUTPUT_DIR / "sequence_summary.csv"
    )

    stable_rows = df[
        df["controller"] == "Stable_Hybrid_PPO"
    ]

    reasons = stable_rows[
        "hybrid_reason"
    ].value_counts()

    reasons.to_csv(
        OUTPUT_DIR / "decision_reasons.csv"
    )

    baseline = summary.loc["Hybrid_PPO"]

    stable = summary.loc["Stable_Hybrid_PPO"]

    comparison = {
        "minimum_dwell_seconds":
            MIN_DWELL_SECONDS,

        "minimum_reward_improvement":
            MIN_REWARD_IMPROVEMENT,

        "original_switches":
            int(baseline["total_switches"]),

        "stabilized_switches":
            int(stable["total_switches"]),

        "switch_reduction_pct":
            float(
                100 * (
                    1 - stable["total_switches"]
                    / baseline["total_switches"]
                )
            ),

        "energy_difference_wh":
            float(
                stable["energy_wh"]
                - baseline["energy_wh"]
            ),

        "energy_change_pct":
            float(
                100 * (
                    stable["energy_wh"]
                    / baseline["energy_wh"] - 1
                )
            ),

        "discomfort_difference_c":
            float(
                stable["weighted_discomfort_c"]
                - baseline["weighted_discomfort_c"]
            ),

        "feasibility_pct":
            float(stable["feasibility_pct"]),

        "occupant_service_pct":
            float(stable["occupant_service_pct"])
    }

    assert np.isclose(
        stable["feasibility_pct"],
        100
    )

    assert np.isclose(
        stable["occupant_service_pct"],
        100
    )

    with open(
        OUTPUT_DIR / "stability_comparison.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            comparison,
            file,
            indent=4
        )

    columns = [
        "energy_wh",
        "energy_reduction_pct",
        "feasibility_pct",
        "occupant_service_pct",
        "weighted_discomfort_c",
        "total_switches",
        "mean_decision_ms"
    ]

    print("\n" + "=" * 75)
    print("HYBRID STABILITY PERFORMANCE")
    print("=" * 75)

    print(
        summary[columns]
        .round(4)
        .to_string()
    )

    print("\n" + "=" * 75)
    print("SEQUENCE-SPECIFIC STABILITY")
    print("=" * 75)

    print(
        sequence_summary[columns]
        .round(4)
        .to_string()
    )

    print("\nSTABILIZED DECISION REASONS")

    print(reasons.to_string())

    print("\nSTABILITY COMPARISON")

    for key, value in comparison.items():

        if isinstance(value, float):

            print(f"{key}: {value:.4f}")

        else:

            print(f"{key}: {value}")

    print(
        "\nEvaluation duration:",
        round(time.perf_counter() - start, 2),
        "seconds"
    )

    print("Results saved to:", OUTPUT_DIR)

    print(
        "\nHYBRID STABILITY EVALUATION COMPLETED"
    )


if __name__ == "__main__":
    main()
