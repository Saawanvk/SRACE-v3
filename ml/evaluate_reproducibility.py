"""
SRACE-v3 multi-seed PPO reproducibility evaluation.

Compare independently trained PPO policies at an
identical training budget using paired unseen episodes.
"""

import json
import time

import numpy as np
import pandas as pd
import torch

from stable_baselines3 import PPO

from ml import evaluate_ppo_independent as evaluator


ROOT = evaluator.ROOT

MODEL_ROOT = ROOT / "models/srace_v3"

OUTPUT_DIR = (
    ROOT / "runs/ppo/reproducibility_evaluation"
)

MODEL_PATHS = {
    "Seed_42":
        MODEL_ROOT
        / "extended_energy2_seed42"
        / "checkpoints/ppo_358400_steps.zip",

    "Seed_123":
        MODEL_ROOT
        / "reproducibility_energy2_seed123"
        / "final_model.zip",

    "Seed_456":
        MODEL_ROOT
        / "reproducibility_energy2_seed456"
        / "final_model.zip"
}

CONTROLLERS = list(MODEL_PATHS.keys())

SCENARIOS = evaluator.SCENARIOS

SEEDS = list(range(600001, 600021))

METRICS = [
    "mean_reward",
    "mean_energy_wh",
    "energy_reduction_pct",
    "feasibility_pct",
    "occupant_service_pct",
    "zone_service_pct",
    "weighted_discomfort_c",
    "mean_switches",
    "empty_mean_power_w",
    "empty_shutdown_pct",
    "mean_decision_ms"
]


def main():

    torch.set_num_threads(2)

    print("=" * 70)
    print("SRACE-v3 MULTI-SEED REPRODUCIBILITY")
    print("=" * 70)

    for name, path in MODEL_PATHS.items():

        if not path.is_file():
            raise FileNotFoundError(path)

        model = PPO.load(
            str(path),
            device="cpu"
        )

        assert model.observation_space.shape == (42,)
        assert model.action_space.shape == (12,)
        assert model.num_timesteps == 358400

        evaluator.MODELS[name] = model

        print(
            f"[PASS] {name}: "
            f"{model.num_timesteps} timesteps"
        )

    evaluator.CONTROLLERS = CONTROLLERS

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=False
    )

    metadata = {
        "training_seeds": [42, 123, 456],
        "training_timesteps": 358400,
        "evaluation_seeds": SEEDS,
        "scenarios": SCENARIOS,
        "reward_weights": evaluator.REWARD_WEIGHTS,
        "model_paths": {
            name: str(path)
            for name, path in MODEL_PATHS.items()
        }
    }

    with open(
        OUTPUT_DIR / "evaluation_config.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(metadata, file, indent=4)

    rows = []

    total = (
        len(CONTROLLERS)
        * len(SCENARIOS)
        * len(SEEDS)
    )

    start = time.perf_counter()

    for controller in CONTROLLERS:

        for scenario in SCENARIOS:

            for seed in SEEDS:

                row = evaluator.evaluate_episode(
                    controller,
                    scenario,
                    seed
                )

                rows.append(row)

                print(
                    f"[{len(rows):03d}/{total}] "
                    f"{controller:10s} | "
                    f"{scenario:10s} | "
                    f"Seed {seed} | "
                    f"Energy {row['energy_wh']:.2f} Wh",
                    flush=True
                )

            pd.DataFrame(rows).to_csv(
                OUTPUT_DIR / "partial_results.csv",
                index=False
            )

    df = pd.DataFrame(rows)

    assert len(df) == 420
    assert df["steps"].sum() == 151200

    evaluator.verify_pairing(df)

    df.to_csv(
        OUTPUT_DIR / "episode_results.csv",
        index=False
    )

    summary = pd.DataFrame({

        controller: evaluator.summarize(
            df[df["controller"] == controller]
        )

        for controller in CONTROLLERS

    }).T

    summary.index.name = "training_seed"

    summary.to_csv(
        OUTPUT_DIR / "seed_summary.csv"
    )

    reproducibility = pd.DataFrame({

        "mean": summary[METRICS].mean(),

        "std": summary[METRICS].std(ddof=1),

        "minimum": summary[METRICS].min(),

        "maximum": summary[METRICS].max()

    })

    reproducibility.to_csv(
        OUTPUT_DIR / "reproducibility_summary.csv"
    )

    scenario_rows = []

    for (controller, scenario), group in df.groupby(
        ["controller", "scenario"]
    ):

        row = evaluator.summarize(group).to_dict()

        row["training_seed"] = controller
        row["scenario"] = scenario

        scenario_rows.append(row)

    scenario_summary = pd.DataFrame(
        scenario_rows
    ).set_index(
        ["training_seed", "scenario"]
    )

    scenario_summary.to_csv(
        OUTPUT_DIR / "scenario_summary.csv"
    )

    print("\n" + "=" * 70)
    print("INDEPENDENT TRAINING-SEED COMPARISON")
    print("=" * 70)

    print(
        summary[METRICS]
        .round(4)
        .to_string()
    )

    print("\n" + "=" * 70)
    print("CROSS-SEED MEAN AND STANDARD DEVIATION")
    print("=" * 70)

    print(
        reproducibility
        .round(4)
        .to_string()
    )

    print("\n" + "=" * 70)
    print("SCENARIO-SPECIFIC REPRODUCIBILITY")
    print("=" * 70)

    print(
        scenario_summary[
            [
                "energy_reduction_pct",
                "feasibility_pct",
                "occupant_service_pct",
                "mean_switches",
                "empty_shutdown_pct"
            ]
        ].round(4).to_string()
    )

    print("\nTotal models:", len(CONTROLLERS))

    print("Total episodes:", len(df))

    print(
        "Total simulation steps:",
        int(df["steps"].sum())
    )

    print(
        "Evaluation duration:",
        round(time.perf_counter() - start, 2),
        "seconds"
    )

    print("Results saved to:", OUTPUT_DIR)

    print("\nMULTI-SEED REPRODUCIBILITY COMPLETED")


if __name__ == "__main__":
    main()
