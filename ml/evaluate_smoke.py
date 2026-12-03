"""
SRACE-v3 PPO smoke-test evaluation.

Compares trained checkpoints and basic controllers
under identical synthetic occupancy trajectories.
"""

import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from stable_baselines3 import PPO

from ml.gym_env import SRACEEnv


ROOT = Path(__file__).resolve().parents[1]

MODEL_DIR = (
    ROOT / "models/srace_v3/smoke_test_seed42"
)

OUTPUT_DIR = (
    ROOT / "runs/ppo/smoke_test_seed42/diagnostics"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

SCENARIOS = [
    "empty",
    "sparse",
    "full",
    "stable",
    "arrivals",
    "departures",
    "dynamic"
]

SEEDS = [
    200001,
    200002,
    200003,
    200004,
    200005
]

torch.set_num_threads(2)

models = {
    "PPO_Best": PPO.load(
        str(MODEL_DIR / "best_model/best_model.zip"),
        device="cpu"
    ),
    "PPO_Final": PPO.load(
        str(MODEL_DIR / "final_model.zip"),
        device="cpu"
    )
}

CONTROLLERS = [
    "All_ON",
    "All_OFF",
    "Random",
    "PPO_Best",
    "PPO_Final"
]

rows = []


def evaluate_episode(controller, scenario, seed):

    env = SRACEEnv(scenario=scenario)

    obs, _ = env.reset(seed=seed)

    rng = np.random.default_rng(seed + 900000)

    total_reward = 0.0
    total_energy = 0.0
    total_switches = 0

    occupied_steps = 0
    feasible_steps = 0

    total_person_steps = 0
    served_person_steps = 0.0

    total_zone_steps = 0
    served_zone_steps = 0

    discomfort_sum = 0.0

    ventilation_warning_steps = 0

    decision_times = []

    done = False
    steps = 0

    try:

        while not done:

            start = time.perf_counter()

            if controller == "All_ON":

                action = np.ones(
                    env.n_appliances,
                    dtype=np.int8
                )

            elif controller == "All_OFF":

                action = np.zeros(
                    env.n_appliances,
                    dtype=np.int8
                )

            elif controller == "Random":

                action = rng.integers(
                    0, 2,
                    size=env.n_appliances,
                    dtype=np.int8
                )

            else:

                action, _ = models[
                    controller
                ].predict(
                    obs,
                    deterministic=True
                )

            elapsed = (
                time.perf_counter() - start
            ) * 1000.0

            decision_times.append(elapsed)

            obs, reward, terminated, truncated, info = (
                env.step(action)
            )

            done = terminated or truncated

            steps += 1

            total_reward += reward

            total_energy += info["energy_wh"]

            total_switches += info["switches"]

            people = info["total_people"]

            if people > 0:

                occupied_steps += 1

                feasible_steps += int(
                    info["feasible"]
                )

                total_person_steps += people

                served_person_steps += (
                    people
                    * info["occupant_service_fraction"]
                )

                total_zone_steps += (
                    info["n_occupied"]
                )

                served_zone_steps += (
                    info["n_served"]
                )

                discomfort_sum += (
                    people
                    * info["weighted_discomfort_c"]
                )

                ventilation_warning_steps += int(
                    info["ventilation_warning"]
                )

        baseline_energy = (
            env.max_power
            * steps
            * 5.0 / 3600.0
        )

        return {
            "controller": controller,
            "scenario": scenario,
            "seed": seed,
            "steps": steps,
            "episode_reward": total_reward,
            "mean_step_reward": total_reward / steps,
            "energy_wh": total_energy,
            "energy_reduction_pct": (
                1.0 - total_energy / baseline_energy
            ) * 100.0,
            "switches": total_switches,
            "occupied_steps": occupied_steps,
            "feasible_occupied_steps": feasible_steps,
            "person_steps": total_person_steps,
            "served_person_steps": served_person_steps,
            "zone_steps": total_zone_steps,
            "served_zone_steps": served_zone_steps,
            "discomfort_sum": discomfort_sum,
            "feasibility_pct": (
                100.0 * feasible_steps / occupied_steps
                if occupied_steps else np.nan
            ),
            "occupant_service_pct": (
                100.0 * served_person_steps
                / total_person_steps
                if total_person_steps else np.nan
            ),
            "zone_service_pct": (
                100.0 * served_zone_steps
                / total_zone_steps
                if total_zone_steps else np.nan
            ),
            "weighted_discomfort_c": (
                discomfort_sum / total_person_steps
                if total_person_steps else np.nan
            ),
            "ventilation_warning_steps":
                ventilation_warning_steps,
            "mean_decision_ms": float(
                np.mean(decision_times)
            ),
            "median_decision_ms": float(
                np.median(decision_times)
            )
        }

    finally:

        env.close()


print("=" * 70)
print("SRACE-v3 PPO SMOKE-TEST EVALUATION")
print("=" * 70)

total = (
    len(CONTROLLERS)
    * len(SCENARIOS)
    * len(SEEDS)
)

completed = 0

for controller in CONTROLLERS:

    for scenario in SCENARIOS:

        for seed in SEEDS:

            row = evaluate_episode(
                controller,
                scenario,
                seed
            )

            rows.append(row)

            completed += 1

            print(
                f"[{completed:03d}/{total}] "
                f"{controller:10s} | "
                f"{scenario:10s} | "
                f"Reward: {row['episode_reward']:9.2f} | "
                f"Energy: {row['energy_wh']:7.2f} Wh",
                flush=True
            )


df = pd.DataFrame(rows)

assert len(df) == total

df.to_csv(
    OUTPUT_DIR / "episode_results.csv",
    index=False
)


summary = df.groupby("controller").agg(
    episodes=("episode_reward", "size"),
    mean_reward=("episode_reward", "mean"),
    std_reward=("episode_reward", "std"),
    mean_energy_wh=("energy_wh", "mean"),
    mean_reduction_pct=("energy_reduction_pct", "mean"),
    mean_switches=("switches", "mean"),
    occupied_steps=("occupied_steps", "sum"),
    feasible_steps=("feasible_occupied_steps", "sum"),
    person_steps=("person_steps", "sum"),
    served_person_steps=("served_person_steps", "sum"),
    zone_steps=("zone_steps", "sum"),
    served_zone_steps=("served_zone_steps", "sum"),
    discomfort_sum=("discomfort_sum", "sum"),
    mean_decision_ms=("mean_decision_ms", "mean")
)

summary["feasibility_pct"] = (
    100.0 * summary["feasible_steps"]
    / summary["occupied_steps"]
)

summary["occupant_service_pct"] = (
    100.0 * summary["served_person_steps"]
    / summary["person_steps"]
)

summary["zone_service_pct"] = (
    100.0 * summary["served_zone_steps"]
    / summary["zone_steps"]
)

summary["weighted_discomfort_c"] = (
    summary["discomfort_sum"]
    / summary["person_steps"]
)

summary = summary.reindex(CONTROLLERS)

summary.to_csv(
    OUTPUT_DIR / "controller_summary.csv"
)


scenario_summary = df.groupby(
    ["controller", "scenario"]
).agg(
    mean_reward=("episode_reward", "mean"),
    mean_energy_wh=("energy_wh", "mean"),
    mean_reduction_pct=("energy_reduction_pct", "mean"),
    mean_feasibility_pct=("feasibility_pct", "mean"),
    mean_occupant_service_pct=(
        "occupant_service_pct", "mean"
    ),
    mean_discomfort_c=(
        "weighted_discomfort_c", "mean"
    ),
    mean_switches=("switches", "mean")
)

scenario_summary.to_csv(
    OUTPUT_DIR / "scenario_summary.csv"
)


print("\n" + "=" * 70)
print("CONTROLLER PERFORMANCE SUMMARY")
print("=" * 70)

columns = [
    "mean_reward",
    "mean_energy_wh",
    "mean_reduction_pct",
    "feasibility_pct",
    "occupant_service_pct",
    "weighted_discomfort_c",
    "mean_switches"
]

print(
    summary[columns]
    .round(4)
    .to_string()
)

print("\n" + "=" * 70)
print("PPO SCENARIO PERFORMANCE")
print("=" * 70)

print(
    scenario_summary.loc[
        ["PPO_Best", "PPO_Final"]
    ].round(4).to_string()
)

print("\nTotal episodes:", len(df))
print("Total evaluation steps:", int(df["steps"].sum()))
print("Results saved to:", OUTPUT_DIR)

print("\nSMOKE-TEST EVALUATION COMPLETED")
