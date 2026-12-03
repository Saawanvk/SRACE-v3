"""
SRACE-v3 independent PPO checkpoint evaluation.

Eight controllers, seven scenarios, twenty unseen
episode seeds per scenario.

All controllers use the original SRACE environment
and common evaluation reward.
"""

import time
import hashlib
import json

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import torch

from stable_baselines3 import PPO

from ml.gym_env import SRACEEnv
from ml.reward import REWARD_WEIGHTS


ROOT = Path(__file__).resolve().parents[1]

MODEL_ROOT = ROOT / "models/srace_v3"

EXTENDED = MODEL_ROOT / "extended_energy2_seed42"

PRELIMINARY = MODEL_ROOT / "balanced_energy2_seed42"

OUTPUT_DIR = ROOT / "runs/ppo/independent_evaluation"

SCENARIOS = [
    "empty",
    "sparse",
    "full",
    "stable",
    "arrivals",
    "departures",
    "dynamic"
]

SEEDS = list(range(500001, 500021))

MODEL_PATHS = {
    "PPO_Preliminary":
        PRELIMINARY / "final_model.zip",

    "PPO_Best_Service":
        EXTENDED / "best_service_model.zip",

    "PPO_Best_Reward":
        EXTENDED / "best_reward_model.zip",

    "PPO_Balanced":
        EXTENDED / "checkpoints/ppo_358400_steps.zip",

    "PPO_Final":
        EXTENDED / "final_model.zip"
}

CONTROLLERS = [
    "All_ON",
    "All_OFF",
    "Random",
    *MODEL_PATHS.keys()
]

MODELS = {}


def array_hash(*arrays):

    digest = hashlib.sha256()

    for array in arrays:

        digest.update(
            np.ascontiguousarray(array).tobytes()
        )

    return digest.hexdigest()


def choose_action(controller, env, obs, rng):

    if controller == "All_ON":

        return np.ones(
            env.n_appliances,
            dtype=np.int8
        )

    if controller == "All_OFF":

        return np.zeros(
            env.n_appliances,
            dtype=np.int8
        )

    if controller == "Random":

        return rng.integers(
            0, 2,
            size=env.n_appliances,
            dtype=np.int8
        )

    action, _ = MODELS[controller].predict(
        obs,
        deterministic=True
    )

    return np.asarray(action, dtype=np.int8)


def evaluate_episode(controller, scenario, seed):

    env = SRACEEnv(scenario=scenario)

    rng = np.random.default_rng(seed + 900000)

    obs, _ = env.reset(seed=seed)

    initial_hash = array_hash(obs)

    occupancy_history = []

    total_reward = 0.0
    total_energy = 0.0
    total_switches = 0

    occupied_steps = 0
    feasible_steps = 0

    person_steps = 0
    served_person_steps = 0.0

    zone_steps = 0
    served_zone_steps = 0

    discomfort_sum = 0.0
    effective_temp_sum = 0.0
    actual_temp_sum = 0.0
    co2_sum = 0.0

    max_co2 = 0.0
    ventilation_warning_steps = 0

    empty_steps = 0
    empty_energy = 0.0
    empty_all_off_steps = 0

    airflow_failure_steps = 0
    lighting_failure_steps = 0

    decision_times = []

    action_patterns = set()

    steps = 0
    done = False

    try:

        while not done:

            start = time.perf_counter_ns()

            action = choose_action(
                controller,
                env,
                obs,
                rng
            )

            elapsed = (
                time.perf_counter_ns() - start
            ) / 1e6

            decision_times.append(elapsed)

            assert env.action_space.contains(action)

            action_patterns.add(
                tuple(action.tolist())
            )

            (
                obs,
                reward,
                terminated,
                truncated,
                info
            ) = env.step(action)

            done = terminated or truncated

            steps += 1

            total_reward += reward
            total_energy += info["energy_wh"]
            total_switches += info["switches"]

            occupancy = np.asarray(
                info["occupancy"]
            )

            occupancy_history.append(
                occupancy.copy()
            )

            people = int(info["total_people"])

            occupied = occupancy > 0

            if people > 0:

                occupied_steps += 1

                feasible_steps += int(
                    info["feasible"]
                )

                person_steps += people

                served_person_steps += (
                    people
                    * info["occupant_service_fraction"]
                )

                zone_steps += info["n_occupied"]

                served_zone_steps += info["n_served"]

                discomfort_sum += (
                    people
                    * info["weighted_discomfort_c"]
                )

                effective_temp_sum += float(
                    np.dot(
                        occupancy,
                        info["effective_temps"]
                    )
                )

                actual_temp_sum += float(
                    np.dot(
                        occupancy,
                        info["actual_temps"]
                    )
                )

                co2_sum += float(
                    np.dot(
                        occupancy,
                        info["co2"]
                    )
                )

                max_co2 = max(
                    max_co2,
                    float(
                        info["max_occupied_co2"]
                    )
                )

                ventilation_warning_steps += int(
                    info["ventilation_warning"]
                )

                airflow_failure_steps += int(
                    np.any(
                        np.asarray(
                            info["airflow"]
                        )[occupied]
                        <
                        env.comfort_targets[
                            "min_airflow"
                        ] - 1e-8
                    )
                )

                lighting_failure_steps += int(
                    np.any(
                        np.asarray(
                            info["lux"]
                        )[occupied]
                        <
                        env.comfort_targets[
                            "target_lux"
                        ] - 1e-8
                    )
                )

            else:

                empty_steps += 1

                empty_energy += info["energy_wh"]

                empty_all_off_steps += int(
                    not np.any(action)
                )

        assert steps == 360

        baseline_energy = (
            env.max_power * steps * 5.0 / 3600.0
        )

        assert np.isclose(baseline_energy, 345.0)

        assert (
            0 <= total_energy
            <= baseline_energy + 1e-6
        )

        return {
            "controller": controller,
            "scenario": scenario,
            "seed": seed,
            "steps": steps,

            "initial_hash": initial_hash,

            "trajectory_hash": array_hash(
                np.asarray(occupancy_history)
            ),

            "episode_reward": total_reward,

            "energy_wh": total_energy,

            "mean_power_w":
                total_energy / (steps * 5 / 3600),

            "energy_reduction_pct":
                100 * (
                    1 - total_energy / baseline_energy
                ),

            "switches": total_switches,

            "occupied_steps": occupied_steps,
            "feasible_steps": feasible_steps,

            "person_steps": person_steps,

            "served_person_steps":
                served_person_steps,

            "zone_steps": zone_steps,

            "served_zone_steps":
                served_zone_steps,

            "discomfort_sum": discomfort_sum,

            "effective_temp_sum":
                effective_temp_sum,

            "actual_temp_sum": actual_temp_sum,

            "co2_sum": co2_sum,

            "max_occupied_co2_ppm":
                max_co2 if occupied_steps else np.nan,

            "ventilation_warning_steps":
                ventilation_warning_steps,

            "airflow_failure_steps":
                airflow_failure_steps,

            "lighting_failure_steps":
                lighting_failure_steps,

            "empty_steps": empty_steps,

            "empty_energy_wh": empty_energy,

            "empty_all_off_steps":
                empty_all_off_steps,

            "unique_action_patterns":
                len(action_patterns),

            "mean_decision_ms":
                float(np.mean(decision_times)),

            "median_decision_ms":
                float(np.median(decision_times)),

            "p95_decision_ms":
                float(
                    np.percentile(decision_times, 95)
                )
        }

    finally:

        env.close()


def safe_ratio(numerator, denominator):

    if denominator == 0:

        return np.nan

    return numerator / denominator


def summarize(group):

    occupied = group["occupied_steps"].sum()

    people = group["person_steps"].sum()

    zones = group["zone_steps"].sum()

    empty = group["empty_steps"].sum()

    return pd.Series({

        "episodes": len(group),

        "mean_reward":
            group["episode_reward"].mean(),

        "std_reward":
            group["episode_reward"].std(),

        "mean_energy_wh":
            group["energy_wh"].mean(),

        "std_energy_wh":
            group["energy_wh"].std(),

        "mean_power_w":
            group["mean_power_w"].mean(),

        "energy_reduction_pct":
            group["energy_reduction_pct"].mean(),

        "feasibility_pct":
            100 * safe_ratio(
                group["feasible_steps"].sum(),
                occupied
            ),

        "occupant_service_pct":
            100 * safe_ratio(
                group["served_person_steps"].sum(),
                people
            ),

        "zone_service_pct":
            100 * safe_ratio(
                group["served_zone_steps"].sum(),
                zones
            ),

        "weighted_discomfort_c":
            safe_ratio(
                group["discomfort_sum"].sum(),
                people
            ),

        "weighted_effective_temp_c":
            safe_ratio(
                group["effective_temp_sum"].sum(),
                people
            ),

        "weighted_actual_temp_c":
            safe_ratio(
                group["actual_temp_sum"].sum(),
                people
            ),

        "weighted_co2_ppm":
            safe_ratio(
                group["co2_sum"].sum(),
                people
            ),

        "max_occupied_co2_ppm":
            group["max_occupied_co2_ppm"].max(),

        "ventilation_warning_pct":
            100 * safe_ratio(
                group[
                    "ventilation_warning_steps"
                ].sum(),
                occupied
            ),

        "airflow_failure_pct":
            100 * safe_ratio(
                group[
                    "airflow_failure_steps"
                ].sum(),
                occupied
            ),

        "lighting_failure_pct":
            100 * safe_ratio(
                group[
                    "lighting_failure_steps"
                ].sum(),
                occupied
            ),

        "mean_switches":
            group["switches"].mean(),

        "empty_mean_power_w":
            safe_ratio(
                group["empty_energy_wh"].sum(),
                empty * 5.0 / 3600.0
            ),

        "empty_shutdown_pct":
            100 * safe_ratio(
                group["empty_all_off_steps"].sum(),
                empty
            ),

        "mean_unique_action_patterns":
            group["unique_action_patterns"].mean(),

        "mean_decision_ms":
            group["mean_decision_ms"].mean(),

        "mean_episode_median_decision_ms":
            group["median_decision_ms"].mean(),

        "mean_episode_p95_decision_ms":
            group["p95_decision_ms"].mean()
    })


def verify_pairing(df):

    for (scenario, seed), group in df.groupby(
        ["scenario", "seed"]
    ):

        assert len(group) == len(CONTROLLERS)

        assert group["initial_hash"].nunique() == 1

        assert group["trajectory_hash"].nunique() == 1

        assert group["person_steps"].nunique() == 1

        assert group["occupied_steps"].nunique() == 1

        assert group["zone_steps"].nunique() == 1

        assert group["empty_steps"].nunique() == 1

        np.testing.assert_allclose(
            group["actual_temp_sum"],
            group["actual_temp_sum"].iloc[0]
        )

        np.testing.assert_allclose(
            group["co2_sum"],
            group["co2_sum"].iloc[0]
        )

    print(
        "[PASS] All controllers encountered "
        "identical paired occupancy trajectories "
        "and initial conditions."
    )


def create_plots(summary, scenario_summary):

    metrics = [
        (
            "mean_energy_wh",
            "Mean energy consumption (Wh)",
            "energy_comparison.png"
        ),
        (
            "energy_reduction_pct",
            "Energy reduction (%)",
            "energy_savings.png"
        ),
        (
            "feasibility_pct",
            "Occupied-step feasibility (%)",
            "feasibility.png"
        ),
        (
            "occupant_service_pct",
            "Occupant service (%)",
            "occupant_service.png"
        ),
        (
            "weighted_discomfort_c",
            "Weighted thermal discomfort (C)",
            "thermal_discomfort.png"
        ),
        (
            "mean_switches",
            "Mean appliance switches",
            "switching.png"
        ),
        (
            "empty_mean_power_w",
            "Mean empty-room power (W)",
            "empty_room_power.png"
        ),
        (
            "mean_decision_ms",
            "Mean decision latency (ms)",
            "decision_latency.png"
        )
    ]

    for metric, ylabel, filename in metrics:

        fig, ax = plt.subplots(figsize=(12, 6))

        ax.bar(
            summary.index,
            summary[metric]
        )

        ax.set_ylabel(ylabel)

        ax.set_title(
            "SRACE-v3 Independent Evaluation"
        )

        ax.tick_params(
            axis="x",
            rotation=35
        )

        ax.grid(
            axis="y",
            alpha=0.25
        )

        fig.tight_layout()

        fig.savefig(
            OUTPUT_DIR / filename,
            dpi=200
        )

        plt.close(fig)

    pivot = scenario_summary[
        "mean_energy_wh"
    ].unstack("controller")

    pivot = pivot.reindex(
        index=SCENARIOS,
        columns=CONTROLLERS
    )

    ax = pivot.plot(
        kind="bar",
        figsize=(15, 7)
    )

    ax.set_ylabel("Mean energy (Wh)")

    ax.set_title(
        "Energy Consumption by Occupancy Scenario"
    )

    ax.legend(
        fontsize=8,
        ncol=2
    )

    ax.figure.tight_layout()

    ax.figure.savefig(
        OUTPUT_DIR / "scenario_energy.png",
        dpi=200
    )

    plt.close(ax.figure)


def main():

    torch.set_num_threads(2)

    print("=" * 75)
    print("SRACE-v3 INDEPENDENT PPO EVALUATION")
    print("=" * 75)

    for name, path in MODEL_PATHS.items():

        if not path.is_file():

            raise FileNotFoundError(path)

        MODELS[name] = PPO.load(
            str(path),
            device="cpu"
        )

        assert (
            MODELS[name].observation_space.shape
            == (42,)
        )

        assert (
            MODELS[name].action_space.shape
            == (12,)
        )

        print(f"[PASS] Loaded {name}")

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=False
    )

    metadata = {
        "controllers": CONTROLLERS,
        "scenarios": SCENARIOS,
        "seeds": SEEDS,
        "reward_weights": REWARD_WEIGHTS,
        "episode_steps": 360,
        "tick_seconds": 5,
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

                row = evaluate_episode(
                    controller,
                    scenario,
                    seed
                )

                rows.append(row)

                print(
                    f"[{len(rows):04d}/{total}] "
                    f"{controller:18s} | "
                    f"{scenario:10s} | "
                    f"Seed {seed} | "
                    f"Energy {row['energy_wh']:7.2f} Wh",
                    flush=True
                )

            # Preserve partial results after each scenario.

            pd.DataFrame(rows).to_csv(
                OUTPUT_DIR / "partial_results.csv",
                index=False
            )

    df = pd.DataFrame(rows)

    assert len(df) == 1120

    assert df["steps"].sum() == 403200

    verify_pairing(df)

    df.to_csv(
        OUTPUT_DIR / "episode_results.csv",
        index=False
    )

    summary = pd.DataFrame({

        controller: summarize(
            df[df["controller"] == controller]
        )

        for controller in CONTROLLERS

    }).T

    summary.index.name = "controller"

    scenario_rows = []

    for (controller, scenario), group in df.groupby(
        ["controller", "scenario"]
    ):

        row = summarize(group).to_dict()

        row["controller"] = controller

        row["scenario"] = scenario

        scenario_rows.append(row)

    scenario_summary = pd.DataFrame(
        scenario_rows
    ).set_index(
        ["controller", "scenario"]
    )

    summary.to_csv(
        OUTPUT_DIR / "controller_summary.csv"
    )

    scenario_summary.to_csv(
        OUTPUT_DIR / "scenario_summary.csv"
    )

    # Paired differences against All ON and preliminary PPO.

    paired = df.pivot(
        index=["scenario", "seed"],
        columns="controller",
        values="energy_wh"
    )

    differences = []

    for controller in CONTROLLERS:

        for baseline in [
            "All_ON",
            "PPO_Preliminary"
        ]:

            if controller == baseline:

                continue

            delta = (
                paired[baseline]
                - paired[controller]
            )

            differences.append({
                "controller": controller,
                "baseline": baseline,
                "paired_episodes": len(delta),
                "mean_energy_saved_wh": delta.mean(),
                "std_energy_saved_wh": delta.std(),
                "median_energy_saved_wh": delta.median(),
                "min_energy_saved_wh": delta.min(),
                "max_energy_saved_wh": delta.max(),
                "episodes_with_lower_energy":
                    int((delta > 1e-8).sum())
            })

    pd.DataFrame(differences).to_csv(
        OUTPUT_DIR / "paired_energy_comparison.csv",
        index=False
    )

    create_plots(summary, scenario_summary)

    columns = [
        "mean_reward",
        "mean_energy_wh",
        "energy_reduction_pct",
        "feasibility_pct",
        "occupant_service_pct",
        "weighted_discomfort_c",
        "mean_switches",
        "empty_mean_power_w",
        "empty_shutdown_pct"
    ]

    print("\n" + "=" * 75)
    print("INDEPENDENT CONTROLLER PERFORMANCE SUMMARY")
    print("=" * 75)

    print(
        summary[columns]
        .round(4)
        .to_string()
    )

    print("\n" + "=" * 75)
    print("EMPTY SCENARIO PERFORMANCE")
    print("=" * 75)

    print(
        scenario_summary.xs(
            "empty",
            level="scenario"
        )[
            [
                "mean_energy_wh",
                "mean_power_w",
                "mean_switches",
                "empty_shutdown_pct"
            ]
        ].round(4).to_string()
    )

    print("\n" + "=" * 75)
    print("PPO SCENARIO PERFORMANCE")
    print("=" * 75)

    print(
        scenario_summary.loc[
            list(MODEL_PATHS.keys())
        ][
            [
                "mean_energy_wh",
                "energy_reduction_pct",
                "feasibility_pct",
                "occupant_service_pct",
                "weighted_discomfort_c",
                "mean_switches"
            ]
        ].round(4).to_string()
    )

    print("\n" + "=" * 75)
    print("ENVIRONMENTAL AND INFERENCE METRICS")
    print("=" * 75)

    print(
        summary[
            [
                "weighted_co2_ppm",
                "max_occupied_co2_ppm",
                "ventilation_warning_pct",
                "airflow_failure_pct",
                "lighting_failure_pct",
                "mean_decision_ms",
                "mean_episode_p95_decision_ms"
            ]
        ].round(4).to_string()
    )

    print("\nTotal controllers:", len(CONTROLLERS))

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

    print("\nINDEPENDENT PPO EVALUATION COMPLETED")


if __name__ == "__main__":

    main()
