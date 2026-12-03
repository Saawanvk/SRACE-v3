"""
SRACE-v3 comprehensive sequential controller benchmark.

Ten controllers evaluated on identical unseen
occupancy trajectories and environmental conditions.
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

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from stable_baselines3 import PPO

from ml.gym_env import SRACEEnv
from ml.reward import REWARD_WEIGHTS

from ml import evaluate_ppo_independent as evaluator

from core.coverage import CoverageResult

from optimizer.greedy_solver import solve_greedy
from optimizer.ilp_solver import solve_ilp
from optimizer.ga_solver import solve_ga
from optimizer.exhaustive_solver import solve_exhaustive

from optimizer.sequential_controller import (
    SequentialController
)


ROOT = evaluator.ROOT

OUTPUT_DIR = (
    ROOT / "runs/benchmarks/sequential_controllers"
)

MODEL_PATH = (
    ROOT
    / "models/srace_v3/extended_energy2_seed42"
    / "checkpoints/ppo_358400_steps.zip"
)

CONTROLLERS = [
    "All_ON",
    "All_OFF",
    "Greedy",
    "ILP",
    "GA",
    "Exact",
    "Reward_Matched",
    "Constrained_Reward",
    "PPO",
    "Hybrid_PPO"
]

SCENARIOS = list(evaluator.SCENARIOS)

SEEDS = list(range(800001, 800021))

CLASSICAL_SOLVERS = {
    "Greedy": solve_greedy,
    "ILP": solve_ilp,
    "GA": solve_ga,
    "Exact": solve_exhaustive
}

HARD_CONSTRAINT_CONTROLLERS = [
    "All_ON",
    "Greedy",
    "ILP",
    "GA",
    "Exact",
    "Constrained_Reward",
    "Hybrid_PPO"
]


class BenchmarkController:

    def __init__(self, env, model):

        self.model = model

        self.engine = SequentialController(env)

        self.cache = {}

        self.pattern_weights = (
            2 ** np.arange(
                env.n_zones,
                dtype=np.int64
            )
        )

        self.preprocessing_rows = []

        self.reset_statistics()

        self.build_classical_cache(env)


    def reset_statistics(self):

        self.hybrid_steps = 0

        self.hybrid_accepted = 0

        self.hybrid_corrections = 0

        self.hybrid_empty_steps = 0

        self.hybrid_changed_actions = 0

        self.hybrid_corrected_bits = 0

        self.hybrid_power_delta_sum = 0.0

        self.hybrid_occupied_steps = 0

        self.hybrid_empty_overrides = 0


    def build_classical_cache(self, env):

        print("\nPRECOMPUTING CLASSICAL SOLUTIONS")

        for pattern in range(
            2 ** env.n_zones
        ):

            occupancy = np.array(
                [
                    (pattern >> i) & 1
                    for i in range(env.n_zones)
                ],
                dtype=np.int32
            )

            coverage = CoverageResult(
                env.cfg,
                env.airflow_matrix,
                np.zeros_like(
                    env.airflow_matrix
                ),
                np.zeros_like(
                    env.airflow_matrix
                ),
                env.lux_matrix,
                set(np.flatnonzero(occupancy))
            )

            exact_result = None

            for name, solver in (
                CLASSICAL_SOLVERS.items()
            ):

                start = time.perf_counter_ns()

                if name == "GA":

                    result = solver(
                        coverage,
                        pop_size=50,
                        n_generations=100,
                        seed=42,
                        verbose=False
                    )

                else:

                    result = solver(coverage)

                runtime_ms = (
                    time.perf_counter_ns()
                    - start
                ) / 1e6

                action = np.asarray(
                    result["states"],
                    dtype=np.int8
                )

                assert env.action_space.contains(
                    action
                )

                checked = coverage.evaluate(
                    action
                )

                if not checked["feasible"]:

                    raise RuntimeError(
                        f"{name} failed pattern "
                        f"{pattern}"
                    )

                self.cache[
                    (name, pattern)
                ] = action.copy()

                if name == "Exact":

                    exact_result = checked

                self.preprocessing_rows.append({
                    "controller": name,
                    "pattern": pattern,
                    "occupied_zones":
                        int(occupancy.sum()),
                    "power_w":
                        checked["total_watts"],
                    "runtime_ms": runtime_ms,
                    "feasible":
                        checked["feasible"]
                })

            assert exact_result is not None

            for name in CLASSICAL_SOLVERS:

                action = self.cache[
                    (name, pattern)
                ]

                power = float(
                    action @ env.appliance_watts
                )

                assert (
                    power
                    >= exact_result["total_watts"]
                    - 1e-8
                )

            print(
                f"[{pattern + 1:02d}/64] "
                f"Occupancy pattern {pattern:02d} "
                f"cached",
                flush=True
            )

        assert len(self.cache) == 256

        print(
            "[PASS] All 256 classical "
            "solutions cached"
        )


    def choose_action(
        self,
        controller,
        env,
        obs,
        rng
    ):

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

        if controller in CLASSICAL_SOLVERS:

            pattern = int(
                (env.zone_people > 0)
                @ self.pattern_weights
            )

            return self.cache[
                (controller, pattern)
            ].copy()

        if controller == "Reward_Matched":

            return self.engine.reward_matched(
                env,
                constrained=False
            )

        if controller == "Constrained_Reward":

            return self.engine.reward_matched(
                env,
                constrained=True
            )

        if controller in (
            "PPO",
            "Hybrid_PPO"
        ):

            proposed, _ = self.model.predict(
                obs,
                deterministic=True
            )

            proposed = np.asarray(
                proposed,
                dtype=np.int8
            )

            if controller == "PPO":

                return proposed

            action = self.engine.hybrid(
                env,
                proposed
            )

            decision = self.engine.last_decision

            self.hybrid_steps += 1

            reason = decision["reason"]

            if reason == "ppo_accepted":

                self.hybrid_accepted += 1

            elif reason == "optimizer_correction":

                self.hybrid_corrections += 1

            elif reason == "empty_shutdown":

                self.hybrid_empty_steps += 1

                self.hybrid_empty_overrides += int(
                    decision["action_changed"]
                )

            self.hybrid_occupied_steps += int(
                env.zone_people.sum() > 0
            )

            self.hybrid_changed_actions += int(
                decision["action_changed"]
            )

            self.hybrid_corrected_bits += (
                decision["corrected_bits"]
            )

            self.hybrid_power_delta_sum += (
                decision["final_power_w"]
                - decision["proposed_power_w"]
            )

            return action

        raise ValueError(
            f"Unknown controller: {controller}"
        )


    def statistics(self):

        return {
            "hybrid_steps":
                self.hybrid_steps,

            "hybrid_accepted":
                self.hybrid_accepted,

            "hybrid_corrections":
                self.hybrid_corrections,

            "hybrid_empty_steps":
                self.hybrid_empty_steps,

            "hybrid_changed_actions":
                self.hybrid_changed_actions,

            "hybrid_corrected_bits":
                self.hybrid_corrected_bits,

            "hybrid_power_delta_sum":
                self.hybrid_power_delta_sum,

            "hybrid_occupied_steps":
                self.hybrid_occupied_steps,

            "hybrid_empty_overrides":
                self.hybrid_empty_overrides
        }


def create_plots(summary, scenario_summary):

    plot_specs = [
        (
            "energy_reduction_pct",
            "Energy savings (%)",
            "energy_savings.png"
        ),
        (
            "mean_energy_wh",
            "Energy per episode (Wh)",
            "energy_consumption.png"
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
            "Mean switches per episode",
            "appliance_switches.png"
        ),
        (
            "mean_decision_ms",
            "Mean online decision time (ms)",
            "decision_latency.png"
        ),
        (
            "empty_shutdown_pct",
            "Empty-timestep shutdown (%)",
            "empty_shutdown.png"
        ),
        (
            "mean_reward",
            "Mean episode reward",
            "episode_reward.png"
        )
    ]

    for metric, ylabel, filename in plot_specs:

        fig, ax = plt.subplots(
            figsize=(12, 6)
        )

        values = summary[metric]

        ax.bar(
            values.index,
            values.values
        )

        ax.set_ylabel(ylabel)

        ax.set_title(
            "SRACE-v3 Sequential Benchmark"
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
            dpi=180
        )

        plt.close(fig)

    pivot = scenario_summary.reset_index().pivot(
        index="scenario",
        columns="controller",
        values="energy_reduction_pct"
    )

    pivot = pivot.reindex(
        index=SCENARIOS,
        columns=CONTROLLERS
    )

    ax = pivot.plot(
        kind="bar",
        figsize=(16, 8)
    )

    ax.set_ylabel(
        "Energy savings (%)"
    )

    ax.set_title(
        "Scenario-specific energy savings"
    )

    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.18),
        ncol=5
    )

    ax.figure.tight_layout()

    ax.figure.savefig(
        OUTPUT_DIR / "scenario_energy.png",
        dpi=180,
        bbox_inches="tight"
    )

    plt.close(ax.figure)


def main():

    torch.set_num_threads(2)

    print("=" * 75)
    print("SRACE-v3 SEQUENTIAL CONTROLLER BENCHMARK")
    print("=" * 75)

    if OUTPUT_DIR.exists():

        raise FileExistsError(
            f"Output already exists: {OUTPUT_DIR}"
        )

    if not MODEL_PATH.is_file():

        raise FileNotFoundError(MODEL_PATH)

    model = PPO.load(
        str(MODEL_PATH),
        device="cpu"
    )

    assert model.observation_space.shape == (42,)

    assert model.action_space.shape == (12,)

    assert model.num_timesteps == 358400

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=False
    )

    start = time.perf_counter()

    metadata = {
        "controllers": CONTROLLERS,
        "scenarios": SCENARIOS,
        "evaluation_seeds": SEEDS,
        "model_path": str(MODEL_PATH),
        "model_training_seed": 42,
        "model_training_timesteps": 358400,
        "reward_weights": REWARD_WEIGHTS,
        "classical_cache_patterns": 64,
        "ga_seed": 42,
        "ga_population": 50,
        "ga_generations": 100,
        "steps_per_episode": 360,
        "seconds_per_step": 5,
        "baseline_power_w": 690,
        "baseline_energy_wh": 345,
        "reward_optimizer_horizon": 1,
        "hybrid_fallback":
            "constrained_reward_matched",
        "hybrid_empty_shutdown": True
    }

    with open(
        OUTPUT_DIR / "benchmark_config.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metadata,
            file,
            indent=4
        )

    env = SRACEEnv(
        scenario="dynamic"
    )

    env.reset(seed=800000)

    preprocessing_start = time.perf_counter()

    benchmark = BenchmarkController(
        env,
        model
    )

    preprocessing_seconds = (
        time.perf_counter()
        - preprocessing_start
    )

    env.close()

    preprocessing = pd.DataFrame(
        benchmark.preprocessing_rows
    )

    preprocessing.to_csv(
        OUTPUT_DIR / "classical_preprocessing.csv",
        index=False
    )

    preprocessing_summary = (
        preprocessing
        .groupby("controller")["runtime_ms"]
        .agg(
            ["count", "mean", "median", "max", "sum"]
        )
    )

    preprocessing_summary.to_csv(
        OUTPUT_DIR
        / "classical_preprocessing_summary.csv"
    )

    original_choose_action = (
        evaluator.choose_action
    )

    original_controllers = (
        evaluator.CONTROLLERS
    )

    evaluator.choose_action = (
        benchmark.choose_action
    )

    evaluator.CONTROLLERS = CONTROLLERS

    rows = []

    total = (
        len(CONTROLLERS)
        * len(SCENARIOS)
        * len(SEEDS)
    )

    try:

        for controller in CONTROLLERS:

            for scenario in SCENARIOS:

                for seed in SEEDS:

                    benchmark.reset_statistics()

                    row = evaluator.evaluate_episode(
                        controller,
                        scenario,
                        seed
                    )

                    row.update(
                        benchmark.statistics()
                    )

                    if (
                        controller
                        in HARD_CONSTRAINT_CONTROLLERS
                    ):

                        assert (
                            row["feasible_steps"]
                            == row["occupied_steps"]
                        ), (
                            f"Feasibility failure: "
                            f"{controller}, "
                            f"{scenario}, {seed}"
                        )

                    if controller == "Hybrid_PPO":

                        assert (
                            row["empty_all_off_steps"]
                            == row["empty_steps"]
                        )

                        assert (
                            row["hybrid_steps"]
                            == row["steps"]
                        )

                        assert (
                            row["hybrid_accepted"]
                            + row["hybrid_corrections"]
                            + row["hybrid_empty_steps"]
                            == row["steps"]
                        )

                    rows.append(row)

                    print(
                        f"[{len(rows):04d}/{total}] "
                        f"{controller:20s} | "
                        f"{scenario:10s} | "
                        f"Seed {seed} | "
                        f"{row['energy_wh']:.2f} Wh",
                        flush=True
                    )

                pd.DataFrame(rows).to_csv(
                    OUTPUT_DIR / "partial_results.csv",
                    index=False
                )

        df = pd.DataFrame(rows)

        assert len(df) == 1400

        assert df["steps"].sum() == 504000

        evaluator.verify_pairing(df)

    finally:

        evaluator.choose_action = (
            original_choose_action
        )

        evaluator.CONTROLLERS = (
            original_controllers
        )

    df.to_csv(
        OUTPUT_DIR / "episode_results.csv",
        index=False
    )

    summary = pd.DataFrame({

        name: evaluator.summarize(
            df[df["controller"] == name]
        )

        for name in CONTROLLERS

    }).T

    summary.index.name = "controller"

    summary.to_csv(
        OUTPUT_DIR / "controller_summary.csv"
    )

    scenario_rows = []

    for (controller, scenario), group in df.groupby(
        ["controller", "scenario"]
    ):

        row = dict(
            evaluator.summarize(group)
        )

        row["controller"] = controller

        row["scenario"] = scenario

        scenario_rows.append(row)

    scenario_summary = pd.DataFrame(
        scenario_rows
    ).set_index(
        ["controller", "scenario"]
    )

    scenario_summary.to_csv(
        OUTPUT_DIR / "scenario_summary.csv"
    )

    # Paired comparisons against exact and PPO.

    paired = df.pivot(
        index=["scenario", "seed"],
        columns="controller",
        values="energy_wh"
    )

    paired_rows = []

    for controller in CONTROLLERS:

        for reference in [
            "All_ON",
            "Exact",
            "PPO"
        ]:

            difference = (
                paired[controller]
                - paired[reference]
            )

            paired_rows.append({
                "controller": controller,
                "reference": reference,
                "mean_energy_difference_wh":
                    difference.mean(),
                "std_energy_difference_wh":
                    difference.std(ddof=1),
                "median_energy_difference_wh":
                    difference.median(),
                "lower_energy_episodes":
                    int((difference < -1e-8).sum()),
                "equal_energy_episodes":
                    int(
                        (difference.abs() <= 1e-8)
                        .sum()
                    ),
                "higher_energy_episodes":
                    int((difference > 1e-8).sum())
            })

    paired_summary = pd.DataFrame(
        paired_rows
    )

    paired_summary.to_csv(
        OUTPUT_DIR / "paired_energy_comparison.csv",
        index=False
    )

    hybrid = df[
        df["controller"] == "Hybrid_PPO"
    ]

    hybrid_steps = int(
        hybrid["hybrid_steps"].sum()
    )

    occupied_steps = int(
        hybrid["hybrid_occupied_steps"].sum()
    )

    empty_steps = int(
        hybrid["hybrid_empty_steps"].sum()
    )

    corrections = int(
        hybrid["hybrid_corrections"].sum()
    )

    changed = int(
        hybrid["hybrid_changed_actions"].sum()
    )

    hybrid_summary = {
        "total_steps": hybrid_steps,

        "occupied_steps": occupied_steps,

        "empty_steps": empty_steps,

        "accepted_ppo_actions": int(
            hybrid["hybrid_accepted"].sum()
        ),

        "optimizer_corrections": corrections,

        "occupied_correction_pct":
            100 * corrections / occupied_steps,

        "occupied_acceptance_pct":
            100 * (
                1 - corrections / occupied_steps
            ),

        "changed_actions": changed,

        "overall_action_change_pct":
            100 * changed / hybrid_steps,

        "empty_shutdown_overrides": int(
            hybrid["hybrid_empty_overrides"].sum()
        ),

        "corrected_appliance_bits": int(
            hybrid["hybrid_corrected_bits"].sum()
        ),

        "mean_power_delta_from_proposal_w":
            hybrid[
                "hybrid_power_delta_sum"
            ].sum() / hybrid_steps,

        "paired_energy_delta_vs_raw_ppo_wh":
            float(
                (
                    paired["Hybrid_PPO"]
                    - paired["PPO"]
                ).mean()
            )
    }

    with open(
        OUTPUT_DIR / "hybrid_summary.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            hybrid_summary,
            file,
            indent=4
        )

    create_plots(
        summary,
        scenario_summary
    )

    print("\n" + "=" * 75)
    print("SEQUENTIAL CONTROLLER PERFORMANCE SUMMARY")
    print("=" * 75)

    columns = [
        "mean_reward",
        "mean_energy_wh",
        "energy_reduction_pct",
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

    print("\n" + "=" * 75)
    print("ONLINE DECISION AND ENVIRONMENTAL METRICS")
    print("=" * 75)

    print(
        summary[
            [
                "mean_decision_ms",
                "mean_episode_p95_decision_ms",
                "empty_mean_power_w",
                "empty_shutdown_pct",
                "weighted_co2_ppm",
                "ventilation_warning_pct"
            ]
        ].round(4).to_string()
    )

    print("\n" + "=" * 75)
    print("CLASSICAL UNCACHED SOLVER RUNTIMES")
    print("=" * 75)

    print(
        preprocessing_summary
        .round(4)
        .to_string()
    )

    print("\n" + "=" * 75)
    print("HYBRID PPO INTERVENTION ANALYSIS")
    print("=" * 75)

    for key, value in hybrid_summary.items():

        if isinstance(value, float):

            print(f"{key}: {value:.4f}")

        else:

            print(f"{key}: {value}")

    print("\n" + "=" * 75)
    print("PPO AND HYBRID SCENARIO COMPARISON")
    print("=" * 75)

    print(
        scenario_summary.loc[
            ["PPO", "Hybrid_PPO"]
        ][
            [
                "energy_reduction_pct",
                "feasibility_pct",
                "occupant_service_pct",
                "mean_switches",
                "empty_shutdown_pct"
            ]
        ].round(4).to_string()
    )

    print("\n" + "=" * 75)
    print("PAIRED ENERGY COMPARISON AGAINST EXACT")
    print("=" * 75)

    print(
        paired_summary[
            paired_summary["reference"] == "Exact"
        ].round(4).to_string(index=False)
    )

    print("\nTotal controllers:", len(CONTROLLERS))

    print("Total episodes:", len(df))

    print(
        "Total simulation steps:",
        int(df["steps"].sum())
    )

    print(
        "Classical preprocessing seconds:",
        round(preprocessing_seconds, 2)
    )

    print(
        "Total benchmark duration:",
        round(time.perf_counter() - start, 2),
        "seconds"
    )

    print("Results saved to:", OUTPUT_DIR)

    print(
        "\nSEQUENTIAL CONTROLLER BENCHMARK COMPLETED"
    )


if __name__ == "__main__":
    main()
