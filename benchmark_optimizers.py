"""
SRACE-v3 Classical Optimizer Benchmark

Experiments:
1. Real YOLO occupancy records.
2. All possible binary occupancy patterns.

Algorithms:
Greedy, ILP, GA and Exhaustive Search.
"""

import time
from pathlib import Path
from itertools import product

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from core.room_config import load_config
from core.occupancy_adapter import (
    ZONE_ORDER,
    load_occupancy_csv,
    validate_config
)
from core.coverage import CoverageResult

from physics.airflow import compute_airflow_matrix
from physics.lighting import compute_lux_matrix

from physics.thermal import (
    simulate_thermal,
    predict_temperature,
    effective_temperature
)

from physics.co2_model import (
    simulate_co2,
    predict_co2
)

from optimizer.greedy_solver import solve_greedy
from optimizer.ilp_solver import solve_ilp
from optimizer.ga_solver import solve_ga
from optimizer.exhaustive_solver import solve_exhaustive


# ==========================================
# CONFIGURATION
# ==========================================

CONFIG_PATH = "config/classroom_real.json"

OUTPUT_DIR = Path(
    "runs/benchmarks/classical_optimizers"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

GA_SEEDS = [42, 123, 456, 789, 1024]

GA_POPULATION = 50
GA_GENERATIONS = 100

ALGORITHMS = [
    "Greedy",
    "ILP",
    "GA",
    "Exhaustive"
]

cfg = load_config(CONFIG_PATH)

validate_config(cfg)

airflow_matrix = compute_airflow_matrix(cfg)
lux_matrix = compute_lux_matrix(cfg)

MAX_POWER = sum(
    a.power_watts
    for a in cfg.all_appliances
)

TARGET_TEMP = cfg.comfort.target_temp_c

rows = []


# ==========================================
# TIMED SOLVER EXECUTION
# ==========================================

def timed_solve(solver, coverage):

    start = time.perf_counter()

    result = solver(coverage)

    elapsed = (
        time.perf_counter() - start
    ) * 1000.0

    return result, elapsed


# ==========================================
# EVALUATE ONE OCCUPANCY SCENARIO
# ==========================================

def evaluate_scenario(
    experiment,
    scenario_id,
    occupancy,
    outside=0
):

    occupancy = np.asarray(
        occupancy,
        dtype=np.int32
    )

    occupied = set(
        np.flatnonzero(occupancy)
    )

    people = int(occupancy.sum())

    thermal = simulate_thermal(
        cfg,
        airflow_matrix,
        occupancy
    )

    co2_impact = simulate_co2(
        cfg,
        airflow_matrix,
        occupancy
    )

    coverage = CoverageResult(
        cfg,
        airflow_matrix,
        thermal,
        co2_impact,
        lux_matrix,
        occupied
    )

    actual_temps = predict_temperature(
        cfg,
        occupancy
    )

    co2 = predict_co2(
        cfg,
        occupancy
    )

    # Exact reference solution.

    exact, exact_time = timed_solve(
        solve_exhaustive,
        coverage
    )

    if not exact["feasible"]:
        raise RuntimeError(
            f"Physically infeasible scenario: "
            f"{scenario_id}"
        )

    optimum = exact["total_watts"]

    results = [
        (
            "Exhaustive",
            None,
            exact,
            exact_time
        )
    ]

    # Deterministic solvers.

    for name, solver in [
        ("Greedy", solve_greedy),
        ("ILP", solve_ilp)
    ]:

        result, elapsed = timed_solve(
            solver,
            coverage
        )

        results.append(
            (name, None, result, elapsed)
        )

    # Stochastic solver: multiple seeds.

    for seed in GA_SEEDS:

        result, elapsed = timed_solve(
            lambda c: solve_ga(
                c,
                pop_size=GA_POPULATION,
                n_generations=GA_GENERATIONS,
                seed=seed
            ),
            coverage
        )

        results.append(
            ("GA", seed, result, elapsed)
        )

    # ======================================
    # COMMON METRICS
    # ======================================

    for name, seed, result, elapsed in results:

        power = result["total_watts"]

        feasible = bool(
            result["feasible"]
        )

        if feasible and optimum > 0:

            gap = (
                (power - optimum)
                / optimum
            ) * 100.0

        elif feasible and power == 0:

            gap = 0.0

        else:

            gap = np.nan

        if feasible and power < optimum - 1e-8:

            raise AssertionError(
                f"{name} returned power below "
                f"exact optimum: {scenario_id}"
            )

        if name == "ILP":

            assert result["solver_status"] == "Optimal"

            assert feasible

            assert np.isclose(
                power,
                optimum
            ), (
                f"ILP and exhaustive disagree: "
                f"{scenario_id}"
            )

        effective = effective_temperature(
            actual_temps,
            result["airflow"]
        )

        if people > 0:

            weighted_actual = float(
                np.average(
                    actual_temps,
                    weights=occupancy
                )
            )

            weighted_effective = float(
                np.average(
                    effective,
                    weights=occupancy
                )
            )

            discomfort = float(
                np.average(
                    np.abs(
                        effective - TARGET_TEMP
                    ),
                    weights=occupancy
                )
            )

            weighted_co2 = float(
                np.average(
                    co2,
                    weights=occupancy
                )
            )

            max_co2 = float(
                np.max(
                    co2[occupancy > 0]
                )
            )

            served_people = sum(
                int(occupancy[i])
                for i in result["zones_covered"]
            )

            occupant_service = (
                served_people / people
            ) * 100.0

            min_airflow = float(
                np.min(
                    result["airflow"][occupancy > 0]
                )
            )

            min_lux = float(
                np.min(
                    result["lux"][occupancy > 0]
                )
            )

        else:

            weighted_actual = np.nan
            weighted_effective = np.nan
            discomfort = np.nan
            weighted_co2 = np.nan
            max_co2 = np.nan
            occupant_service = 100.0
            min_airflow = np.nan
            min_lux = np.nan

        states = result["states"]

        row = {
            "experiment": experiment,
            "scenario": scenario_id,
            "algorithm": name,
            "seed": seed,
            "total_people": people,
            "outside_detections": outside,
            "occupied_zones": len(occupied),
            "power_w": power,
            "baseline_w": MAX_POWER,
            "power_saved_w": MAX_POWER - power,
            "power_reduction_pct": (
                1.0 - power / MAX_POWER
            ) * 100.0,
            "optimal_power_w": optimum,
            "optimality_gap_pct": gap,
            "feasible": feasible,
            "optimal": (
                feasible
                and np.isclose(power, optimum)
            ),
            "coverage_pct": (
                result["coverage_fraction"] * 100
            ),
            "occupant_service_pct": occupant_service,
            "runtime_ms": elapsed,
            "active_fans": int(
                states[:cfg.n_fans].sum()
            ),
            "active_lights": int(
                states[cfg.n_fans:].sum()
            ),
            "min_occupied_airflow_ms": min_airflow,
            "min_occupied_lux": min_lux,
            "weighted_actual_temp_c": weighted_actual,
            "weighted_effective_temp_c": weighted_effective,
            "weighted_discomfort_c": discomfort,
            "weighted_co2_ppm": weighted_co2,
            "max_occupied_co2_ppm": max_co2,
            "ventilation_warning": bool(
                people > 0
                and max_co2 > cfg.comfort.max_co2_ppm
            ),
            "selected_appliances": "|".join(
                result["selected"]
            ),
            "appliance_states": "".join(
                str(int(x))
                for x in states
            )
        }

        for zi, zone in enumerate(ZONE_ORDER):

            row[f"{zone}_people"] = int(
                occupancy[zi]
            )

            row[f"{zone}_airflow"] = float(
                result["airflow"][zi]
            )

            row[f"{zone}_lux"] = float(
                result["lux"][zi]
            )

            row[f"{zone}_effective_temp"] = float(
                effective[zi]
            )

            row[f"{zone}_co2"] = float(
                co2[zi]
            )

        rows.append(row)


# ==========================================
# EXPERIMENT 1: REAL OCCUPANCY
# ==========================================

records = load_occupancy_csv()

if not records:
    raise ValueError("No occupancy records found")

print("=" * 75)
print("SRACE CLASSICAL OPTIMIZER BENCHMARK")
print("=" * 75)

print("Room zones:", cfg.n_zones)
print("Maximum power:", MAX_POWER, "W")
print("Real occupancy records:", len(records))
print("GA seeds:", GA_SEEDS)

print("\nEXPERIMENT 1: REAL YOLO OCCUPANCY")

for i, record in enumerate(records, start=1):

    evaluate_scenario(
        experiment="real_occupancy",
        scenario_id=record["image"],
        occupancy=record["occupancy"],
        outside=record["outside"]
    )

    print(
        f"[{i:03d}/{len(records)}] "
        f"{record['image']} | "
        f"People: {record['total_occupancy']} | "
        f"Completed",
        flush=True
    )


# ==========================================
# EXPERIMENT 2: ALL OCCUPANCY PATTERNS
# ==========================================

patterns = list(
    product(
        [0, 1],
        repeat=cfg.n_zones
    )
)

print("\nEXPERIMENT 2: ALL OCCUPANCY PATTERNS")

for i, pattern in enumerate(patterns, start=1):

    pattern_id = "".join(
        str(x) for x in pattern
    )

    evaluate_scenario(
        experiment="binary_patterns",
        scenario_id=f"pattern_{pattern_id}",
        occupancy=np.array(pattern)
    )

    print(
        f"[{i:03d}/{len(patterns)}] "
        f"Pattern: {pattern_id} | "
        f"Completed",
        flush=True
    )


# ==========================================
# SAVE RAW RESULTS
# ==========================================

df = pd.DataFrame(rows)

expected_rows = (
    len(records) + len(patterns)
) * (3 + len(GA_SEEDS))

assert len(df) == expected_rows

df.to_csv(
    OUTPUT_DIR / "benchmark_all_runs.csv",
    index=False
)

real_df = df[
    df["experiment"] == "real_occupancy"
].copy()

pattern_df = df[
    df["experiment"] == "binary_patterns"
].copy()

real_df.to_csv(
    OUTPUT_DIR / "real_occupancy_results.csv",
    index=False
)

pattern_df.to_csv(
    OUTPUT_DIR / "binary_pattern_results.csv",
    index=False
)


# ==========================================
# SUMMARY STATISTICS
# ==========================================

def summarize(data):

    summary = data.groupby(
        "algorithm"
    ).agg(
        executions=("power_w", "size"),
        scenarios=("scenario", "nunique"),
        mean_power_w=("power_w", "mean"),
        std_power_w=("power_w", "std"),
        min_power_w=("power_w", "min"),
        max_power_w=("power_w", "max"),
        mean_reduction_pct=(
            "power_reduction_pct", "mean"
        ),
        feasibility_rate=("feasible", "mean"),
        optimal_solution_rate=("optimal", "mean"),
        mean_coverage_pct=("coverage_pct", "mean"),
        mean_occupant_service_pct=(
            "occupant_service_pct", "mean"
        ),
        mean_gap_pct=("optimality_gap_pct", "mean"),
        max_gap_pct=("optimality_gap_pct", "max"),
        mean_runtime_ms=("runtime_ms", "mean"),
        median_runtime_ms=("runtime_ms", "median"),
        std_runtime_ms=("runtime_ms", "std"),
        p95_runtime_ms=(
            "runtime_ms",
            lambda x: x.quantile(0.95)
        ),
        mean_effective_temp_c=(
            "weighted_effective_temp_c", "mean"
        ),
        mean_discomfort_c=(
            "weighted_discomfort_c", "mean"
        ),
        mean_co2_ppm=(
            "weighted_co2_ppm", "mean"
        )
    )

    summary["feasibility_rate"] *= 100

    summary["optimal_solution_rate"] *= 100

    return summary.reindex(ALGORITHMS)


real_summary = summarize(real_df)

pattern_summary = summarize(pattern_df)

real_summary.to_csv(
    OUTPUT_DIR / "real_occupancy_summary.csv"
)

pattern_summary.to_csv(
    OUTPUT_DIR / "binary_pattern_summary.csv"
)


# ==========================================
# GA SEED ANALYSIS
# ==========================================

ga_df = df[
    df["algorithm"] == "GA"
].copy()

ga_summary = ga_df.groupby(
    ["experiment", "seed"]
).agg(
    mean_power_w=("power_w", "mean"),
    feasibility_rate=("feasible", "mean"),
    optimal_solution_rate=("optimal", "mean"),
    mean_gap_pct=("optimality_gap_pct", "mean"),
    max_gap_pct=("optimality_gap_pct", "max"),
    mean_runtime_ms=("runtime_ms", "mean")
)

ga_summary["feasibility_rate"] *= 100

ga_summary["optimal_solution_rate"] *= 100

ga_summary.to_csv(
    OUTPUT_DIR / "ga_seed_summary.csv"
)


# ==========================================
# GENERATE GRAPHS
# ==========================================

def save_bar(
    summary,
    column,
    title,
    ylabel,
    filename,
    baseline=None,
    log_scale=False
):

    fig, ax = plt.subplots(
        figsize=(9, 5)
    )

    values = summary[column]

    bars = ax.bar(
        values.index,
        values.values
    )

    ax.bar_label(
        bars,
        fmt="%.2f",
        padding=4
    )

    if baseline is not None:

        ax.axhline(
            baseline,
            linestyle="--",
            label=f"Baseline: {baseline:.0f}"
        )

        ax.legend()

    if log_scale:
        ax.set_yscale("log")

    ax.set_title(title)
    ax.set_ylabel(ylabel)

    ax.grid(
        axis="y",
        alpha=0.25
    )

    ax.margins(y=0.18)

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)


save_bar(
    real_summary,
    "mean_power_w",
    "Mean Power - Real Occupancy",
    "Power (W)",
    "01_mean_power.png",
    baseline=MAX_POWER
)

save_bar(
    real_summary,
    "mean_reduction_pct",
    "Mean Power Reduction - Real Occupancy",
    "Power reduction (%)",
    "02_power_reduction.png"
)

save_bar(
    real_summary,
    "mean_runtime_ms",
    "Mean Optimizer Execution Time",
    "Runtime (ms, log scale)",
    "03_runtime.png",
    log_scale=True
)

save_bar(
    real_summary,
    "mean_gap_pct",
    "Mean Optimality Gap - Real Occupancy",
    "Optimality gap (%)",
    "04_optimality_gap.png"
)

save_bar(
    real_summary,
    "feasibility_rate",
    "Feasibility Rate - Real Occupancy",
    "Feasibility (%)",
    "05_feasibility.png"
)

save_bar(
    real_summary,
    "mean_discomfort_c",
    "Occupant-Weighted Thermal Discomfort",
    "Absolute deviation from target (C)",
    "06_thermal_discomfort.png"
)

save_bar(
    pattern_summary,
    "optimal_solution_rate",
    "Optimality Across All 64 Occupancy Patterns",
    "Optimal solution rate (%)",
    "07_binary_pattern_optimality.png"
)


# ==========================================
# PER-IMAGE POWER GRAPH
# ==========================================

image_power = real_df.pivot_table(
    index="scenario",
    columns="algorithm",
    values="power_w",
    aggfunc="mean"
)

image_power = image_power.reindex(
    [r["image"] for r in records]
)

image_power.to_csv(
    OUTPUT_DIR / "per_image_mean_power.csv"
)

fig, ax = plt.subplots(
    figsize=(14, 6)
)

for algorithm in ALGORITHMS:

    ax.plot(
        np.arange(1, len(image_power) + 1),
        image_power[algorithm],
        label=algorithm,
        alpha=0.8
    )

ax.axhline(
    MAX_POWER,
    linestyle="--",
    label="All-on baseline"
)

ax.set_xlabel("Image index")
ax.set_ylabel("Power (W)")
ax.set_title("Optimizer Power Across YOLO Occupancy Images")

ax.legend()
ax.grid(alpha=0.25)

fig.tight_layout()

fig.savefig(
    OUTPUT_DIR / "08_per_image_power.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


# ==========================================
# FINAL TERMINAL SUMMARY
# ==========================================

display_columns = [
    "mean_power_w",
    "mean_reduction_pct",
    "feasibility_rate",
    "optimal_solution_rate",
    "mean_gap_pct",
    "mean_runtime_ms"
]

print("\n" + "=" * 75)
print("REAL OCCUPANCY BENCHMARK SUMMARY")
print("=" * 75)

print(
    real_summary[display_columns]
    .round(4)
    .to_string()
)

print("\n" + "=" * 75)
print("ALL 64 OCCUPANCY PATTERNS SUMMARY")
print("=" * 75)

print(
    pattern_summary[display_columns]
    .round(4)
    .to_string()
)

print("\n" + "=" * 75)
print("GA MULTI-SEED SUMMARY")
print("=" * 75)

print(
    ga_summary.round(4).to_string()
)

print("\nTotal scenarios:", len(records) + len(patterns))
print("Total solver executions:", len(df))

print(
    "Unique real occupancy patterns:",
    len({
        tuple(r["occupancy"] > 0)
        for r in records
    })
)

print(
    "Total infeasible solver results:",
    int((~df["feasible"]).sum())
)

print(
    "Total non-optimal solver results:",
    int((~df["optimal"]).sum())
)

print("\nOutput directory:", OUTPUT_DIR)

print("\nBENCHMARK COMPLETED SUCCESSFULLY")
