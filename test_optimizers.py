import time
import numpy as np

from core.room_config import load_config
from core.occupancy_adapter import ZONE_ORDER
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


cfg = load_config("config/classroom_real.json")

airflow_matrix = compute_airflow_matrix(cfg)
lux_matrix = compute_lux_matrix(cfg)

max_power = sum(
    a.power_watts
    for a in cfg.all_appliances
)

SCENARIOS = {

    "Empty room": {},

    "Single person": {
        "Z1": 1
    },

    "Same-side occupancy": {
        "Z1": 3,
        "Z2": 3,
        "Z3": 3
    },

    "Middle zones": {
        "Z2": 4,
        "Z5": 4
    },

    "Actual YOLO example": {
        "Z1": 1,
        "Z4": 3,
        "Z5": 5
    },

    "Full room": {
        zone: 4
        for zone in ZONE_ORDER
    }
}


def run_solver(name, solver, coverage):

    start = time.perf_counter()

    result = solver(coverage)

    elapsed = (
        time.perf_counter() - start
    ) * 1000.0

    result["algorithm"] = name
    result["runtime_ms"] = elapsed

    return result


print("=" * 75)
print("SRACE OPTIMIZER VERIFICATION")
print("=" * 75)

print("Zone order:", ZONE_ORDER)
print("Maximum connected power:", max_power, "W")
print("Airflow target:", cfg.comfort.min_airflow_ms)
print("Lighting target:", cfg.comfort.target_lux)

for scenario_name, counts in SCENARIOS.items():

    occupancy = np.array([
        counts.get(zone, 0)
        for zone in ZONE_ORDER
    ])

    occupied = set(
        np.flatnonzero(occupancy)
    )

    thermal = simulate_thermal(
        cfg, airflow_matrix, occupancy
    )

    co2 = simulate_co2(
        cfg, airflow_matrix, occupancy
    )

    coverage = CoverageResult(
        cfg,
        airflow_matrix,
        thermal,
        co2,
        lux_matrix,
        occupied
    )

    actual_temps = predict_temperature(
        cfg, occupancy
    )

    predicted_co2 = predict_co2(
        cfg, occupancy
    )

    print("\n" + "=" * 75)
    print("SCENARIO:", scenario_name)
    print("=" * 75)

    print("Occupancy:", occupancy)
    print("Total people:", occupancy.sum())

    print(
        "Occupied zones:",
        [
            ZONE_ORDER[i]
            for i in sorted(occupied)
        ]
    )

    exact = run_solver(
        "Exhaustive",
        solve_exhaustive,
        coverage
    )

    results = [

        run_solver(
            "Greedy",
            solve_greedy,
            coverage
        ),

        run_solver(
            "ILP",
            solve_ilp,
            coverage
        ),

        run_solver(
            "GA",
            lambda c: solve_ga(
                c,
                pop_size=50,
                n_generations=100,
                seed=42
            ),
            coverage
        ),

        exact
    ]

    optimum = exact["total_watts"]

    print(
        "\n"
        f"{'Algorithm':<12}"
        f"{'Power(W)':>10}"
        f"{'Feasible':>11}"
        f"{'Coverage':>11}"
        f"{'Gap(%)':>10}"
        f"{'Time(ms)':>12}"
    )

    print("-" * 66)

    for result in results:

        power = result["total_watts"]

        if not result["feasible"] or not exact["feasible"]:

            gap_text = "N/A"

        elif optimum > 0:

            gap = (
                (power - optimum) / optimum
            ) * 100.0

            gap_text = f"{gap:.2f}"

        else:

            gap_text = (
                "0.00" if power == 0 else "N/A"
            )

        fraction = (
            result["coverage_fraction"] * 100
        )

        print(
            f"{result['algorithm']:<12}"
            f"{power:>10.1f}"
            f"{str(result['feasible']):>11}"
            f"{fraction:>10.1f}%"
            f"{gap_text:>10}"
            f"{result['runtime_ms']:>12.3f}"
        )

    for result in results:

        print(
            f"\n{result['algorithm']} selected:",
            result["selected"]
        )

        savings = (
            1.0 - result["total_watts"] / max_power
        ) * 100.0

        print(f"Power reduction: {savings:.2f}%")

        effective = effective_temperature(
            actual_temps,
            result["airflow"]
        )

        for zi in sorted(occupied):

            status = (
                "PASS"
                if zi in result["zones_covered"]
                else "FAIL"
            )

            print(
                f"  {ZONE_ORDER[zi]} | "
                f"Airflow: {result['airflow'][zi]:.3f} m/s | "
                f"Lux: {result['lux'][zi]:.2f} | "
                f"Actual T: {actual_temps[zi]:.2f} C | "
                f"Effective T: {effective[zi]:.2f} C | "
                f"CO2: {predicted_co2[zi]:.2f} ppm | "
                f"{status}"
            )

    print(
        "\nCombinations evaluated:",
        exact["combinations_evaluated"]
    )

    print(
        "Feasible combinations:",
        exact["feasible_combinations"]
    )

    ilp = results[1]

    assert exact["feasible"], (
        "Scenario is physically infeasible"
    )

    assert ilp["solver_status"] == "Optimal", (
        "ILP did not return optimal status"
    )

    assert ilp["feasible"], (
        "ILP returned an infeasible configuration"
    )

    assert np.isclose(
        ilp["total_watts"],
        exact["total_watts"]
    ), "ILP and exhaustive optimum disagree"

    for result in results:

        assert result["feasible"], (
            f"{result['algorithm']} failed feasibility"
        )

        assert result["total_watts"] >= optimum - 1e-8, (
            "Solver returned power below exact optimum"
        )

    print("\nScenario verification: PASS")


print("\n" + "=" * 75)
print("ALL OPTIMIZER VERIFICATION TESTS PASSED")
print("=" * 75)
