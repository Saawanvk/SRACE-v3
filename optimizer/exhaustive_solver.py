"""
exhaustive_solver.py - Exact enumeration benchmark.

Evaluates every possible binary appliance configuration.
Intended for small rooms and experimental validation.
"""

import numpy as np

from core.coverage import CoverageResult


def solve_exhaustive(coverage: CoverageResult) -> dict:

    n = coverage.n_appliances

    if n > 20:
        raise ValueError(
            "Exhaustive search limited to 20 appliances"
        )

    total_combinations = 2 ** n

    numbers = np.arange(
        total_combinations,
        dtype=np.uint64
    )

    bit_positions = np.arange(
        n,
        dtype=np.uint64
    )

    states = (
        (numbers[:, None] >> bit_positions) & 1
    ).astype(np.int8)

    nf = coverage.cfg.n_fans

    airflow = (
        states[:, :nf] @ coverage.airflow_matrix
    )

    lux = (
        states[:, nf:] @ coverage.lux_matrix
        + coverage.ambient_lux
    )

    power = (
        states @ coverage.appliance_watts
    )

    occ = coverage.occupied_indices

    airflow_ok = np.all(
        airflow[:, occ]
        >= coverage.target_airflow - 1e-8,
        axis=1
    )

    lighting_ok = np.all(
        lux[:, occ]
        >= coverage.target_lux - 1e-8,
        axis=1
    )

    feasible = airflow_ok & lighting_ok

    valid_indices = np.flatnonzero(feasible)

    if len(valid_indices) == 0:

        result = coverage.evaluate(
            np.ones(n, dtype=np.int8)
        )

        result["solver_status"] = "Infeasible"

    else:

        best_idx = valid_indices[
            np.argmin(power[valid_indices])
        ]

        result = coverage.evaluate(
            states[best_idx]
        )

        result["solver_status"] = "Optimal"

    result["combinations_evaluated"] = (
        total_combinations
    )

    result["feasible_combinations"] = int(
        feasible.sum()
    )

    return result
