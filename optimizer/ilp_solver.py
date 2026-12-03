"""
ilp_solver.py - Minimum-power binary linear optimization.

Uses independent cumulative airflow and illumination
constraints for every occupied zone.
"""

import numpy as np
import pulp

from core.coverage import CoverageResult


def solve_ilp(coverage: CoverageResult) -> dict:

    n = coverage.n_appliances
    nf = coverage.cfg.n_fans
    nl = coverage.cfg.n_lights

    if not coverage.occupied_zones:

        result = coverage.evaluate(
            np.zeros(n, dtype=np.int8)
        )

        result["solver_status"] = "Optimal"

        return result

    all_on = coverage.evaluate(
        np.ones(n, dtype=np.int8)
    )

    if not all_on["feasible"]:

        all_on["solver_status"] = "Infeasible"

        return all_on

    problem = pulp.LpProblem(
        "SRACE_MinimumPower",
        pulp.LpMinimize
    )

    x = [
        pulp.LpVariable(
            f"x_{i}",
            cat=pulp.LpBinary
        )
        for i in range(n)
    ]

    # Objective: minimize power.

    problem += pulp.lpSum(
        float(coverage.appliance_watts[i]) * x[i]
        for i in range(n)
    )

    # Independent physical service constraints.

    for zi in sorted(coverage.occupied_zones):

        problem += (
            pulp.lpSum(
                float(coverage.airflow_matrix[fi, zi])
                * x[fi]
                for fi in range(nf)
            ) >= coverage.target_airflow,
            f"Airflow_zone_{zi}"
        )

        problem += (
            pulp.lpSum(
                float(coverage.lux_matrix[li, zi])
                * x[nf + li]
                for li in range(nl)
            ) >= (
                coverage.target_lux
                - coverage.ambient_lux
            ),
            f"Lighting_zone_{zi}"
        )

    problem.solve(
        pulp.PULP_CBC_CMD(msg=False)
    )

    status = pulp.LpStatus[problem.status]

    if status != "Optimal":

        result = coverage.evaluate(
            np.zeros(n, dtype=np.int8)
        )

        result["solver_status"] = status

        return result

    states = np.array([
        int(
            var.varValue is not None
            and var.varValue > 0.5
        )
        for var in x
    ], dtype=np.int8)

    result = coverage.evaluate(states)

    result["solver_status"] = status

    if not result["feasible"]:
        raise RuntimeError(
            "ILP solution failed physical verification"
        )

    return result
