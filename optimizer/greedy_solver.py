"""
greedy_solver.py - Continuous deficit-based greedy optimization.
"""

import numpy as np

from core.coverage import CoverageResult


def solve_greedy(coverage: CoverageResult) -> dict:

    n = coverage.n_appliances

    states = np.zeros(n, dtype=np.int8)

    current = coverage.evaluate(states)

    iterations = 0

    while not current["feasible"]:

        best_idx = None
        best_score = 0.0

        for ai in range(n):

            if states[ai] == 1:
                continue

            candidate = states.copy()
            candidate[ai] = 1

            result = coverage.evaluate(candidate)

            gain = (
                current["total_deficit"]
                - result["total_deficit"]
            )

            score = (
                gain / coverage.appliance_watts[ai]
            )

            if score > best_score + 1e-12:

                best_score = score
                best_idx = ai

        if best_idx is None:
            break

        states[best_idx] = 1

        current = coverage.evaluate(states)

        iterations += 1

    # Remove redundant appliances while preserving feasibility.

    if current["feasible"]:

        changed = True

        while changed:

            changed = False

            active = sorted(
                np.flatnonzero(states),
                key=lambda i: coverage.appliance_watts[i],
                reverse=True
            )

            for ai in active:

                candidate = states.copy()
                candidate[ai] = 0

                result = coverage.evaluate(candidate)

                if result["feasible"]:

                    states = candidate
                    changed = True

    result = coverage.evaluate(states)

    result["iterations"] = iterations

    result["solver_status"] = (
        "Feasible"
        if result["feasible"]
        else "Infeasible"
    )

    return result
