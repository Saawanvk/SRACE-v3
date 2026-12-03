"""
ga_solver.py - Feasibility-first genetic algorithm.
"""

import numpy as np

from core.coverage import CoverageResult


def solve_ga(
    coverage: CoverageResult,
    pop_size: int = 50,
    n_generations: int = 100,
    crossover_rate: float = 0.8,
    mutation_rate: float = 0.05,
    alpha: float = 0.4,
    verbose: bool = False,
    seed: int = 42,
) -> dict:

    if pop_size < 3:
        raise ValueError("Population must contain at least 3 individuals")

    if n_generations < 1:
        raise ValueError("At least one generation is required")

    if alpha <= 0:
        raise ValueError("Alpha must be positive")

    rng = np.random.default_rng(seed)

    n = coverage.n_appliances

    max_power = float(
        coverage.appliance_watts.sum()
    )

    if not coverage.occupied_zones:

        result = coverage.evaluate(
            np.zeros(n, dtype=np.int8)
        )

        result["generations"] = 0
        result["best_fitness"] = 2.0
        result["solver_status"] = "Feasible"

        return result

    def fitness(individual):

        result = coverage.evaluate(individual)

        power_fraction = (
            result["total_watts"] / max_power
        )

        if result["feasible"]:

            # All feasible solutions score above 1.
            # Lower power always gives higher fitness.

            return (
                2.0
                - alpha * power_fraction / (1.0 + alpha)
            )

        # All infeasible solutions score below 1.

        return (
            -result["total_deficit"]
            - alpha * power_fraction
        )

    population = rng.integers(
        0, 2,
        size=(pop_size, n),
        dtype=np.int8
    )

    # Seed all-on and all-off reference configurations.

    population[0] = 1
    population[1] = 0

    best_individual = None
    best_fitness = -np.inf

    for gen in range(n_generations):

        scores = np.array([
            fitness(individual)
            for individual in population
        ])

        best_idx = int(np.argmax(scores))

        if scores[best_idx] > best_fitness:

            best_fitness = float(
                scores[best_idx]
            )

            best_individual = (
                population[best_idx].copy()
            )

        if verbose and (
            gen % 20 == 0
            or gen == n_generations - 1
        ):

            best_result = coverage.evaluate(
                best_individual
            )

            print(
                f"Generation {gen:3d} | "
                f"Fitness: {best_fitness:.4f} | "
                f"Power: {best_result['total_watts']:.1f} W | "
                f"Feasible: {best_result['feasible']}"
            )

        if gen == n_generations - 1:
            break

        new_population = [
            best_individual.copy()
        ]

        def tournament():

            indices = rng.choice(
                pop_size,
                size=3,
                replace=False
            )

            winner = indices[
                np.argmax(scores[indices])
            ]

            return population[winner]

        while len(new_population) < pop_size:

            p1 = tournament()
            p2 = tournament()

            if rng.random() < crossover_rate:

                mask = rng.random(n) < 0.5

                child = np.where(
                    mask, p1, p2
                ).astype(np.int8)

            else:

                child = p1.copy()

            mutations = (
                rng.random(n) < mutation_rate
            )

            child[mutations] = (
                1 - child[mutations]
            )

            new_population.append(child)

        population = np.array(
            new_population,
            dtype=np.int8
        )

    result = coverage.evaluate(
        best_individual
    )

    result["generations"] = n_generations
    result["best_fitness"] = best_fitness
    result["seed"] = seed

    result["solver_status"] = (
        "Feasible"
        if result["feasible"]
        else "Infeasible"
    )

    return result
