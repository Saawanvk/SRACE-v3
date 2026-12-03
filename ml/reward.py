"""
SRACE-v3 multi-objective reinforcement learning reward.

Objectives:
1. Minimize energy consumption.
2. Minimize occupant-weighted thermal discomfort.
3. Satisfy airflow requirements.
4. Satisfy illumination requirements.
5. Minimize unnecessary appliance switching.

CO2 is monitored separately because ceiling fans
do not provide outdoor-air ventilation.
"""

import numpy as np


REWARD_WEIGHTS = {
    "energy": 1.0,
    "thermal": 0.5,
    "airflow": 3.0,
    "lighting": 3.0,
    "switching": 0.15
}


def calculate_reward(
    appliance_states,
    prev_appliance_states,
    appliance_watts,
    zone_people,
    zone_effective_temps,
    zone_airflow,
    zone_lux,
    comfort_targets,
    weights=None,
    return_components=False
):

    weights = (
        REWARD_WEIGHTS
        if weights is None
        else weights
    )

    states = np.asarray(
        appliance_states, dtype=float
    )

    previous = np.asarray(
        prev_appliance_states, dtype=float
    )

    watts = np.asarray(
        appliance_watts, dtype=float
    )

    people = np.asarray(
        zone_people, dtype=float
    )

    temps = np.asarray(
        zone_effective_temps, dtype=float
    )

    airflow = np.asarray(
        zone_airflow, dtype=float
    )

    lux = np.asarray(
        zone_lux, dtype=float
    )

    if states.ndim != 1 or people.ndim != 1:
        raise ValueError("Expected one-dimensional arrays")

    if not (
        states.shape == previous.shape == watts.shape
    ):
        raise ValueError("Appliance array shape mismatch")

    if not (
        people.shape == temps.shape
        == airflow.shape == lux.shape
    ):
        raise ValueError("Zone array shape mismatch")

    for array in (
        states, previous, watts,
        people, temps, airflow, lux
    ):
        if not np.all(np.isfinite(array)):
            raise ValueError("Non-finite input detected")

    if not np.all(np.isin(states, [0, 1])):
        raise ValueError("Actions must be binary")

    if not np.all(np.isin(previous, [0, 1])):
        raise ValueError("Previous actions must be binary")

    if any(np.any(x < 0) for x in (
        watts, people, airflow, lux
    )):
        raise ValueError("Negative physical input")

    target_temp = float(
        comfort_targets["target_temp"]
    )

    target_lux = float(
        comfort_targets["target_lux"]
    )

    min_airflow = float(
        comfort_targets["min_airflow"]
    )

    if target_lux <= 0 or min_airflow <= 0:
        raise ValueError("Service targets must be positive")

    max_power = float(watts.sum())

    if max_power <= 0:
        raise ValueError("Maximum power must be positive")

    # 1. Normalized energy cost.

    power = float(np.dot(states, watts))

    energy_cost = power / max_power

    # 2. Switching cost.

    n_switches = int(
        np.abs(states - previous).sum()
    )

    switching_cost = (
        n_switches / len(states)
    )

    total_people = float(people.sum())

    thermal_cost = 0.0
    airflow_cost = 0.0
    lighting_cost = 0.0

    if total_people > 0:

        # 3. Occupant-weighted thermal discomfort.

        thermal_deviation = np.abs(
            temps - target_temp
        )

        thermal_cost = float(
            np.average(
                thermal_deviation,
                weights=people
            ) / 3.0
        )

        # 4. Normalized airflow deficit.

        airflow_deficit = np.maximum(
            0.0,
            1.0 - airflow / min_airflow
        )

        airflow_cost = float(
            np.average(
                airflow_deficit,
                weights=people
            )
        )

        # 5. Normalized illumination deficit.

        lighting_deficit = np.maximum(
            0.0,
            1.0 - lux / target_lux
        )

        lighting_cost = float(
            np.average(
                lighting_deficit,
                weights=people
            )
        )

    components = {
        "energy": energy_cost,
        "thermal": thermal_cost,
        "airflow": airflow_cost,
        "lighting": lighting_cost,
        "switching": switching_cost
    }

    reward = -sum(
        weights[key] * value
        for key, value in components.items()
    )

    if return_components:
        return float(reward), components

    return float(reward)
