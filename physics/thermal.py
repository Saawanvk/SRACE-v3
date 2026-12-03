"""
thermal.py - Zone thermal energy balance and airflow comfort.

Actual air temperature is calculated independently of
ceiling fan cooling.

Fans improve perceived thermal comfort through air movement.
They do not act as refrigeration devices.

RK45 is used for forecast simulation.
Analytical updates are available for fast RL training.
"""

import numpy as np
from scipy.integrate import solve_ivp

from core.room_config import RoomConfig
from physics.airflow import total_airflow_per_zone


AIR_DENSITY = 1.2
SPECIFIC_HEAT = 1005.0
OCCUPANT_HEAT_W = 100.0

WALL_CONDUCTANCE = 0.01
FORECAST_SECONDS = 300.0

MAX_COMFORT_COOLING = 3.0
AIRFLOW_COMFORT_SCALE = 1.0


def _zone_volume(cfg, zone_idx):
    return cfg.zones[zone_idx].area * cfg.ceiling_height


def thermal_parameters(cfg, zone_occupancy):

    occupancy = np.asarray(zone_occupancy, dtype=float)

    if occupancy.shape != (cfg.n_zones,):
        raise ValueError("Invalid occupancy shape")

    if not np.all(np.isfinite(occupancy)) or np.any(occupancy < 0):
        raise ValueError("Invalid occupancy values")

    volumes = np.array([
        _zone_volume(cfg, zi)
        for zi in range(cfg.n_zones)
    ])

    thermal_mass = (
        AIR_DENSITY * SPECIFIC_HEAT * volumes
    )

    heating = (
        occupancy * OCCUPANT_HEAT_W / thermal_mass
    )

    return heating


def comfort_cooling(airflow):

    airflow = np.asarray(airflow, dtype=float)
    airflow = np.maximum(airflow, 0.0)

    return MAX_COMFORT_COOLING * (
        1.0 - np.exp(
            -airflow / AIRFLOW_COMFORT_SCALE
        )
    )


def effective_temperature(actual_temps, airflow):

    actual_temps = np.asarray(
        actual_temps, dtype=float
    )

    return actual_temps - comfort_cooling(airflow)


def predict_temperature(
    cfg,
    zone_occupancy,
    initial_temps=None,
    seconds=FORECAST_SECONDS
):

    if seconds < 0:
        raise ValueError("Invalid forecast duration")

    if initial_temps is None:
        initial_temps = np.full(
            cfg.n_zones, cfg.ambient_temp
        )

    initial_temps = np.asarray(
        initial_temps, dtype=float
    )

    if initial_temps.shape != (cfg.n_zones,):
        raise ValueError("Invalid temperature shape")

    heating = thermal_parameters(
        cfg, zone_occupancy
    )

    if seconds == 0:
        return initial_temps.copy()

    def deriv(t, temps):

        return (
            heating
            + WALL_CONDUCTANCE
            * (cfg.ambient_temp - temps)
        )

    sol = solve_ivp(
        deriv,
        (0, seconds),
        initial_temps,
        method="RK45",
        rtol=1e-7,
        atol=1e-8
    )

    if not sol.success:
        raise RuntimeError(sol.message)

    return sol.y[:, -1]


def thermal_step(
    cfg,
    zone_occupancy,
    initial_temps,
    seconds=5.0
):
    """
    Exact analytical update of the thermal ODE.
    Intended for fast PPO training.
    """

    if seconds < 0:
        raise ValueError("Invalid timestep")

    initial_temps = np.asarray(
        initial_temps, dtype=float
    )

    if initial_temps.shape != (cfg.n_zones,):
        raise ValueError("Invalid temperature shape")

    heating = thermal_parameters(
        cfg, zone_occupancy
    )

    k = WALL_CONDUCTANCE

    if k == 0:
        return initial_temps + heating * seconds

    equilibrium = (
        cfg.ambient_temp + heating / k
    )

    return equilibrium + (
        initial_temps - equilibrium
    ) * np.exp(-k * seconds)


def simulate_thermal(
    cfg: RoomConfig,
    airflow_matrix: np.ndarray,
    zone_occupancy: np.ndarray,
    initial_temps: np.ndarray | None = None
) -> np.ndarray:
    """
    Return marginal perceived cooling contributions.

    Shape: (n_fans, n_zones).

    Values represent comfort-equivalent temperature
    reductions, NOT actual air temperature reductions.

    Marginal contributions are not additive.
    """

    airflow_matrix = np.asarray(
        airflow_matrix, dtype=float
    )

    if airflow_matrix.shape != (
        cfg.n_fans, cfg.n_zones
    ):
        raise ValueError("Invalid airflow matrix shape")

    actual_temps = predict_temperature(
        cfg,
        zone_occupancy,
        initial_temps
    )

    all_on = np.ones(
        cfg.n_fans, dtype=bool
    )

    airflow_all = total_airflow_per_zone(
        airflow_matrix, all_on
    )

    effective_all = effective_temperature(
        actual_temps, airflow_all
    )

    impact = np.zeros(
        (cfg.n_fans, cfg.n_zones)
    )

    for fi in range(cfg.n_fans):

        mask = all_on.copy()
        mask[fi] = False

        airflow_without = total_airflow_per_zone(
            airflow_matrix, mask
        )

        effective_without = effective_temperature(
            actual_temps, airflow_without
        )

        impact[fi] = (
            effective_without - effective_all
        )

    return impact
