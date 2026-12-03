
"""
airflow.py — Gaussian decay fan airflow model.

Each fan produces a peak airflow at its centre
that decreases with horizontal distance.

Formula:
    v(f, z) = v_peak * exp(-d^2 / (2 * sigma^2))

where:
    sigma = airflow_radius / 2

The configured radius is a characteristic decay
distance, not a hard airflow boundary.

Returns an airflow matrix of shape
(n_fans, n_zones) in m/s.

This is an empirical airflow approximation,
not a computational fluid dynamics model.
"""

import numpy as np

from core.room_config import RoomConfig


def compute_airflow_matrix(
    cfg: RoomConfig
) -> np.ndarray:
    """
    Calculate airflow contribution from each
    fan to each zone centre.

    Returns:
        Matrix of shape (n_fans, n_zones).
        All values are in m/s.
    """

    n_fans = cfg.n_fans
    n_zones = cfg.n_zones

    matrix = np.zeros(
        (n_fans, n_zones),
        dtype=float
    )

    for fi, fan in enumerate(cfg.fans):

        if fan.airflow_radius <= 0:
            raise ValueError(
                f"Invalid airflow radius for {fan.id}"
            )

        if fan.airflow_peak_ms < 0:
            raise ValueError(
                f"Invalid peak airflow for {fan.id}"
            )

        sigma = fan.airflow_radius / 2.0

        for zi, zone in enumerate(cfg.zones):

            dx = fan.x - zone.cx
            dy = fan.y - zone.cy

            dist_sq = dx * dx + dy * dy

            matrix[fi, zi] = (
                fan.airflow_peak_ms
                * np.exp(
                    -dist_sq / (2.0 * sigma * sigma)
                )
            )

    return matrix


def total_airflow_per_zone(
    airflow_matrix: np.ndarray,
    active_fans: np.ndarray
) -> np.ndarray:
    """
    Estimate combined airflow from active fans.

    Uses additive scalar airflow contributions
    as a simplified simulation approximation.

    Args:
        airflow_matrix:
            Shape (n_fans, n_zones).

        active_fans:
            Boolean or binary 0/1 array.

    Returns:
        Array of shape (n_zones,) in m/s.
    """

    airflow_matrix = np.asarray(
        airflow_matrix,
        dtype=float
    )

    active_fans = np.asarray(active_fans)

    if airflow_matrix.ndim != 2:
        raise ValueError(
            "Airflow matrix must be two-dimensional."
        )

    if active_fans.shape != (airflow_matrix.shape[0],):
        raise ValueError(
            "Active fan vector size mismatch."
        )

    if not np.all(
        np.isin(active_fans, [0, 1])
    ):
        raise ValueError(
            "Fan states must be binary."
        )

    active_fans = active_fans.astype(bool)

    return airflow_matrix[active_fans].sum(axis=0)
