
"""
lighting.py — Lambertian illuminance model
for ceiling-mounted classroom fixtures.

Illuminance at the working plane:

    E = (Phi * cos(theta)^4) / (pi * h^2)

where:
    Phi = luminous flux in lumens
    h = vertical distance above working plane
    theta = angle from downward vertical

Returns a matrix of shape (n_lights, n_zones).
"""

import numpy as np

from core.room_config import RoomConfig


# Standard assumed classroom desk height (m)
WORKING_PLANE_HEIGHT = 0.75


def compute_lux_matrix(
    cfg: RoomConfig,
    working_plane_height: float = WORKING_PLANE_HEIGHT
) -> np.ndarray:
    """
    Calculate illuminance contribution from
    each light to each zone centre.

    Returns:
        Matrix of shape (n_lights, n_zones).
        All values are in lux.
    """

    if working_plane_height < 0:
        raise ValueError(
            "Working plane height cannot be negative."
        )

    n_lights = cfg.n_lights
    n_zones = cfg.n_zones

    matrix = np.zeros(
        (n_lights, n_zones),
        dtype=float
    )

    for li, light in enumerate(cfg.lights):

        h = (
            light.height_above_floor
            - working_plane_height
        )

        if h <= 0:
            raise ValueError(
                f"Invalid mounting height for {light.id}"
            )

        h_sq = h * h

        for zi, zone in enumerate(cfg.zones):

            dx = light.x - zone.cx
            dy = light.y - zone.cy

            horiz_dist_sq = dx * dx + dy * dy

            total_dist_sq = horiz_dist_sq + h_sq

            cos_theta = h / np.sqrt(total_dist_sq)

            # Normalized Lambertian illumination

            matrix[li, zi] = (
                light.lumens * cos_theta**4
            ) / (
                np.pi * h_sq
            )

    return matrix


def total_lux_per_zone(
    lux_matrix: np.ndarray,
    active_lights: np.ndarray,
    ambient_lux: float = 0.0
) -> np.ndarray:
    """
    Calculate total illumination per zone.

    Args:
        lux_matrix:
            Shape (n_lights, n_zones).

        active_lights:
            Boolean or binary 0/1 array.

        ambient_lux:
            Background illumination.

    Returns:
        Array of shape (n_zones,).
    """

    lux_matrix = np.asarray(
        lux_matrix,
        dtype=float
    )

    active_lights = np.asarray(active_lights)

    if lux_matrix.ndim != 2:
        raise ValueError(
            "Lux matrix must be two-dimensional."
        )

    if active_lights.shape != (lux_matrix.shape[0],):
        raise ValueError(
            "Active light vector size mismatch."
        )

    if not np.all(
        np.isin(active_lights, [0, 1])
    ):
        raise ValueError(
            "Light states must be binary."
        )

    active_lights = active_lights.astype(bool)

    return (
        lux_matrix[active_lights].sum(axis=0)
        + ambient_lux
    )
