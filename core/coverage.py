"""
coverage.py - Continuous appliance service evaluation.

An occupied zone is served only when both its airflow
and illumination requirements are satisfied.

Binary coverage is retained for legacy compatibility,
but is not used to determine optimization feasibility.
"""

import numpy as np

from core.room_config import RoomConfig


class CoverageResult:

    def __init__(
        self,
        cfg: RoomConfig,
        airflow_matrix: np.ndarray,
        thermal_impact: np.ndarray,
        co2_reduction: np.ndarray,
        lux_matrix: np.ndarray,
        occupied_zones: set[int],
    ):

        self.cfg = cfg

        if cfg.n_projectors != 0:
            raise ValueError(
                "This evaluator supports fans and lights only"
            )

        self.airflow_matrix = np.asarray(
            airflow_matrix, dtype=float
        )

        self.thermal_impact = np.asarray(
            thermal_impact, dtype=float
        )

        self.co2_reduction = np.asarray(
            co2_reduction, dtype=float
        )

        self.lux_matrix = np.asarray(
            lux_matrix, dtype=float
        )

        self.occupied_zones = set(occupied_zones)

        self.occupied_indices = np.array(
            sorted(self.occupied_zones), dtype=int
        )

        if any(
            zi < 0 or zi >= cfg.n_zones
            for zi in self.occupied_zones
        ):
            raise ValueError("Invalid occupied zone index")

        self.appliance_ids = (
            [f.id for f in cfg.fans]
            + [l.id for l in cfg.lights]
        )

        self.appliance_watts = np.array(
            [f.power_watts for f in cfg.fans]
            + [l.power_watts for l in cfg.lights],
            dtype=float
        )

        self.n_appliances = len(self.appliance_ids)

        self.target_airflow = cfg.comfort.min_airflow_ms
        self.target_lux = cfg.comfort.target_lux
        self.ambient_lux = cfg.ambient_lux

        if self.target_airflow <= 0 or self.target_lux <= 0:
            raise ValueError("Comfort targets must be positive")

        if np.any(self.appliance_watts <= 0):
            raise ValueError("Appliance wattages must be positive")

        expected_fan_shape = (
            cfg.n_fans, cfg.n_zones
        )

        expected_light_shape = (
            cfg.n_lights, cfg.n_zones
        )

        if self.airflow_matrix.shape != expected_fan_shape:
            raise ValueError("Invalid airflow matrix shape")

        if self.thermal_impact.shape != expected_fan_shape:
            raise ValueError("Invalid thermal matrix shape")

        if self.co2_reduction.shape != expected_fan_shape:
            raise ValueError("Invalid CO2 matrix shape")

        if self.lux_matrix.shape != expected_light_shape:
            raise ValueError("Invalid lux matrix shape")

        for matrix in (
            self.airflow_matrix,
            self.lux_matrix,
        ):
            if not np.all(np.isfinite(matrix)):
                raise ValueError("Non-finite physics values")

            if np.any(matrix < 0):
                raise ValueError("Negative physics contributions")

        # Legacy diagnostic coverage only.
        self.binary = self._build_binary_coverage(cfg)

    def _build_binary_coverage(self, cfg):

        fan_binary = (
            self.airflow_matrix >= self.target_airflow
        ).astype(int)

        light_binary = (
            self.lux_matrix >= 20.0
        ).astype(int)

        return np.vstack([
            fan_binary,
            light_binary
        ])

    def covered_zones(self, appliance_idx):

        return set(
            np.where(
                self.binary[appliance_idx] == 1
            )[0]
        )

    def evaluate(self, states):

        states = np.asarray(states)

        if states.shape != (self.n_appliances,):
            raise ValueError("Invalid appliance state shape")

        if not np.all(np.isin(states, [0, 1])):
            raise ValueError("States must be binary")

        states = states.astype(np.int8)

        fan_states = states[:self.cfg.n_fans]

        light_states = states[
            self.cfg.n_fans:
        ]

        airflow = (
            fan_states @ self.airflow_matrix
        )

        lux = (
            light_states @ self.lux_matrix
            + self.ambient_lux
        )

        airflow_ok = (
            airflow >= self.target_airflow - 1e-8
        )

        lighting_ok = (
            lux >= self.target_lux - 1e-8
        )

        served = airflow_ok & lighting_ok

        zones_covered = (
            set(np.where(served)[0])
            & self.occupied_zones
        )

        uncovered = (
            self.occupied_zones - zones_covered
        )

        occ = self.occupied_indices

        airflow_deficit = np.maximum(
            0.0,
            1.0 - airflow[occ] / self.target_airflow
        )

        lighting_deficit = np.maximum(
            0.0,
            1.0 - lux[occ] / self.target_lux
        )

        total_deficit = float(
            airflow_deficit.sum()
            + lighting_deficit.sum()
        )

        n_occupied = len(occ)

        coverage_fraction = (
            len(zones_covered) / n_occupied
            if n_occupied else 1.0
        )

        selected_indices = [
            int(i)
            for i in np.flatnonzero(states)
        ]

        return {
            "states": states.copy(),
            "selected": [
                self.appliance_ids[i]
                for i in selected_indices
            ],
            "selected_indices": selected_indices,
            "total_watts": float(
                states @ self.appliance_watts
            ),
            "zones_covered": zones_covered,
            "uncovered_zones": uncovered,
            "coverage_fraction": coverage_fraction,
            "feasible": len(uncovered) == 0,
            "airflow": airflow,
            "lux": lux,
            "airflow_ok": airflow_ok,
            "lighting_ok": lighting_ok,
            "total_deficit": total_deficit,
        }

    def print_summary(self):

        all_on = np.ones(
            self.n_appliances, dtype=np.int8
        )

        result = self.evaluate(all_on)

        print("\nContinuous coverage summary")
        print("Occupied zones:", self.occupied_zones)
        print("Maximum power:", result["total_watts"])
        print("All-on airflow:", result["airflow"])
        print("All-on illumination:", result["lux"])
        print("All-on feasible:", result["feasible"])

        if not result["feasible"]:
            print(
                "Unserviceable occupied zones:",
                result["uncovered_zones"]
            )
