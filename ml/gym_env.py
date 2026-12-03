"""
SRACE-v3 Gymnasium environment.

Six-zone classroom with dynamic synthetic occupancy,
verified physics and multi-objective reward.
"""

from pathlib import Path

import gymnasium as gym
from gymnasium import spaces
import numpy as np

from core.room_config import load_config
from core.occupancy_adapter import validate_config

from physics.airflow import (
    compute_airflow_matrix,
    total_airflow_per_zone
)

from physics.lighting import (
    compute_lux_matrix,
    total_lux_per_zone
)

from physics.thermal import (
    thermal_step,
    effective_temperature
)

from physics.co2_model import co2_step

from ml.reward import calculate_reward


PROJECT_ROOT = Path(__file__).resolve().parents[1]

CONFIG_PATH = (
    PROJECT_ROOT / "config/classroom_real.json"
)

MAX_STEPS = 360
TICK_SECONDS = 5
OCCUPANCY_UPDATE_STEPS = 12

MAX_PEOPLE_PER_ZONE = 8
MAX_TEMP = 45.0
MAX_CO2 = 3000.0
MAX_LUX = 500.0
MAX_AIRFLOW = 5.0


class SRACEEnv(gym.Env):

    metadata = {"render_modes": []}

    def __init__(
        self,
        config_path=None,
        scenario="random",
        max_steps=MAX_STEPS
    ):

        super().__init__()

        self.cfg = load_config(
            str(config_path or CONFIG_PATH)
        )

        validate_config(self.cfg)

        self.n_zones = self.cfg.n_zones
        self.n_fans = self.cfg.n_fans
        self.n_lights = self.cfg.n_lights
        self.n_projectors = self.cfg.n_projectors

        if (
            self.n_fans != 6
            or self.n_lights != 6
            or self.n_projectors != 0
        ):
            raise ValueError(
                "SRACE-v3 requires six fans, "
                "six lights and no projectors"
            )

        self.n_appliances = (
            self.n_fans + self.n_lights
        )

        self.max_steps = int(max_steps)

        if self.max_steps <= 0:
            raise ValueError("Invalid episode length")

        self.scenario = scenario

        self.airflow_matrix = compute_airflow_matrix(
            self.cfg
        )

        self.lux_matrix = compute_lux_matrix(
            self.cfg
        )

        self.appliance_watts = np.array(
            [
                f.power_watts
                for f in self.cfg.fans
            ] + [
                l.power_watts
                for l in self.cfg.lights
            ],
            dtype=float
        )

        self.max_power = float(
            self.appliance_watts.sum()
        )

        self.comfort_targets = {
            "target_temp":
                self.cfg.comfort.target_temp_c,
            "target_lux":
                self.cfg.comfort.target_lux,
            "min_airflow":
                self.cfg.comfort.min_airflow_ms
        }

        self.action_space = spaces.MultiBinary(
            self.n_appliances
        )

        self.observation_space = spaces.Box(
            low=0.0,
            high=1.0,
            shape=(
                5 * self.n_zones
                + self.n_appliances,
            ),
            dtype=np.float32
        )

        self.valid_scenarios = (
            "empty",
            "sparse",
            "full",
            "stable",
            "arrivals",
            "departures",
            "dynamic"
        )

        if (
            scenario != "random"
            and scenario not in self.valid_scenarios
        ):
            raise ValueError("Unknown scenario")

        self.step_count = 0
        self._episode_done = True

    # --------------------------------------
    # SYNTHETIC OCCUPANCY
    # --------------------------------------

    def _sample_occupancy(self, n_occupied):

        occupancy = np.zeros(
            self.n_zones, dtype=np.int32
        )

        chosen = self.np_random.choice(
            self.n_zones,
            size=n_occupied,
            replace=False
        )

        occupancy[chosen] = (
            self.np_random.integers(
                1,
                MAX_PEOPLE_PER_ZONE + 1,
                size=n_occupied
            )
        )

        return occupancy

    def _generate_trajectory(self):

        mode = self.scenario

        if mode == "random":
            mode = str(
                self.np_random.choice(
                    self.valid_scenarios
                )
            )

        self.active_scenario = mode

        if mode == "empty":
            people = np.zeros(
                self.n_zones, dtype=np.int32
            )

        elif mode == "sparse":
            people = self._sample_occupancy(
                int(self.np_random.integers(1, 3))
            )

        elif mode == "full":
            people = self.np_random.integers(
                4, 9, size=self.n_zones
            ).astype(np.int32)

        elif mode == "arrivals":
            people = np.zeros(
                self.n_zones, dtype=np.int32
            )

        elif mode == "departures":
            people = self.np_random.integers(
                4, 9, size=self.n_zones
            ).astype(np.int32)

        else:
            people = self._sample_occupancy(
                int(
                    self.np_random.integers(
                        1, self.n_zones + 1
                    )
                )
            )

        trajectory = np.empty(
            (self.max_steps + 1, self.n_zones),
            dtype=np.int32
        )

        for step in range(self.max_steps + 1):

            if (
                step > 0
                and step % OCCUPANCY_UPDATE_STEPS == 0
            ):

                if mode == "arrivals":

                    changes = self.np_random.integers(
                        0, 2, size=self.n_zones
                    )

                    people = people + changes

                elif mode == "departures":

                    changes = self.np_random.integers(
                        0, 2, size=self.n_zones
                    )

                    people = people - changes

                elif mode == "dynamic":

                    changes = self.np_random.integers(
                        -1, 2, size=self.n_zones
                    )

                    people = people + changes

                people = np.clip(
                    people,
                    0,
                    MAX_PEOPLE_PER_ZONE
                )

            trajectory[step] = people

        return trajectory

    # --------------------------------------
    # RESET
    # --------------------------------------

    def reset(self, seed=None, options=None):

        super().reset(seed=seed)

        self.step_count = 0
        self._episode_done = False

        self.occupancy_trajectory = (
            self._generate_trajectory()
        )

        self.zone_people = (
            self.occupancy_trajectory[0].copy()
        )

        self.zone_temps = (
            self.cfg.ambient_temp
            + self.np_random.uniform(
                -1.0, 2.0, size=self.n_zones
            )
        )

        self.zone_co2 = (
            self.cfg.ambient_co2
            + self.np_random.uniform(
                0.0, 100.0, size=self.n_zones
            )
        )

        self.zone_lux = np.full(
            self.n_zones,
            self.cfg.ambient_lux,
            dtype=float
        )

        self.zone_airflow = np.zeros(
            self.n_zones, dtype=float
        )

        self.zone_effective_temps = (
            self.zone_temps.copy()
        )

        self.appliance_states = np.zeros(
            self.n_appliances, dtype=np.int8
        )

        self.prev_appliance_states = (
            self.appliance_states.copy()
        )

        self.cumulative_energy_wh = 0.0
        self.cumulative_switches = 0

        return self._get_observation(), {
            "scenario": self.active_scenario
        }

    # --------------------------------------
    # PHYSICS UPDATE
    # --------------------------------------

    def _physics_tick(self):

        fan_states = self.appliance_states[
            :self.n_fans
        ]

        light_states = self.appliance_states[
            self.n_fans:
        ]

        self.zone_airflow = total_airflow_per_zone(
            self.airflow_matrix,
            fan_states
        )

        self.zone_lux = total_lux_per_zone(
            self.lux_matrix,
            light_states,
            self.cfg.ambient_lux
        )

        self.zone_temps = thermal_step(
            self.cfg,
            self.zone_people,
            self.zone_temps,
            seconds=TICK_SECONDS
        )

        self.zone_co2 = co2_step(
            self.cfg,
            self.zone_people,
            self.zone_co2,
            seconds=TICK_SECONDS
        )

        self.zone_effective_temps = (
            effective_temperature(
                self.zone_temps,
                self.zone_airflow
            )
        )

    # --------------------------------------
    # OBSERVATION
    # --------------------------------------

    def _get_observation(self):

        obs = np.concatenate([
            self.zone_people / MAX_PEOPLE_PER_ZONE,
            self.zone_temps / MAX_TEMP,
            self.zone_co2 / MAX_CO2,
            self.zone_lux / MAX_LUX,
            self.zone_airflow / MAX_AIRFLOW,
            self.appliance_states
        ])

        return np.clip(
            obs, 0.0, 1.0
        ).astype(np.float32)

    # --------------------------------------
    # ACTION AND REWARD
    # --------------------------------------

    def step(self, action):

        if self._episode_done:
            raise RuntimeError(
                "Call reset before starting a new episode"
            )

        action = np.asarray(action)

        if not self.action_space.contains(action):
            raise ValueError("Invalid appliance action")

        self.prev_appliance_states = (
            self.appliance_states.copy()
        )

        self.appliance_states = action.astype(
            np.int8, copy=True
        )

        self._physics_tick()

        reward, components = calculate_reward(
            appliance_states=self.appliance_states,
            prev_appliance_states=(
                self.prev_appliance_states
            ),
            appliance_watts=self.appliance_watts,
            zone_people=self.zone_people,
            zone_effective_temps=(
                self.zone_effective_temps
            ),
            zone_airflow=self.zone_airflow,
            zone_lux=self.zone_lux,
            comfort_targets=self.comfort_targets,
            return_components=True
        )

        power = float(
            np.dot(
                self.appliance_states,
                self.appliance_watts
            )
        )

        energy_wh = (
            power * TICK_SECONDS / 3600.0
        )

        switches = int(
            np.abs(
                self.appliance_states
                - self.prev_appliance_states
            ).sum()
        )

        self.cumulative_energy_wh += energy_wh
        self.cumulative_switches += switches

        occupied = self.zone_people > 0

        airflow_ok = (
            self.zone_airflow
            >= self.cfg.comfort.min_airflow_ms - 1e-8
        )

        lighting_ok = (
            self.zone_lux
            >= self.cfg.comfort.target_lux - 1e-8
        )

        served = airflow_ok & lighting_ok

        total_people = int(self.zone_people.sum())

        n_occupied = int(occupied.sum())

        n_served = int(
            (served & occupied).sum()
        )

        feasible = bool(
            np.all(served[occupied])
        )

        if total_people > 0:

            occupant_service = float(
                self.zone_people[served].sum()
                / total_people
            )

            weighted_effective_temp = float(
                np.average(
                    self.zone_effective_temps,
                    weights=self.zone_people
                )
            )

            discomfort = float(
                np.average(
                    np.abs(
                        self.zone_effective_temps
                        - self.cfg.comfort.target_temp_c
                    ),
                    weights=self.zone_people
                )
            )

            max_occupied_co2 = float(
                self.zone_co2[occupied].max()
            )

        else:

            occupant_service = 1.0
            weighted_effective_temp = np.nan
            discomfort = np.nan
            max_occupied_co2 = np.nan

        info = {
            "scenario": self.active_scenario,
            "total_power_w": power,
            "energy_wh": energy_wh,
            "cumulative_energy_wh":
                self.cumulative_energy_wh,
            "n_active":
                int(self.appliance_states.sum()),
            "switches": switches,
            "cumulative_switches":
                self.cumulative_switches,
            "total_people": total_people,
            "n_occupied": n_occupied,
            "n_served": n_served,
            "feasible": feasible,
            "coverage_fraction": (
                n_served / n_occupied
                if n_occupied else 1.0
            ),
            "occupant_service_fraction":
                occupant_service,
            "avg_temp":
                float(self.zone_temps.mean()),
            "avg_co2":
                float(self.zone_co2.mean()),
            "weighted_effective_temp":
                weighted_effective_temp,
            "weighted_discomfort_c":
                discomfort,
            "max_occupied_co2":
                max_occupied_co2,
            "ventilation_warning": bool(
                total_people > 0
                and max_occupied_co2
                > self.cfg.comfort.max_co2_ppm
            ),
            "reward_components": components,
            "occupancy": self.zone_people.copy(),
            "airflow": self.zone_airflow.copy(),
            "lux": self.zone_lux.copy(),
            "actual_temps": self.zone_temps.copy(),
            "effective_temps":
                self.zone_effective_temps.copy(),
            "co2": self.zone_co2.copy()
        }

        self.step_count += 1

        terminated = False

        truncated = (
            self.step_count >= self.max_steps
        )

        self._episode_done = truncated

        # Reveal occupancy for the next decision only
        # after evaluating the current action.

        self.zone_people = (
            self.occupancy_trajectory[
                self.step_count
            ].copy()
        )

        return (
            self._get_observation(),
            reward,
            terminated,
            truncated,
            info
        )
