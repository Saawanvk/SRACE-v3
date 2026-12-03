"""
SRACE-v3 persistent simulation and control service.

Python is the authoritative source of room state.
No physical hardware is controlled by this service.
"""

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import time
from threading import RLock
from pathlib import Path

import numpy as np
import torch

from stable_baselines3 import PPO

from core.occupancy_adapter import (
    ZONE_ORDER,
    counts_to_occupancy
)

from ml.gym_env import (
    SRACEEnv,
    TICK_SECONDS,
    MAX_PEOPLE_PER_ZONE
)

from ml.reward import calculate_reward

from optimizer.sequential_controller import (
    SequentialController
)

from optimizer.stable_hybrid_controller import (
    StableHybridController
)


ROOT = Path(__file__).resolve().parent.parent

CONFIG_PATH = ROOT / "config/classroom_real.json"

MODEL_PATH = (
    ROOT
    / "models/srace_v3"
    / "extended_energy2_seed42"
    / "checkpoints/ppo_358400_steps.zip"
)

MODES = (
    "exact",
    "constrained_reward",
    "ppo",
    "hybrid_ppo",
    "stable_hybrid_ppo"
)

DEFAULT_MODE = "stable_hybrid_ppo"


class ControlService:

    def __init__(self):

        self.lock = RLock()

        torch.set_num_threads(2)

        if not MODEL_PATH.is_file():

            raise FileNotFoundError(
                str(MODEL_PATH)
            )

        self.model = PPO.load(
            str(MODEL_PATH),
            device="cpu"
        )

        self.env = SRACEEnv(
            config_path=str(CONFIG_PATH),
            scenario="empty"
        )

        if self.model.observation_space.shape != (
            self.env.observation_space.shape
        ):

            raise RuntimeError(
                "PPO observation shape mismatch"
            )

        if self.model.action_space.shape != (
            self.env.action_space.shape
        ):

            raise RuntimeError(
                "PPO action shape mismatch"
            )

        self.engine = SequentialController(
            self.env
        )

        self.stable = StableHybridController(
            self.engine,
            min_dwell_seconds=60,
            min_reward_improvement=0.02
        )

        self.mode = DEFAULT_MODE

        self.reset()


    def reset(self, seed=42):

        with self.lock:

            self.env.reset(seed=seed)

            self.env.zone_people[:] = 0

            self.stable.reset()

            self.engine.last_decision = {}

            self.pending_occupancy = np.zeros(
                self.env.n_zones,
                dtype=np.int32
            )

            self.occupancy_source = "manual"

            self.outside_detections = 0

            self.steps = 0

            self.energy_wh = 0.0

            self.baseline_energy_wh = 0.0

            self.total_switches = 0

            self.total_reward = 0.0

            self.occupied_steps = 0

            self.feasible_steps = 0

            self.person_steps = 0

            self.served_person_steps = 0

            self.warning_steps = 0

            self.solve_time_ms = 0.0

            self.last_reward = 0.0

            self.last_decision = {
                "reason": "reset"
            }

            self.applied_mode = self.mode

            return self.state()


    def set_mode(self, mode):

        with self.lock:

            if mode not in MODES:

                raise ValueError(
                    f"Unknown mode: {mode}"
                )

            if mode != self.mode:

                self.mode = mode

                self.stable.reset()

            return {
                "mode": self.mode,
                "available_modes": list(MODES)
            }


    def set_occupancy(
        self,
        values,
        source="manual",
        outside=0
    ):

        with self.lock:

            values = np.asarray(values)

            if values.shape != (
                self.env.n_zones,
            ):

                raise ValueError(
                    "Exactly six zone counts required"
                )

            if not np.all(np.isfinite(values)):

                raise ValueError(
                    "Non-finite occupancy"
                )

            if np.any(values < 0):

                raise ValueError(
                    "Negative occupancy"
                )

            if np.any(
                values != np.floor(values)
            ):

                raise ValueError(
                    "Occupancy must be integer"
                )

            if np.any(values > 1000):

                raise ValueError(
                    "Occupancy exceeds service limit"
                )

            self.pending_occupancy = (
                values.astype(np.int32)
            )

            self.occupancy_source = source

            self.outside_detections = int(
                outside
            )

            return {
                "status": "accepted",
                "zone_people":
                    self.pending_occupancy.tolist(),
                "zone_order": list(ZONE_ORDER),
                "total_people": int(
                    self.pending_occupancy.sum()
                ),
                "source": source,
                "outside_detections":
                    self.outside_detections,
                "pending": True,
                "out_of_training_range": bool(
                    np.any(
                        values > MAX_PEOPLE_PER_ZONE
                    )
                )
            }


    def set_camera_occupancy(
        self,
        counts,
        outside=0
    ):

        if set(counts) != set(ZONE_ORDER):

            raise ValueError(
                "Camera counts must contain Z1-Z6"
            )

        occupancy = counts_to_occupancy(
            counts
        )

        return self.set_occupancy(
            occupancy,
            source="camera",
            outside=outside
        )


    def predict(self):

        observation = (
            self.env._get_observation()
        )

        action, _ = self.model.predict(
            observation,
            deterministic=True
        )

        return np.asarray(
            action,
            dtype=np.int8
        )


    def choose_action(self):

        env = self.env

        mode = self.mode

        decision = {"reason": mode}

        if mode == "exact":

            action = self.engine.minimum_power(
                env
            )

        elif mode == "constrained_reward":

            action = self.engine.reward_matched(
                env,
                constrained=True
            )

        elif mode == "ppo":

            action = self.predict()

        elif mode == "hybrid_ppo":

            action = self.engine.hybrid(
                env,
                self.predict()
            )

            decision = dict(
                self.engine.last_decision
            )

        elif mode == "stable_hybrid_ppo":

            action = self.stable.choose(
                env,
                self.predict()
            )

            decision = dict(
                self.stable.last_decision
            )

        else:

            raise RuntimeError(
                "Invalid controller mode"
            )

        return action, decision


    def step(self):

        with self.lock:

            env = self.env

            env.zone_people = (
                self.pending_occupancy.copy()
            )

            previous = (
                env.appliance_states.copy()
            )

            env.step_count = self.steps

            start = time.perf_counter()

            action, decision = (
                self.choose_action()
            )

            self.solve_time_ms = (
                time.perf_counter() - start
            ) * 1000

            if not env.action_space.contains(
                action
            ):

                raise RuntimeError(
                    "Invalid controller action"
                )

            feasible = self.engine.is_feasible(
                action,
                env.zone_people
            )

            if self.mode != "ppo" and not feasible:

                raise RuntimeError(
                    "Hard constraint violation"
                )

            env.prev_appliance_states = previous

            env.appliance_states = (
                action.astype(np.int8)
            )

            # Use the validated physics tick directly.
            # Do not advance synthetic occupancy trajectories.

            env._physics_tick()

            reward = calculate_reward(
                env.appliance_states,
                previous,
                env.appliance_watts,
                env.zone_people,
                env.zone_effective_temps,
                env.zone_airflow,
                env.zone_lux,
                env.comfort_targets
            )

            self.last_reward = float(reward)

            self.total_reward += float(reward)

            power = float(
                action @ env.appliance_watts
            )

            switches = int(
                np.abs(
                    action - previous
                ).sum()
            )

            self.energy_wh += (
                power * TICK_SECONDS / 3600
            )

            self.baseline_energy_wh += (
                env.max_power
                * TICK_SECONDS / 3600
            )

            self.total_switches += switches

            self.steps += 1

            env.step_count = self.steps

            self.applied_mode = self.mode

            self.last_decision = decision

            occupied = env.zone_people > 0

            index = self.engine.action_index(
                action
            )

            served = self.engine.served[index]

            if np.any(occupied):

                self.occupied_steps += 1

                self.feasible_steps += int(
                    feasible
                )

                self.person_steps += int(
                    env.zone_people.sum()
                )

                self.served_person_steps += int(
                    env.zone_people[served].sum()
                )

                if np.any(
                    env.zone_co2[occupied] > 1000
                ):

                    self.warning_steps += 1

            return self.state()


    def metrics(self):

        with self.lock:

            baseline = self.baseline_energy_wh

            return {
                "steps": self.steps,

                "simulated_seconds":
                    self.steps * TICK_SECONDS,

                "energy_wh":
                    self.energy_wh,

                "baseline_energy_wh":
                    baseline,

                "energy_saved_wh":
                    baseline - self.energy_wh,

                "energy_reduction_pct": (
                    100 * (
                        1 - self.energy_wh / baseline
                    )
                    if baseline > 0
                    else None
                ),

                "total_switches":
                    self.total_switches,

                "total_reward":
                    self.total_reward,

                "occupied_steps":
                    self.occupied_steps,

                "feasibility_pct": (
                    100 * self.feasible_steps
                    / self.occupied_steps
                    if self.occupied_steps
                    else None
                ),

                "occupant_service_pct": (
                    100 * self.served_person_steps
                    / self.person_steps
                    if self.person_steps
                    else None
                ),

                "ventilation_warning_pct": (
                    100 * self.warning_steps
                    / self.occupied_steps
                    if self.occupied_steps
                    else None
                )
            }


    def state(self):

        with self.lock:

            env = self.env

            cfg = env.cfg

            action = env.appliance_states

            index = self.engine.action_index(
                action
            )

            served = self.engine.served[index]

            occupied = env.zone_people > 0

            zones = []

            for i, zone in enumerate(cfg.zones):

                zones.append({
                    "index": i,
                    "id": ZONE_ORDER[i],
                    "row": int(zone.row),
                    "col": int(zone.col),
                    "cx": float(zone.cx),
                    "cy": float(zone.cy),
                    "occupancy": int(
                        env.zone_people[i]
                    ),
                    "covered": bool(
                        occupied[i] and served[i]
                    ),
                    "airflow_ms": float(
                        env.zone_airflow[i]
                    ),
                    "lux": float(
                        env.zone_lux[i]
                    ),
                    "temperature_c": float(
                        env.zone_temps[i]
                    ),
                    "effective_temperature_c":
                        float(
                            env.zone_effective_temps[i]
                        ),
                    "co2_ppm": float(
                        env.zone_co2[i]
                    )
                })

            appliances = []

            for i, appliance in enumerate(
                cfg.fans + cfg.lights
            ):

                appliances.append({
                    "id": appliance.id,
                    "type": (
                        "fan"
                        if i < env.n_fans
                        else "light"
                    ),
                    "x": float(appliance.x),
                    "y": float(appliance.y),
                    "power_watts": float(
                        appliance.power_watts
                    ),
                    "active": bool(action[i])
                })

            power = float(
                action @ env.appliance_watts
            )

            return {
                "room_name": cfg.name,

                "dimensions": {
                    "width": float(cfg.width),
                    "depth": float(cfg.depth),
                    "ceiling_height": float(
                        cfg.ceiling_height
                    )
                },

                "zones": zones,

                "zone_order": list(ZONE_ORDER),

                "appliances": appliances,

                "action": action.tolist(),

                "total_power_watts": power,

                "max_power_watts": float(
                    env.max_power
                ),

                "power_saved_pct": (
                    100 * (
                        1 - power / env.max_power
                    )
                ),

                "solver": self.applied_mode,

                "requested_mode": self.mode,

                "solve_time_ms":
                    self.solve_time_ms,

                "occupied_zone_count": int(
                    occupied.sum()
                ),

                "total_people": int(
                    env.zone_people.sum()
                ),

                "avg_temp": float(
                    env.zone_temps.mean()
                ),

                "avg_effective_temp": float(
                    env.zone_effective_temps.mean()
                ),

                "avg_co2": float(
                    env.zone_co2.mean()
                ),

                "avg_lux": float(
                    env.zone_lux.mean()
                ),

                "feasible": bool(
                    np.all(served[occupied])
                ),

                "ventilation_warning": bool(
                    np.any(
                        env.zone_co2[occupied] > 1000
                    )
                ),

                "occupancy_source":
                    self.occupancy_source,

                "outside_detections":
                    self.outside_detections,

                "pending_zone_people":
                    self.pending_occupancy.tolist(),

                "occupancy_pending": bool(
                    np.any(
                        self.pending_occupancy
                        != env.zone_people
                    )
                ),

                "out_of_training_range": bool(
                    np.any(
                        env.zone_people
                        > MAX_PEOPLE_PER_ZONE
                    )
                ),

                "reward": self.last_reward,

                "decision":
                    dict(self.last_decision),

                "metrics": self.metrics(),

                "simulation_only": True
            }


    def compare(self):

        with self.lock:

            env = self.env

            previous_people = (
                env.zone_people.copy()
            )

            previous_decision = dict(
                self.engine.last_decision
            )

            try:

                env.zone_people = (
                    self.pending_occupancy.copy()
                )

                proposed = self.predict()

                actions = {
                    "exact":
                        self.engine.minimum_power(env),

                    "constrained_reward":
                        self.engine.reward_matched(
                            env,
                            constrained=True
                        ),

                    "ppo": proposed,

                    "hybrid_ppo":
                        self.engine.hybrid(
                            env,
                            proposed
                        )
                }

                results = {}

                for name, action in actions.items():

                    power = float(
                        action @ env.appliance_watts
                    )

                    results[name] = {
                        "action": action.tolist(),

                        "total_power_watts": power,

                        "power_saved_pct": (
                            100 * (
                                1 - power
                                / env.max_power
                            )
                        ),

                        "feasible":
                            self.engine.is_feasible(
                                action,
                                env.zone_people
                            )
                    }

                return {
                    "preview": True,
                    "zone_people":
                        env.zone_people.tolist(),
                    "controllers": results
                }

            finally:

                env.zone_people = previous_people

                self.engine.last_decision = (
                    previous_decision
                )


    def close(self):

        with self.lock:

            self.env.close()
