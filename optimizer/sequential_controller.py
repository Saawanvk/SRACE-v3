"""
SRACE-v3 sequential controller engine.

Exact action enumeration, reward-matched optimization
and deterministic PPO constraint enforcement.
"""

import numpy as np

from physics.thermal import (
    thermal_step,
    effective_temperature
)

from ml.reward import REWARD_WEIGHTS


class SequentialController:

    def __init__(self, env):

        self.n = env.n_appliances
        self.n_fans = env.n_fans

        if self.n > 20:
            raise ValueError(
                "Enumeration limited to 20 appliances"
            )

        numbers = np.arange(
            2 ** self.n,
            dtype=np.uint64
        )

        bits = np.arange(
            self.n,
            dtype=np.uint64
        )

        self.states = (
            (numbers[:, None] >> bits) & 1
        ).astype(np.int8)

        self.airflow = (
            self.states[:, :self.n_fans]
            @ env.airflow_matrix
        )

        self.lux = (
            self.states[:, self.n_fans:]
            @ env.lux_matrix
            + env.cfg.ambient_lux
        )

        self.power = (
            self.states @ env.appliance_watts
        )

        self.energy_fraction = (
            self.power / env.max_power
        )

        self.target_airflow = (
            env.comfort_targets["min_airflow"]
        )

        self.target_lux = (
            env.comfort_targets["target_lux"]
        )

        self.target_temp = (
            env.comfort_targets["target_temp"]
        )

        self.served = (
            (self.airflow >= self.target_airflow - 1e-8)
            &
            (self.lux >= self.target_lux - 1e-8)
        )

        self.airflow_deficit = np.maximum(
            0.0,
            1.0 - self.airflow / self.target_airflow
        )

        self.lighting_deficit = np.maximum(
            0.0,
            1.0 - self.lux / self.target_lux
        )

        self.bit_weights = (
            2 ** np.arange(self.n, dtype=np.int64)
        )

        self.off = np.zeros(
            self.n, dtype=np.int8
        )

        self.last_decision = {}


    def action_index(self, action):

        action = np.asarray(action)

        if action.shape != (self.n,):
            raise ValueError("Invalid action shape")

        if not np.all(np.isin(action, [0, 1])):
            raise ValueError("Action must be binary")

        return int(action @ self.bit_weights)


    def feasible_mask(self, occupancy):

        occupancy = np.asarray(occupancy)

        if occupancy.shape != (self.served.shape[1],):
            raise ValueError("Invalid occupancy shape")

        if not np.all(np.isfinite(occupancy)):
            raise ValueError("Invalid occupancy values")

        if np.any(occupancy < 0):
            raise ValueError("Negative occupancy")

        occupied = occupancy > 0

        return np.all(
            self.served[:, occupied],
            axis=1
        )


    def is_feasible(self, action, occupancy):

        index = self.action_index(action)

        return bool(
            self.feasible_mask(occupancy)[index]
        )


    def reward_costs(self, env, weights=None):

        weights = (
            REWARD_WEIGHTS
            if weights is None
            else weights
        )

        people = np.asarray(
            env.zone_people,
            dtype=float
        )

        previous = env.appliance_states

        switching = np.abs(
            self.states - previous
        ).sum(axis=1) / self.n

        costs = (
            weights["energy"] * self.energy_fraction
            + weights["switching"] * switching
        )

        total_people = people.sum()

        if total_people == 0:
            return costs

        normalized_people = (
            people / total_people
        )

        next_actual_temp = thermal_step(
            env.cfg,
            env.zone_people,
            env.zone_temps,
            seconds=5
        )

        effective_temps = effective_temperature(
            next_actual_temp[None, :],
            self.airflow
        )

        thermal_discomfort = (
            np.abs(
                effective_temps - self.target_temp
            ) @ normalized_people
        ) / 3.0

        airflow_penalty = (
            self.airflow_deficit
            @ normalized_people
        )

        lighting_penalty = (
            self.lighting_deficit
            @ normalized_people
        )

        costs = (
            costs
            + weights["thermal"] * thermal_discomfort
            + weights["airflow"] * airflow_penalty
            + weights["lighting"] * lighting_penalty
        )

        return costs


    def minimum_power(self, env):

        valid = np.flatnonzero(
            self.feasible_mask(env.zone_people)
        )

        if len(valid) == 0:
            raise RuntimeError(
                "No feasible appliance configuration"
            )

        index = valid[
            np.argmin(self.power[valid])
        ]

        return self.states[index].copy()


    def reward_matched(
        self,
        env,
        constrained=False,
        weights=None
    ):

        costs = self.reward_costs(
            env,
            weights=weights
        )

        if constrained:

            valid = np.flatnonzero(
                self.feasible_mask(
                    env.zone_people
                )
            )

            if len(valid) == 0:
                raise RuntimeError(
                    "No feasible appliance configuration"
                )

            index = valid[
                np.argmin(costs[valid])
            ]

        else:

            index = int(np.argmin(costs))

        return self.states[index].copy()


    def hybrid(self, env, proposed_action):

        proposed_index = self.action_index(
            proposed_action
        )

        proposed_action = self.states[
            proposed_index
        ].copy()

        occupancy = env.zone_people

        valid = self.feasible_mask(
            occupancy
        )

        proposed_feasible = bool(
            valid[proposed_index]
        )

        if occupancy.sum() == 0:

            final_action = self.off.copy()

            reason = "empty_shutdown"

        elif proposed_feasible:

            final_action = proposed_action.copy()

            reason = "ppo_accepted"

        else:

            final_action = self.reward_matched(
                env,
                constrained=True
            )

            reason = "optimizer_correction"

        final_index = self.action_index(
            final_action
        )

        final_feasible = bool(
            valid[final_index]
        )

        if not final_feasible:
            raise RuntimeError(
                "Hybrid action failed verification"
            )

        self.last_decision = {
            "reason": reason,

            "proposed_feasible":
                proposed_feasible,

            "final_feasible":
                final_feasible,

            "action_changed": bool(
                np.any(
                    final_action != proposed_action
                )
            ),

            "corrected_bits": int(
                np.abs(
                    final_action - proposed_action
                ).sum()
            ),

            "proposed_power_w": float(
                self.power[proposed_index]
            ),

            "final_power_w": float(
                self.power[final_index]
            )
        }

        return final_action
