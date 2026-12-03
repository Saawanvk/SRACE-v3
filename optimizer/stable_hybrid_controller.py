"""
SRACE-v3 stabilized hybrid PPO controller.

Preserves hard airflow and lighting constraints
while reducing discretionary appliance switching.
"""

import numpy as np

from ml.gym_env import TICK_SECONDS


class StableHybridController:

    def __init__(
        self,
        engine,
        min_dwell_seconds=60,
        min_reward_improvement=0.02
    ):

        if min_dwell_seconds < 0:
            raise ValueError("Invalid dwell time")

        if min_reward_improvement < 0:
            raise ValueError("Invalid reward margin")

        self.engine = engine

        self.min_dwell_seconds = (
            min_dwell_seconds
        )

        self.min_reward_improvement = (
            min_reward_improvement
        )

        self.last_switch_step = None

        self.last_decision = {}


    def reset(self):

        self.last_switch_step = None

        self.last_decision = {}


    def choose(self, env, proposed_action):

        engine = self.engine

        previous = np.asarray(
            env.appliance_states,
            dtype=np.int8
        ).copy()

        candidate = engine.hybrid(
            env,
            proposed_action
        )

        original = dict(
            engine.last_decision
        )

        previous_index = engine.action_index(
            previous
        )

        candidate_index = engine.action_index(
            candidate
        )

        previous_feasible = engine.is_feasible(
            previous,
            env.zone_people
        )

        step = env.step_count

        elapsed = (
            float("inf")
            if self.last_switch_step is None
            else (
                step - self.last_switch_step
            ) * TICK_SECONDS
        )

        final_action = candidate.copy()

        improvement = None

        if env.zone_people.sum() == 0:

            final_action = engine.off.copy()

            reason = "empty_shutdown"

        elif not previous_feasible:

            reason = "mandatory_service_change"

        elif np.array_equal(
            previous,
            candidate
        ):

            reason = "unchanged"

        elif elapsed < self.min_dwell_seconds:

            final_action = previous.copy()

            reason = "dwell_hold"

        else:

            costs = engine.reward_costs(env)

            improvement = float(
                costs[previous_index]
                - costs[candidate_index]
            )

            if improvement < (
                self.min_reward_improvement
            ):

                final_action = previous.copy()

                reason = "hysteresis_hold"

            else:

                reason = "beneficial_change"

        final_index = engine.action_index(
            final_action
        )

        final_feasible = engine.is_feasible(
            final_action,
            env.zone_people
        )

        if not final_feasible:

            raise RuntimeError(
                "Stabilized action is infeasible"
            )

        changed_from_previous = bool(
            np.any(final_action != previous)
        )

        if changed_from_previous:

            self.last_switch_step = step

        proposed = np.asarray(
            proposed_action,
            dtype=np.int8
        )

        self.last_decision = {
            "reason": reason,

            "original_hybrid_reason":
                original["reason"],

            "proposed_feasible":
                original["proposed_feasible"],

            "previous_feasible":
                previous_feasible,

            "final_feasible":
                final_feasible,

            "action_changed": bool(
                np.any(final_action != proposed)
            ),

            "changed_from_previous":
                changed_from_previous,

            "stability_override": bool(
                np.any(final_action != candidate)
            ),

            "corrected_bits": int(
                np.abs(
                    final_action - proposed
                ).sum()
            ),

            "reward_improvement":
                improvement,

            "proposed_power_w":
                original["proposed_power_w"],

            "candidate_power_w": float(
                engine.power[candidate_index]
            ),

            "final_power_w": float(
                engine.power[final_index]
            )
        }

        return final_action.copy()
