"""
SRACE-v3 reinforcement learning environment tests.
"""

import numpy as np

from stable_baselines3.common.env_checker import (
    check_env
)

from ml.gym_env import (
    SRACEEnv,
    MAX_STEPS,
    TICK_SECONDS
)


def passed(number, description):

    print(f"[PASS {number:02d}] {description}")


print("=" * 65)
print("SRACE-v3 RL ENVIRONMENT VERIFICATION")
print("=" * 65)


env = SRACEEnv()

off = np.zeros(12, dtype=np.int8)
on = np.ones(12, dtype=np.int8)


# TEST 1: Gymnasium compatibility.

check_env(env, warn=True)

passed(1, "Stable-Baselines3 environment checker")


# TEST 2: Observation and action dimensions.

obs, _ = env.reset(seed=42)

assert obs.shape == (42,)
assert env.action_space.shape == (12,)
assert env.observation_space.contains(obs)
assert env.max_power == 690.0

print("Observation shape:", obs.shape)
print("Action shape:", env.action_space.shape)
print("Maximum power:", env.max_power)

passed(2, "Observation and action dimensions")


# TEST 3: Empty room, all appliances OFF.

empty = SRACEEnv(scenario="empty")

empty.reset(seed=42)

_, reward_off, _, _, info = empty.step(off)

assert np.isclose(reward_off, 0.0)
assert info["total_power_w"] == 0.0
assert info["feasible"]

passed(3, "Empty room all-OFF reward")


# TEST 4: Empty room, all appliances ON.

empty.reset(seed=42)

_, reward_on, _, _, info = empty.step(on)

assert reward_on < reward_off
assert info["total_power_w"] == 690.0

print("Empty room OFF reward:", reward_off)
print("Empty room ON reward:", reward_on)

passed(4, "Unnecessary energy consumption penalized")


# TEST 5: Full room, all appliances OFF.

full = SRACEEnv(scenario="full")

full.reset(seed=42)

_, reward_off, _, _, info = full.step(off)

assert not info["feasible"]
assert info["n_served"] == 0
assert info["reward_components"]["airflow"] > 0
assert info["reward_components"]["lighting"] > 0

passed(5, "Occupied-room service deficits detected")


# TEST 6: Full room, all appliances ON.

full.reset(seed=42)

_, reward_on, _, _, info = full.step(on)

assert info["feasible"]
assert info["n_served"] == 6
assert reward_on > reward_off

print("Full room OFF reward:", reward_off)
print("Full room ON reward:", reward_on)

passed(6, "Reward favors occupied-room service")


# TEST 7: Temperature and CO2 independence.

full.reset(seed=42)

_, _, _, _, off_info = full.step(off)

full.reset(seed=42)

_, _, _, _, on_info = full.step(on)

np.testing.assert_allclose(
    off_info["actual_temps"],
    on_info["actual_temps"]
)

np.testing.assert_allclose(
    off_info["co2"],
    on_info["co2"]
)

assert np.all(
    on_info["effective_temps"]
    <= off_info["effective_temps"]
)

passed(7, "Correct thermal and CO2 physics")


# TEST 8: Energy integration.

full.reset(seed=42)

_, _, _, _, info = full.step(on)

expected_wh = 690.0 * TICK_SECONDS / 3600.0

assert np.isclose(
    info["energy_wh"],
    expected_wh
)

print("Energy per all-ON step:", expected_wh, "Wh")

passed(8, "Power-to-energy conversion")


# TEST 9: Switching cost.

full.reset(seed=42)

_, _, _, _, first = full.step(on)

_, _, _, _, second = full.step(on)

assert first["switches"] == 12
assert second["switches"] == 0

assert np.isclose(
    first["reward_components"]["switching"],
    1.0
)

assert np.isclose(
    second["reward_components"]["switching"],
    0.0
)

passed(9, "Appliance switching penalty")


# TEST 10: Dynamic occupancy reproducibility.

dynamic = SRACEEnv(scenario="dynamic")

dynamic.reset(seed=123)

trajectory_a = (
    dynamic.occupancy_trajectory.copy()
)

dynamic.reset(seed=123)

trajectory_b = (
    dynamic.occupancy_trajectory.copy()
)

np.testing.assert_array_equal(
    trajectory_a,
    trajectory_b
)

assert np.any(
    np.diff(trajectory_a, axis=0) != 0
)

assert trajectory_a.min() >= 0
assert trajectory_a.max() <= 8

passed(10, "Dynamic occupancy and reproducibility")


# TEST 11: Identical trajectories across controllers.

a = SRACEEnv(scenario="dynamic")
b = SRACEEnv(scenario="dynamic")

a.reset(seed=456)
b.reset(seed=456)

for _ in range(50):

    _, _, _, _, info_a = a.step(on)
    _, _, _, _, info_b = b.step(off)

    np.testing.assert_array_equal(
        info_a["occupancy"],
        info_b["occupancy"]
    )

    np.testing.assert_allclose(
        info_a["actual_temps"],
        info_b["actual_temps"]
    )

    np.testing.assert_allclose(
        info_a["co2"],
        info_b["co2"]
    )

passed(11, "Fair controller comparison conditions")


# TEST 12: Complete 30-minute episode.

full.reset(seed=42)

total_reward = 0.0

for step in range(MAX_STEPS):

    obs, reward, terminated, truncated, info = (
        full.step(on)
    )

    assert full.observation_space.contains(obs)
    assert np.isfinite(reward)
    assert not terminated
    assert info["feasible"]

    assert truncated == (
        step == MAX_STEPS - 1
    )

    total_reward += reward

expected_energy = (
    690.0 * MAX_STEPS
    * TICK_SECONDS / 3600.0
)

assert np.isclose(
    info["cumulative_energy_wh"],
    expected_energy
)

assert info["cumulative_switches"] == 12

print("\nFull episode summary:")
print("Steps:", MAX_STEPS)
print("Duration:", MAX_STEPS * TICK_SECONDS / 60, "min")
print("Total reward:", round(total_reward, 4))
print("Energy:", round(info["cumulative_energy_wh"], 4), "Wh")
print("Switches:", info["cumulative_switches"])
print("Final mean CO2:", round(info["avg_co2"], 2), "ppm")
print("Ventilation warning:", info["ventilation_warning"])

passed(12, "Complete episode and cumulative metrics")

print("\n" + "=" * 65)
print("ALL 12 RL ENVIRONMENT TESTS PASSED")
print("=" * 65)
