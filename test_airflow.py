import numpy as np

from core.room_config import load_config
from core.occupancy_adapter import ZONE_ORDER
from physics.airflow import (
    compute_airflow_matrix,
    total_airflow_per_zone
)

cfg = load_config("config/classroom_real.json")

airflow_matrix = compute_airflow_matrix(cfg)
target = cfg.comfort.min_airflow_ms

np.set_printoptions(precision=4, suppress=True)

print("=" * 60)
print("SRACE AIRFLOW MODEL VERIFICATION")
print("=" * 60)

print("\nNumber of fans:", cfg.n_fans)
print("Number of zones:", cfg.n_zones)
print("Airflow matrix shape:", airflow_matrix.shape)
print("Zone order:", ZONE_ORDER)

print("\nIndividual fan contributions (m/s):")

for fi, fan in enumerate(cfg.fans):
    print(f"{fan.id}: {airflow_matrix[fi]}")

# TEST 1: ALL FANS OFF

all_off = np.zeros(cfg.n_fans, dtype=bool)

airflow_off = total_airflow_per_zone(
    airflow_matrix, all_off
)

print("\nTEST 1 - ALL FANS OFF")
print("Zone airflow:", airflow_off)
print("Power: 0 W")

assert np.allclose(airflow_off, 0.0)

# TEST 2: ALL FANS ON

all_on = np.ones(cfg.n_fans, dtype=bool)

airflow_on = total_airflow_per_zone(
    airflow_matrix, all_on
)

print("\nTEST 2 - ALL FANS ON")

for zi, zone in enumerate(ZONE_ORDER):
    status = "PASS" if airflow_on[zi] >= target else "FAIL"
    print(f"{zone}: {airflow_on[zi]:.4f} m/s | {status}")

print("Power:", sum(f.power_watts for f in cfg.fans), "W")

# TEST 3: INDIVIDUAL FAN CONTROL

print("\nTEST 3 - INDIVIDUAL FAN CONTROL")

for fi, fan in enumerate(cfg.fans):

    active = np.zeros(cfg.n_fans, dtype=bool)
    active[fi] = True

    airflow = total_airflow_per_zone(
        airflow_matrix, active
    )

    covered = [
        ZONE_ORDER[zi]
        for zi in range(cfg.n_zones)
        if airflow[zi] >= target
    ]

    best_zone = int(np.argmax(airflow))

    print(
        f"{fan.id} ON"
        f" | Peak zone: {ZONE_ORDER[best_zone]}"
        f" | Peak: {airflow[best_zone]:.4f} m/s"
        f" | Covered zones: {covered}"
    )

# TEST 4: F2 AND F5 ON

active = np.array([
    fan.id in ("F2", "F5")
    for fan in cfg.fans
])

airflow_two_fans = total_airflow_per_zone(
    airflow_matrix, active
)

power_two_fans = sum(
    fan.power_watts
    for fi, fan in enumerate(cfg.fans)
    if active[fi]
)

print("\nTEST 4 - F2 AND F5 ON")

for zi, zone in enumerate(ZONE_ORDER):

    status = (
        "PASS"
        if airflow_two_fans[zi] >= target
        else "FAIL"
    )

    print(
        f"{zone}: {airflow_two_fans[zi]:.4f} m/s"
        f" | {status}"
    )

print("Power:", power_two_fans, "W")

print(
    "Zones satisfying target:",
    int(np.sum(airflow_two_fans >= target)),
    "/",
    cfg.n_zones
)

# TEST 5: INTEGER STATE VALIDATION

integer_states = active.astype(int)

integer_result = total_airflow_per_zone(
    airflow_matrix, integer_states
)

assert np.allclose(integer_result, airflow_two_fans)

print("\nTEST 5 - BINARY STATE HANDLING")
print("Boolean and integer states: PASS")

# SUMMARY

print("\n" + "=" * 60)
print("AIRFLOW FEASIBILITY SUMMARY")
print("=" * 60)

print("Target airflow:", target, "m/s")

print(
    "Minimum airflow with all fans ON:",
    round(float(airflow_on.min()), 4), "m/s"
)

print(
    "Maximum airflow with all fans ON:",
    round(float(airflow_on.max()), 4), "m/s"
)

satisfied = int(np.sum(airflow_on >= target))

print(f"Zones satisfying target: {satisfied}/{cfg.n_zones}")

if satisfied == cfg.n_zones:
    print("Airflow feasibility: PASS")
else:
    print("Airflow feasibility: FAIL")
