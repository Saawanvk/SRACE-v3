import numpy as np

from core.room_config import load_config
from core.occupancy_adapter import ZONE_ORDER
from physics.lighting import (
    compute_lux_matrix,
    total_lux_per_zone,
    WORKING_PLANE_HEIGHT
)

cfg = load_config("config/classroom_real.json")

lux_matrix = compute_lux_matrix(cfg)
target = cfg.comfort.target_lux
ambient = 50.0

np.set_printoptions(precision=2, suppress=True)

print("=" * 60)
print("SRACE LIGHTING MODEL VERIFICATION")
print("=" * 60)

print("\nNumber of lights:", cfg.n_lights)
print("Number of zones:", cfg.n_zones)
print("Working plane height:", WORKING_PLANE_HEIGHT, "m")
print("Lux matrix shape:", lux_matrix.shape)
print("Zone order:", ZONE_ORDER)

print("\nIndividual light contributions (lux):")

for li, light in enumerate(cfg.lights):
    print(f"{light.id}: {lux_matrix[li]}")

# TEST 1: ALL LIGHTS OFF

all_off = np.zeros(cfg.n_lights, dtype=bool)

lux_off = total_lux_per_zone(
    lux_matrix, all_off, ambient
)

print("\nTEST 1 - ALL LIGHTS OFF")
print("Zone lux:", lux_off)
print("Power: 0 W")

assert np.allclose(lux_off, ambient)

# TEST 2: ALL LIGHTS ON

all_on = np.ones(cfg.n_lights, dtype=bool)

lux_on = total_lux_per_zone(
    lux_matrix, all_on, ambient
)

print("\nTEST 2 - ALL LIGHTS ON")

for zi, zone in enumerate(ZONE_ORDER):
    status = "PASS" if lux_on[zi] >= target else "FAIL"
    print(f"{zone}: {lux_on[zi]:.2f} lux | {status}")

print("Power:", sum(l.power_watts for l in cfg.lights), "W")

# TEST 3: INDIVIDUAL LIGHT CONTROL

print("\nTEST 3 - INDIVIDUAL LIGHT CONTROL")

for li, light in enumerate(cfg.lights):

    active = np.zeros(cfg.n_lights, dtype=bool)
    active[li] = True

    lux = total_lux_per_zone(
        lux_matrix, active, ambient
    )

    best_zone = int(np.argmax(lux))

    print(
        f"{light.id} ON"
        f" | Highest illumination: {ZONE_ORDER[best_zone]}"
        f" | {lux[best_zone]:.2f} lux"
    )

# TEST 4: BINARY STATE HANDLING

integer_result = total_lux_per_zone(
    lux_matrix, all_on.astype(int), ambient
)

assert np.allclose(integer_result, lux_on)

print("\nTEST 4 - BINARY STATE HANDLING")
print("Boolean and integer states: PASS")

# SUMMARY

print("\n" + "=" * 60)
print("LIGHTING FEASIBILITY SUMMARY")
print("=" * 60)

print("Target illumination:", target, "lux")

print(
    "Minimum achievable with all lights ON:",
    round(float(lux_on.min()), 2), "lux"
)

print(
    "Maximum achievable with all lights ON:",
    round(float(lux_on.max()), 2), "lux"
)

satisfied = int(np.sum(lux_on >= target))

print(f"Zones satisfying target: {satisfied}/{cfg.n_zones}")

if satisfied == cfg.n_zones:
    print("Lighting feasibility: PASS")
else:
    print("Lighting feasibility: FAIL")
