import numpy as np

from core.room_config import load_config
from core.occupancy_adapter import ZONE_ORDER

from physics.airflow import (
    compute_airflow_matrix,
    total_airflow_per_zone
)

from physics.thermal import (
    predict_temperature,
    thermal_step,
    effective_temperature,
    simulate_thermal
)

from physics.co2_model import (
    predict_co2,
    co2_step,
    simulate_co2,
    co2_generation
)


cfg = load_config("config/classroom_real.json")

airflow_matrix = compute_airflow_matrix(cfg)

np.set_printoptions(
    precision=4,
    suppress=True
)

n = cfg.n_zones

initial_temps = np.full(
    n, cfg.ambient_temp
)

initial_co2 = np.full(
    n, cfg.ambient_co2
)

print("=" * 65)
print("SRACE THERMAL AND CO2 VERIFICATION")
print("=" * 65)

print("Zone order:", ZONE_ORDER)

print(
    "Zone volume:",
    cfg.zones[0].area * cfg.ceiling_height,
    "m3"
)

# TEST 1: EMPTY ROOM

empty = np.zeros(n)

temps_empty = predict_temperature(cfg, empty)
co2_empty = predict_co2(cfg, empty)

assert np.allclose(
    temps_empty, initial_temps
)

assert np.allclose(
    co2_empty, initial_co2
)

print("\nTEST 1 - EMPTY ROOM")
print("Temperature:", temps_empty)
print("CO2:", co2_empty)
print("PASS")

# TEST 2: OCCUPANCY RESPONSE

print("\nTEST 2 - OCCUPANCY RESPONSE")
print("People | Temperature (C) | CO2 (ppm)")

for people in [0, 1, 2, 4, 6, 8]:

    occ = np.full(n, people)

    temps = predict_temperature(cfg, occ)
    co2 = predict_co2(cfg, occ)

    print(
        f"{people:6d} | "
        f"{temps[0]:15.4f} | "
        f"{co2[0]:9.4f}"
    )

assert predict_temperature(
    cfg, np.full(n, 8)
)[0] > predict_temperature(
    cfg, np.full(n, 1)
)[0]

assert predict_co2(
    cfg, np.full(n, 8)
)[0] > predict_co2(
    cfg, np.full(n, 1)
)[0]

print("PASS")

# TEST 3: CO2 UNIT CONVERSION

generation = co2_generation(
    cfg, np.ones(n)
)

print("\nTEST 3 - CO2 GENERATION")
print("One person:", generation[0], "ppm/s")

assert np.isclose(
    generation[0],
    5.0 / (cfg.zones[0].area * cfg.ceiling_height)
)

print("PASS")

# TEST 4: REAL OCCUPANCY EXAMPLE

occupancy = np.array([
    0, 0, 0, 5, 1, 3
])

actual_temps = predict_temperature(
    cfg, occupancy
)

actual_co2 = predict_co2(
    cfg, occupancy
)

print("\nTEST 4 - REAL OCCUPANCY EXAMPLE")
print("Occupancy:", occupancy)
print("Total people:", occupancy.sum())
print("Actual temperature:", actual_temps)
print("CO2:", actual_co2)

# TEST 5: FAN COMFORT EFFECT

all_off = np.zeros(
    cfg.n_fans, dtype=bool
)

all_on = np.ones(
    cfg.n_fans, dtype=bool
)

two_fans = np.array([
    fan.id in ("F2", "F5")
    for fan in cfg.fans
])

airflow_off = total_airflow_per_zone(
    airflow_matrix, all_off
)

airflow_on = total_airflow_per_zone(
    airflow_matrix, all_on
)

airflow_two = total_airflow_per_zone(
    airflow_matrix, two_fans
)

effective_off = effective_temperature(
    actual_temps, airflow_off
)

effective_on = effective_temperature(
    actual_temps, airflow_on
)

effective_two = effective_temperature(
    actual_temps, airflow_two
)

assert np.allclose(
    effective_off, actual_temps
)

assert np.all(
    effective_on <= effective_off
)

print("\nTEST 5 - FAN COMFORT EFFECT")

for zi, zone in enumerate(ZONE_ORDER):

    print(
        f"{zone} | "
        f"People: {occupancy[zi]} | "
        f"Actual: {actual_temps[zi]:.2f} C | "
        f"Fans OFF: {effective_off[zi]:.2f} C | "
        f"Two fans: {effective_two[zi]:.2f} C | "
        f"All fans: {effective_on[zi]:.2f} C"
    )

print("PASS")

# TEST 6: MARGINAL IMPACT MATRICES

thermal_impact = simulate_thermal(
    cfg, airflow_matrix, occupancy
)

co2_reduction = simulate_co2(
    cfg, airflow_matrix, occupancy
)

assert thermal_impact.shape == (cfg.n_fans, n)
assert co2_reduction.shape == (cfg.n_fans, n)

assert np.allclose(co2_reduction, 0.0)

print("\nTEST 6 - MARGINAL IMPACT MATRICES")

print(
    "Thermal impact shape:",
    thermal_impact.shape
)

print(thermal_impact)

print(
    "CO2 reduction shape:",
    co2_reduction.shape
)

print(co2_reduction)

print("PASS")

# TEST 7: RK45 VS ANALYTICAL UPDATES

temps_fast = initial_temps.copy()
co2_fast = initial_co2.copy()

for step in range(60):

    temps_fast = thermal_step(
        cfg,
        occupancy,
        temps_fast,
        seconds=5.0
    )

    co2_fast = co2_step(
        cfg,
        occupancy,
        co2_fast,
        seconds=5.0
    )

temp_error = np.max(
    np.abs(temps_fast - actual_temps)
)

co2_error = np.max(
    np.abs(co2_fast - actual_co2)
)

print("\nTEST 7 - RK45 VS ANALYTICAL")
print("Simulated duration: 300 seconds")
print("Maximum temperature error:", temp_error)
print("Maximum CO2 error:", co2_error)

assert temp_error < 0.001
assert co2_error < 0.01

print("PASS")

# TEST 8: LONG OCCUPANCY CO2 WARNING

long_co2 = predict_co2(
    cfg,
    np.full(n, 8),
    seconds=1800
)

print("\nTEST 8 - LONG OCCUPANCY")
print("Duration: 30 minutes")
print("CO2:", long_co2)
print("Monitoring target:", cfg.comfort.max_co2_ppm)

assert np.all(
    long_co2 > cfg.comfort.max_co2_ppm
)

print("Additional outdoor ventilation required")
print("PASS")

# FINAL SUMMARY

print("\n" + "=" * 65)
print("THERMAL AND CO2 VERIFICATION SUMMARY")
print("=" * 65)

print("Thermal energy balance: PASS")
print("CO2 mass balance: PASS")
print("CO2 unit conversion: PASS")
print("Fan comfort proxy: PASS")
print("Marginal matrix dimensions: PASS")
print("RK45 and analytical consistency: PASS")
print("Long occupancy monitoring: PASS")

print("\nALL PHYSICS TESTS PASSED")
