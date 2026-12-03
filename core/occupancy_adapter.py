
"""
occupancy_adapter.py

Connects camera-based occupancy counts to the
SRACE physics and optimization engines.

Supports:
- Live YOLO occupancy dictionaries
- Previously saved occupancy CSV files
- Row-major physics zone ordering
"""

import csv
from pathlib import Path

import numpy as np

from core.room_config import load_config


# -----------------------------------------
# CONFIGURATION
# -----------------------------------------

CONFIG_PATH = Path("config/classroom_real.json")

OCCUPANCY_CSV = Path(
    "runs/airc/zone_occupancy/zone_occupancy.csv"
)

# Physics index -> Camera zone label

ZONE_ORDER = (
    "Z3",
    "Z6",
    "Z2",
    "Z5",
    "Z1",
    "Z4"
)


# -----------------------------------------
# VALIDATE ROOM CONFIGURATION
# -----------------------------------------

def validate_config(config):

    if (
        config.n_zone_rows != 3
        or config.n_zone_cols != 2
    ):
        raise ValueError(
            "Occupancy adapter requires a "
            "3-row, 2-column room configuration."
        )

    if config.n_zones != len(ZONE_ORDER):
        raise ValueError("Zone count mismatch.")


# -----------------------------------------
# CONVERT CAMERA COUNTS TO PHYSICS ARRAY
# -----------------------------------------

def counts_to_occupancy(counts):

    occupancy = []

    for zone in ZONE_ORDER:

        if zone not in counts:
            raise ValueError(
                f"Missing occupancy zone: {zone}"
            )

        count = int(counts[zone])

        if count < 0:
            raise ValueError(
                f"Negative occupancy in {zone}"
            )

        occupancy.append(count)

    return np.array(
        occupancy,
        dtype=np.int32
    )


# -----------------------------------------
# CONVERT PHYSICS ARRAY TO CAMERA COUNTS
# -----------------------------------------

def occupancy_to_counts(occupancy):

    if len(occupancy) != len(ZONE_ORDER):
        raise ValueError(
            "Expected exactly six occupancy values."
        )

    return {
        zone: int(occupancy[index])
        for index, zone in enumerate(ZONE_ORDER)
    }


# -----------------------------------------
# LOAD SAVED OCCUPANCY DATA
# -----------------------------------------

def load_occupancy_csv(csv_path=OCCUPANCY_CSV):

    csv_path = Path(csv_path)

    if not csv_path.exists():
        raise FileNotFoundError(
            f"Occupancy CSV not found: {csv_path}"
        )

    records = []

    with open(
        csv_path,
        "r",
        newline="",
        encoding="utf-8"
    ) as file:

        reader = csv.DictReader(file)

        for row in reader:

            occupancy = counts_to_occupancy(row)

            total_inside = int(occupancy.sum())

            outside = int(row["outside"])

            total_detected = int(
                row["total_detected"]
            )

            if total_inside != int(
                row["total_occupancy"]
            ):
                raise ValueError(
                    f"Occupancy mismatch: {row['image']}"
                )

            if total_inside + outside != total_detected:
                raise ValueError(
                    f"Detection mismatch: {row['image']}"
                )

            records.append({
                "image": row["image"],
                "occupancy": occupancy,
                "total_occupancy": total_inside,
                "outside": outside,
                "total_detected": total_detected
            })

    return records


# -----------------------------------------
# PRINT OCCUPANCY GRID
# -----------------------------------------

def print_occupancy_grid(occupancy):

    grid = np.asarray(occupancy).reshape(3, 2)

    print("\nPhysics occupancy grid:")
    print("Far end")
    print("+-------------+-------------+")

    for row in range(3):

        left = ZONE_ORDER[row * 2]
        right = ZONE_ORDER[row * 2 + 1]

        print(
            f"| {left}: {grid[row, 0]:<7}"
            f"| {right}: {grid[row, 1]:<7}|"
        )

        print("+-------------+-------------+")

    print("Camera side")


# -----------------------------------------
# TEST INTEGRATION
# -----------------------------------------

def main():

    print("=" * 60)
    print("SRACE OCCUPANCY INTEGRATION")
    print("=" * 60)

    config = load_config(CONFIG_PATH)

    validate_config(config)

    print("\nRoom configuration validated.")
    print("Number of zones:", config.n_zones)
    print("Number of fans:", config.n_fans)
    print("Number of lights:", config.n_lights)

    records = load_occupancy_csv()

    if not records:
        raise ValueError("Occupancy CSV is empty.")

    print("\nOccupancy records loaded:", len(records))

    first = records[0]

    occupancy = first["occupancy"]

    print("\nSample image:", first["image"])

    print(
        "Camera counts:",
        occupancy_to_counts(occupancy)
    )

    print("Physics occupancy array:", occupancy)

    print("Array shape:", occupancy.shape)

    print(
        "Total room occupancy:",
        first["total_occupancy"]
    )

    print("Outside detections:", first["outside"])

    print_occupancy_grid(occupancy)

    # -------------------------------------
    # VERIFY COMPLETE DATASET
    # -------------------------------------

    occupancy_matrix = np.stack([
        record["occupancy"]
        for record in records
    ])

    zone_totals = occupancy_matrix.sum(axis=0)

    print("\n" + "=" * 60)
    print("DATASET OCCUPANCY SUMMARY")
    print("=" * 60)

    print("Occupancy matrix shape:", occupancy_matrix.shape)

    print(
        "Total room occupancy:",
        int(occupancy_matrix.sum())
    )

    print(
        "Mean room occupancy:",
        round(
            float(
                occupancy_matrix.sum(axis=1).mean()
            ),
            3
        )
    )

    print(
        "Total outside detections:",
        sum(record["outside"] for record in records)
    )

    print("\nZone totals in physics order:")

    for index, zone in enumerate(ZONE_ORDER):

        print(
            f"Index {index} | "
            f"{zone} | "
            f"Total: {zone_totals[index]}"
        )

    print("\nOccupancy integration successful!")


if __name__ == "__main__":
    main()

