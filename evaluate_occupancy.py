
import cv2
import csv
import math
from pathlib import Path

from zone_mapping import get_zone_polygons, assign_zone

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

IMAGE_DIR = Path("datasets/airc_person/images/test")
LABEL_DIR = Path("datasets/airc_person/labels/test")

PREDICTION_CSV = Path(
    "runs/airc/zone_occupancy/zone_occupancy.csv"
)

OUTPUT_DIR = Path("runs/airc/occupancy_evaluation")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

ZONES = [f"Z{i}" for i in range(1, 7)]

# --------------------------------------------------
# CALCULATE METRICS
# --------------------------------------------------

def calculate_metrics(actual, predicted):

    n = len(actual)

    if n == 0:
        return {}

    errors = [
        p - a for a, p in zip(actual, predicted)
    ]

    return {
        "samples": n,
        "actual_total": sum(actual),
        "predicted_total": sum(predicted),
        "MAE": sum(abs(e) for e in errors) / n,
        "RMSE": math.sqrt(
            sum(e ** 2 for e in errors) / n
        ),
        "mean_error": sum(errors) / n,
        "exact_match_rate": (
            100 * sum(e == 0 for e in errors) / n
        ),
        "within_one_rate": (
            100 * sum(abs(e) <= 1 for e in errors) / n
        )
    }


# --------------------------------------------------
# READ GROUND-TRUTH YOLO LABELS
# --------------------------------------------------

def get_ground_truth(label_path, width, height):

    polygons = get_zone_polygons(width, height)

    counts = {zone: 0 for zone in ZONES}
    counts["OUTSIDE"] = 0

    actual_total = 0

    for line in label_path.read_text().splitlines():

        if not line.strip():
            continue

        parts = line.split()

        if len(parts) != 5:
            raise ValueError(
                f"Invalid YOLO label: {label_path}"
            )

        class_id, xc, yc, bw, bh = map(float, parts)

        # Fine-tuned dataset: class 0 = person
        if int(class_id) != 0:
            continue

        actual_total += 1

        # Bottom-centre of ground-truth bounding box
        cx = xc * width
        cy = (yc + bh / 2) * height

        zone = assign_zone(cx, cy, width, height)

        if zone in ZONES:
            counts[zone] += 1
        else:
            counts["OUTSIDE"] += 1

    return actual_total, counts


# --------------------------------------------------
# SAVE CSV
# --------------------------------------------------

def save_csv(path, rows):

    if not rows:
        return

    with open(
        path, "w", newline="", encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=rows[0].keys()
        )

        writer.writeheader()
        writer.writerows(rows)


# --------------------------------------------------
# PRINT METRICS
# --------------------------------------------------

def print_metrics(name, metrics):

    print(f"\n{name}")
    print("-" * 45)

    for key, value in metrics.items():

        if isinstance(value, float):
            print(f"{key}: {value:.3f}")
        else:
            print(f"{key}: {value}")


# --------------------------------------------------
# MAIN EVALUATION
# --------------------------------------------------

def main():

    if not PREDICTION_CSV.exists():
        print("Prediction CSV not found.")
        print("Run python zone_occupancy.py first.")
        return

    with open(
        PREDICTION_CSV,
        newline="",
        encoding="utf-8"
    ) as file:

        predictions = list(csv.DictReader(file))

    results = []
    skipped = 0

    print("=" * 60)
    print("SRACE - OCCUPANCY ACCURACY EVALUATION")
    print("=" * 60)

    for prediction in predictions:

        image_name = prediction["image"]

        image_path = IMAGE_DIR / image_name

        label_path = (
            LABEL_DIR / f"{image_path.stem}.txt"
        )

        if not label_path.exists():
            print(f"Missing label: {label_path.name}")
            skipped += 1
            continue

        image = cv2.imread(str(image_path))

        if image is None:
            print(f"Unreadable image: {image_name}")
            skipped += 1
            continue

        height, width = image.shape[:2]

        actual_total, actual_zones = get_ground_truth(
            label_path, width, height
        )

        predicted_total = int(
            prediction["total_detected"]
        )

        actual_inside = sum(
            actual_zones[z] for z in ZONES
        )

        predicted_inside = int(
            prediction["total_occupancy"]
        )

        error = predicted_total - actual_total

        row = {
            "image": image_name,
            "actual_count": actual_total,
            "predicted_count": predicted_total,
            "error": error,
            "absolute_error": abs(error),
            "actual_inside": actual_inside,
            "predicted_inside": predicted_inside,
            "inside_error": (
                predicted_inside - actual_inside
            ),
            "actual_outside": actual_zones["OUTSIDE"],
            "predicted_outside": int(
                prediction["outside"]
            )
        }

        for zone in ZONES:

            actual = actual_zones[zone]
            predicted = int(prediction[zone])

            row[f"{zone}_actual"] = actual
            row[f"{zone}_predicted"] = predicted
            row[f"{zone}_error"] = predicted - actual

        results.append(row)

        print(
            f"{image_name} | "
            f"Actual: {actual_total} | "
            f"Predicted: {predicted_total} | "
            f"Error: {error:+d}"
        )

    if not results:
        print("No valid evaluation samples.")
        return

    # ----------------------------------------------
    # OVERALL PERSON COUNT METRICS
    # ----------------------------------------------

    overall_metrics = calculate_metrics(
        [r["actual_count"] for r in results],
        [r["predicted_count"] for r in results]
    )

    inside_metrics = calculate_metrics(
        [r["actual_inside"] for r in results],
        [r["predicted_inside"] for r in results]
    )

    summary = [
        {"region": "TOTAL", **overall_metrics},
        {"region": "INSIDE", **inside_metrics}
    ]

    print("\n" + "=" * 60)
    print("FINAL EVALUATION RESULTS")
    print("=" * 60)

    print(f"Images evaluated: {len(results)}")
    print(f"Images skipped: {skipped}")

    print_metrics(
        "OVERALL PERSON COUNT",
        overall_metrics
    )

    print_metrics(
        "CALIBRATED ROOM OCCUPANCY",
        inside_metrics
    )

    # ----------------------------------------------
    # ZONE-WISE METRICS
    # ----------------------------------------------

    print("\nZONE-WISE OCCUPANCY PERFORMANCE")
    print("-" * 60)

    for zone in ZONES:

        metrics = calculate_metrics(
            [r[f"{zone}_actual"] for r in results],
            [r[f"{zone}_predicted"] for r in results]
        )

        summary.append({
            "region": zone,
            **metrics
        })

        print(
            f"{zone} | "
            f"Actual: {metrics['actual_total']} | "
            f"Predicted: {metrics['predicted_total']} | "
            f"MAE: {metrics['MAE']:.3f} | "
            f"RMSE: {metrics['RMSE']:.3f} | "
            f"Exact: {metrics['exact_match_rate']:.2f}%"
        )

    # ----------------------------------------------
    # OUTSIDE DETECTIONS
    # ----------------------------------------------

    outside_metrics = calculate_metrics(
        [r["actual_outside"] for r in results],
        [r["predicted_outside"] for r in results]
    )

    summary.append({
        "region": "OUTSIDE",
        **outside_metrics
    })

    print_metrics("OUTSIDE REGION", outside_metrics)

    # ----------------------------------------------
    # LARGEST COUNTING ERRORS
    # ----------------------------------------------

    print("\nLARGEST COUNTING ERRORS")

    for row in sorted(
        results,
        key=lambda r: r["absolute_error"],
        reverse=True
    )[:10]:

        print(
            f"{row['image']} | "
            f"Actual: {row['actual_count']} | "
            f"Predicted: {row['predicted_count']} | "
            f"Error: {row['error']:+d}"
        )

    # ----------------------------------------------
    # SAVE RESULTS
    # ----------------------------------------------

    detail_path = (
        OUTPUT_DIR / "occupancy_count_results.csv"
    )

    summary_path = (
        OUTPUT_DIR / "occupancy_metrics.csv"
    )

    save_csv(detail_path, results)
    save_csv(summary_path, summary)

    print("\nResults saved:")
    print(detail_path)
    print(summary_path)

    print("\nEvaluation completed successfully.")


if __name__ == "__main__":
    main()
