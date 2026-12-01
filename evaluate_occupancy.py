from pathlib import Path
from ultralytics import YOLO
import csv
import math

# Paths
MODEL_PATH = "runs/detect/runs/airc/yolov8n_classroom/weights/best.pt"
IMAGE_DIR = Path("datasets/airc_person/images/test")
LABEL_DIR = Path("datasets/airc_person/labels/test")

OUTPUT_DIR = Path("runs/airc")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load trained model
model = YOLO(MODEL_PATH)

image_files = sorted(IMAGE_DIR.glob("*.jpg"))

results_data = []

print("Evaluating occupancy counts...")

for result in model.predict(
    source=str(IMAGE_DIR),
    imgsz=640,
    conf=0.25,
    device="cpu",
    stream=True,
    verbose=False
):
    image_name = Path(result.path).name
    label_file = LABEL_DIR / f"{Path(image_name).stem}.txt"

    # Actual person count from ground-truth annotations
    actual_count = sum(
        1 for line in label_file.read_text().splitlines()
        if line.strip()
    )

    # Predicted person count
    predicted_count = (
        len(result.boxes) if result.boxes is not None else 0
    )

    error = predicted_count - actual_count

    results_data.append({
        "image": image_name,
        "actual_count": actual_count,
        "predicted_count": predicted_count,
        "error": error,
        "absolute_error": abs(error)
    })

# Calculate metrics
errors = [row["error"] for row in results_data]
absolute_errors = [abs(e) for e in errors]

mae = sum(absolute_errors) / len(errors)

rmse = math.sqrt(
    sum(e ** 2 for e in errors) / len(errors)
)

exact_matches = sum(e == 0 for e in errors)
within_one = sum(abs(e) <= 1 for e in errors)

# Save image-wise results
csv_path = OUTPUT_DIR / "occupancy_count_results.csv"

with open(csv_path, "w", newline="") as f:
    writer = csv.DictWriter(
        f, fieldnames=results_data[0].keys()
    )
    writer.writeheader()
    writer.writerows(results_data)

# Display summary
print("\n========== OCCUPANCY EVALUATION ==========")
print("Total images:", len(results_data))
print("MAE:", round(mae, 3))
print("RMSE:", round(rmse, 3))
print("Exact count matches:", exact_matches)
print("Exact match rate:", round(exact_matches / len(errors) * 100, 2), "%")
print("Within 1 person:", within_one)
print("Within-1 rate:", round(within_one / len(errors) * 100, 2), "%")

print("\nLargest counting errors:")

for row in sorted(
    results_data,
    key=lambda x: x["absolute_error"],
    reverse=True
)[:10]:
    print(
        row["image"],
        "| Actual:", row["actual_count"],
        "| Predicted:", row["predicted_count"],
        "| Error:", row["error"]
    )

print("\nResults saved to:", csv_path)