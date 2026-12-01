from ultralytics import YOLO
from pathlib import Path
import math

model = YOLO(
    "runs/detect/runs/airc/yolov8n_classroom/weights/best.pt"
)

image_dir = Path("datasets/airc_person/images/test")
label_dir = Path("datasets/airc_person/labels/test")

thresholds = [0.15, 0.25, 0.35, 0.45, 0.55]

for threshold in thresholds:
    errors = []

    for result in model.predict(
        source=str(image_dir),
        conf=threshold,
        imgsz=640,
        device="cpu",
        stream=True,
        verbose=False
    ):
        name = Path(result.path).stem
        label = label_dir / f"{name}.txt"

        actual = sum(
            1 for line in label.read_text().splitlines()
            if line.strip()
        )

        predicted = len(result.boxes) if result.boxes is not None else 0

        errors.append(predicted - actual)

    mae = sum(abs(e) for e in errors) / len(errors)
    rmse = math.sqrt(sum(e * e for e in errors) / len(errors))
    exact = sum(e == 0 for e in errors) / len(errors) * 100

    print(
        f"Confidence={threshold:.2f} | "
        f"MAE={mae:.3f} | "
        f"RMSE={rmse:.3f} | "
        f"Exact match={exact:.2f}%"
    )