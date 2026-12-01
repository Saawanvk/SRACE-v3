
from ultralytics import YOLO
from pathlib import Path
import cv2
import csv
import numpy as np

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

MODEL_PATH = (
    "runs/detect/runs/airc/yolov8n_classroom/weights/best.pt"
)

IMAGE_DIR = Path("datasets/airc_person/images/test")

OUTPUT_DIR = Path("runs/airc/zone_occupancy")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CONFIDENCE = 0.25

# --------------------------------------------------
# LOAD MODEL
# --------------------------------------------------

model = YOLO(MODEL_PATH)

# --------------------------------------------------
# NINE ROOM ZONES
#
# Coordinates are normalized:
# x = horizontal position / image width
# y = vertical position / image height
#
# These are initial approximate calibration points.
# Each zone is a polygon.
# --------------------------------------------------

ZONES = {
    "Z1": [(0, 0), (.40, 0), (.37, .52), (0, .52)],
    "Z2": [(.40, 0), (.61, 0), (.63, .52), (.37, .52)],
    "Z3": [(.61, 0), (1, 0), (1, .52), (.63, .52)],

    "Z4": [(0, .52), (.37, .52), (.46, .78), (0, .78)],
    "Z5": [(.37, .52), (.63, .52), (.62, .78), (.46, .78)],
    "Z6": [(.63, .52), (1, .52), (1, .78), (.62, .78)],

    "Z7": [(0, .78), (.46, .78), (.45, 1), (0, 1)],
    "Z8": [(.46, .78), (.62, .78), (.62, 1), (.45, 1)],
    "Z9": [(.62, .78), (1, .78), (1, 1), (.62, 1)]
}

COLORS = [
    (255, 80, 50),
    (200, 50, 200),
    (50, 220, 50),
    (0, 220, 255),
    (50, 50, 255),
    (255, 180, 0),
    (255, 50, 180),
    (200, 120, 50),
    (0, 150, 255)
]

# --------------------------------------------------
# CONVERT NORMALIZED POLYGONS TO IMAGE COORDINATES
# --------------------------------------------------

def get_zone_polygons(width, height):

    polygons = {}

    for name, points in ZONES.items():

        polygons[name] = np.array(
            [
                (int(x * width), int(y * height))
                for x, y in points
            ],
            dtype=np.int32
        )

    return polygons


# --------------------------------------------------
# FIND WHICH ZONE CONTAINS A PERSON
# --------------------------------------------------

def find_zone(cx, cy, polygons):

    point = (float(cx), float(cy))

    for name, polygon in polygons.items():

        inside = cv2.pointPolygonTest(
            polygon,
            point,
            False
        )

        if inside >= 0:
            return name

    return None


# --------------------------------------------------
# DRAW OCCUPANCY OVERLAY
# --------------------------------------------------

def draw_overlay(image, polygons, counts):

    overlay = image.copy()

    for index, (name, polygon) in enumerate(polygons.items()):

        color = COLORS[index]

        cv2.fillPoly(
            overlay,
            [polygon],
            color
        )

        cv2.polylines(
            image,
            [polygon],
            True,
            color,
            3
        )

        # Transparent zone shading
        image[:] = cv2.addWeighted(
            overlay,
            0.12,
            image,
            0.88,
            0
        )

        moments = cv2.moments(polygon)

        if moments["m00"] != 0:
            cx = int(moments["m10"] / moments["m00"])
            cy = int(moments["m01"] / moments["m00"])

            text = f"{name}: {counts[name]}"

            cv2.putText(
                image,
                text,
                (cx - 45, cy),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (255, 255, 255),
                4
            )

            cv2.putText(
                image,
                text,
                (cx - 45, cy),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (0, 0, 0),
                2
            )

    total = sum(counts.values())

    cv2.rectangle(
        image,
        (10, 10),
        (330, 55),
        (20, 20, 20),
        -1
    )

    cv2.putText(
        image,
        f"TOTAL OCCUPANCY: {total}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 255),
        2
    )

    return image


# --------------------------------------------------
# PROCESS TEST IMAGES
# --------------------------------------------------

csv_rows = []

image_files = sorted(IMAGE_DIR.glob("*.jpg"))

for image_path in image_files:

    image = cv2.imread(str(image_path))

    if image is None:
        continue

    height, width = image.shape[:2]

    polygons = get_zone_polygons(width, height)

    counts = {
        name: 0 for name in ZONES
    }

    result = model.predict(
        source=image,
        conf=CONFIDENCE,
        imgsz=640,
        device="cpu",
        verbose=False
    )[0]

    # Person detections
    if result.boxes is not None:

        for box in result.boxes.xyxy.cpu().numpy():

            x1, y1, x2, y2 = box

            # Bounding-box centre
            cx = (x1 + x2) / 2
            cy = (y1 + y2) / 2

            zone = find_zone(cx, cy, polygons)

            if zone is not None:
                counts[zone] += 1

    total = sum(counts.values())

    row = {
        "image": image_path.name,
        "total_occupancy": total
    }

    for zone in ZONES:
        row[zone] = counts[zone]

    csv_rows.append(row)

    # Save overlay for first image
    if image_path == image_files[0]:

        annotated = draw_overlay(
            image.copy(),
            polygons,
            counts
        )

        cv2.imwrite(
            str(OUTPUT_DIR / "zone_sample.jpg"),
            annotated
        )

    print(
        f"{image_path.name} | Total: {total} | "
        + " ".join(
            f"{zone}:{counts[zone]}" for zone in ZONES
        )
    )


# --------------------------------------------------
# SAVE CSV
# --------------------------------------------------

if csv_rows:

    with open(
        OUTPUT_DIR / "zone_occupancy.csv",
        "w",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=csv_rows[0].keys()
        )

        writer.writeheader()
        writer.writerows(csv_rows)


print("\nZone occupancy processing complete.")
print("Images processed:", len(csv_rows))
print("Overlay:", OUTPUT_DIR / "zone_sample.jpg")
print("CSV:", OUTPUT_DIR / "zone_occupancy.csv")
