
import cv2
import numpy as np
from ultralytics import YOLO

# -----------------------------------------
# CONFIGURATION
# -----------------------------------------

MODEL_PATH = r"runs/detect/runs/airc/yolov8n_classroom/weights/best.pt"

SOURCE = r"C:\Users\Saawan V Krishnam\srace-v2\datasets\airc_person\images\test\015_0001.jpg"

CONFIDENCE = 0.25

# Original CCTV reference image dimensions
REFERENCE_WIDTH = 1025
REFERENCE_HEIGHT = 586


# -----------------------------------------
# SIX PERSPECTIVE ZONES
# Coordinates based on reference image
# -----------------------------------------

ZONES = {
    # Back row
    "Z3": [
        (390, 75), (520, 75),
        (520, 220), (280, 220)
    ],

    "Z6": [
        (520, 75), (650, 75),
        (755, 220), (520, 220)
    ],

    # Middle row
    "Z2": [
        (280, 220), (520, 220),
        (520, 370), (170, 370)
    ],

    "Z5": [
        (520, 220), (755, 220),
        (850, 370), (520, 370)
    ],

    # Front row
    "Z1": [
        (170, 370), (520, 370),
        (520, 570), (95, 570)
    ],

    "Z4": [
        (520, 370), (850, 370),
        (925, 570), (520, 570)
    ]
}


COLORS = {
    "Z1": (30, 120, 255),
    "Z2": (50, 200, 50),
    "Z3": (200, 50, 200),
    "Z4": (255, 120, 30),
    "Z5": (0, 200, 255),
    "Z6": (255, 200, 0)
}


# -----------------------------------------
# INITIALIZE MODEL
# -----------------------------------------

model = YOLO(MODEL_PATH)

print("Model loaded successfully!")
print("Model classes:", model.names)


# -----------------------------------------
# CONVERT REFERENCE COORDINATES TO PIXELS
# -----------------------------------------

def get_zone_polygons(width, height):

    polygons = {}

    scale_x = width / REFERENCE_WIDTH
    scale_y = height / REFERENCE_HEIGHT

    for zone_name, points in ZONES.items():

        pixel_points = [
            (
                int(x * scale_x),
                int(y * scale_y)
            )
            for x, y in points
        ]

        polygons[zone_name] = np.array(
            pixel_points,
            dtype=np.int32
        )

    return polygons


# -----------------------------------------
# FIND WHICH ZONE CONTAINS A PERSON
# -----------------------------------------

def assign_zone(x, y, polygons):

    for zone_name, polygon in polygons.items():

        result = cv2.pointPolygonTest(
            polygon,
            (float(x), float(y)),
            False
        )

        if result >= 0:
            return zone_name

    return "OUTSIDE"


# -----------------------------------------
# PROCESS FRAME
# -----------------------------------------

def process_frame(frame):

    height, width = frame.shape[:2]

    # Generate polygons
    polygons = get_zone_polygons(width, height)

    # Run YOLO on original frame
    result = model.predict(
        frame,
        conf=CONFIDENCE,
        verbose=False
    )[0]

    # Initialize occupancy counters
    counts = {
        zone: 0 for zone in ZONES
    }

    counts["OUTSIDE"] = 0

    detections = []

    # -------------------------------------
    # PROCESS PERSON DETECTIONS
    # -------------------------------------

    if result.boxes is not None:

        for box in result.boxes:

            class_id = int(box.cls[0])

            class_name = str(
                model.names[class_id]
            ).lower()

            if class_name != "person":
                continue

            x1, y1, x2, y2 = map(
                int,
                box.xyxy[0].tolist()
            )

            # Bottom-centre representative point
            cx = (x1 + x2) // 2
            cy = y2

            # Determine zone
            zone = assign_zone(
                cx, cy, polygons
            )

            counts[zone] += 1

            detections.append(
                (x1, y1, x2, y2, cx, cy, zone)
            )

    # -------------------------------------
    # DRAW ZONE OVERLAYS
    # -------------------------------------

    overlay = frame.copy()

    for zone_name, polygon in polygons.items():

        cv2.fillPoly(
            overlay,
            [polygon],
            COLORS[zone_name]
        )

    frame = cv2.addWeighted(
        overlay,
        0.20,
        frame,
        0.80,
        0
    )

    # -------------------------------------
    # DRAW ZONE BOUNDARIES
    # -------------------------------------

    for zone_name, polygon in polygons.items():

        cv2.polylines(
            frame,
            [polygon],
            True,
            COLORS[zone_name],
            2
        )

        center = np.mean(
            polygon,
            axis=0
        ).astype(int)

        cv2.putText(
            frame,
            zone_name,
            tuple(center),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2
        )

    # -------------------------------------
    # DRAW PERSON DETECTIONS
    # -------------------------------------

    for x1, y1, x2, y2, cx, cy, zone in detections:

        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2
        )

        cv2.circle(
            frame,
            (cx, cy),
            5,
            (0, 0, 255),
            -1
        )

        cv2.putText(
            frame,
            zone,
            (x1, max(y1 - 8, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2
        )

    # -------------------------------------
    # DISPLAY OCCUPANCY COUNTS
    # -------------------------------------

    total = sum(
        counts[zone] for zone in ZONES
    )

    cv2.rectangle(
        frame,
        (10, 10),
        (250, 220),
        (25, 25, 25),
        -1
    )

    cv2.putText(
        frame,
        f"Total Occupancy: {total}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2
    )

    for i, zone_name in enumerate(ZONES):

        text = f"{zone_name}: {counts[zone_name]}"

        cv2.putText(
            frame,
            text,
            (20, 72 + i * 23),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1
        )

    cv2.putText(
        frame,
        f"Outside: {counts['OUTSIDE']}",
        (20, 72 + len(ZONES) * 23),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        1
    )

    return frame, counts


# -----------------------------------------
# IMAGE / VIDEO / WEBCAM INPUT
# -----------------------------------------

def main():

    if isinstance(SOURCE, int):

        cap = cv2.VideoCapture(SOURCE)

    else:

        image = cv2.imread(SOURCE)

        if image is not None:

            output, counts = process_frame(image)

            print("\nZone occupancy:")

            for zone, count in counts.items():
                print(f"{zone}: {count}")

            cv2.imshow(
                "SRACE - 6 Zone Occupancy",
                output
            )

            cv2.waitKey(0)
            cv2.destroyAllWindows()

            return

        cap = cv2.VideoCapture(SOURCE)

    if not cap.isOpened():

        print("Error: Could not open input source.")
        return

    while True:

        ret, frame = cap.read()

        if not ret:
            break

        output, counts = process_frame(frame)

        cv2.imshow(
            "SRACE - 6 Zone Occupancy",
            output
        )

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
