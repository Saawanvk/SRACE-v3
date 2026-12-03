
import cv2
import json
import numpy as np
from ultralytics import YOLO
from vision.zone_mapper import HomographyZoneMapper

# -----------------------------------------
# CONFIGURATION
# -----------------------------------------

MODEL_PATH = r"runs/detect/runs/airc/yolov8n_classroom/weights/best.pt"

SOURCE = r"datasets/airc_person/images/test/015_0001.jpg"

CALIBRATION_PATH = "config/camera_calib_airc.json"

CONFIDENCE = 0.25

REFERENCE_WIDTH = 1920
REFERENCE_HEIGHT = 1080

WINDOW_NAME = "SRACE - 6 Zone Occupancy"

# -----------------------------------------
# LOAD CAMERA CALIBRATION
# -----------------------------------------

with open(CALIBRATION_PATH, "r") as file:
    calibration = json.load(file)

mapper = HomographyZoneMapper(
    room_width=calibration["room_width"],
    room_depth=calibration["room_depth"],
    n_zone_cols=2,
    n_zone_rows=3
)

mapper.calibrate_from_points(
    calibration["calibration_points"]
)

print("Camera calibration loaded successfully!")

# -----------------------------------------
# SIX PERSPECTIVE ZONES
#
# Far end:    Z3 | Z6
# Middle:     Z2 | Z5
# Near end:   Z1 | Z4
#
# Format: (column, row)
# -----------------------------------------

ZONES = {
    "Z1": (0, 2),
    "Z2": (0, 1),
    "Z3": (0, 0),
    "Z4": (1, 2),
    "Z5": (1, 1),
    "Z6": (1, 0)
}

ZONE_INDEX_MAP = {
    0: "Z3",
    1: "Z6",
    2: "Z2",
    3: "Z5",
    4: "Z1",
    5: "Z4"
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
# INITIALIZE YOLO MODEL
# -----------------------------------------

model = YOLO(MODEL_PATH)

print("Model loaded successfully!")
print("Model classes:", model.names)

# -----------------------------------------
# GENERATE CALIBRATED ZONE POLYGONS
# -----------------------------------------

def get_zone_polygons(width, height):

    polygons = {}

    H_inv = np.linalg.inv(mapper.H)

    scale_x = width / REFERENCE_WIDTH
    scale_y = height / REFERENCE_HEIGHT

    for name, (col, row) in ZONES.items():

        x1 = col * mapper.zone_w
        x2 = (col + 1) * mapper.zone_w

        y1 = row * mapper.zone_h
        y2 = (row + 1) * mapper.zone_h

        corners = np.float32([
            [x1, y1],
            [x2, y1],
            [x2, y2],
            [x1, y2]
        ]).reshape(-1, 1, 2)

        points = cv2.perspectiveTransform(
            corners,
            H_inv
        ).reshape(-1, 2)

        points[:, 0] *= scale_x
        points[:, 1] *= scale_y

        polygons[name] = np.round(
            points
        ).astype(np.int32)

    return polygons

# -----------------------------------------
# ASSIGN PERSON TO CALIBRATED ZONE
# -----------------------------------------

def assign_zone(x, y, width, height):

    # Convert current image coordinates
    # to calibration reference coordinates

    ref_x = x * REFERENCE_WIDTH / width
    ref_y = y * REFERENCE_HEIGHT / height

    zone_index = mapper.pixel_to_zone(
        ref_x,
        ref_y
    )

    return ZONE_INDEX_MAP.get(
        zone_index,
        "OUTSIDE"
    )

# -----------------------------------------
# PROCESS FRAME
# -----------------------------------------

def process_frame(frame):

    height, width = frame.shape[:2]

    polygons = get_zone_polygons(
        width,
        height
    )

    # Run YOLO on the original image

    result = model.predict(
        source=frame,
        conf=CONFIDENCE,
        classes=[0],
        verbose=False
    )[0]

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

            confidence = float(box.conf[0])

            # Bottom-centre representative point

            cx = (x1 + x2) // 2
            cy = y2

            # Perspective-corrected zone assignment

            zone = assign_zone(
                cx,
                cy,
                width,
                height
            )

            counts[zone] += 1

            detections.append(
                (
                    x1, y1, x2, y2,
                    cx, cy,
                    zone, confidence
                )
            )

    # -------------------------------------
    # DRAW TRANSPARENT ZONE OVERLAYS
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
    # DRAW ZONE BOUNDARIES AND LABELS
    # -------------------------------------

    for zone_name, polygon in polygons.items():

        cv2.polylines(
            frame,
            [polygon],
            True,
            COLORS[zone_name],
            3
        )

        center = np.mean(
            polygon,
            axis=0
        ).astype(int)

        label = f"{zone_name}: {counts[zone_name]}"

        # Black outline

        cv2.putText(
            frame,
            label,
            tuple(center),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 0),
            4
        )

        # White text

        cv2.putText(
            frame,
            label,
            tuple(center),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2
        )

    # -------------------------------------
    # DRAW PERSON DETECTIONS
    # -------------------------------------

    for detection in detections:

        (
            x1, y1, x2, y2,
            cx, cy,
            zone, confidence
        ) = detection

        if zone == "OUTSIDE":
            box_color = (0, 0, 255)
        else:
            box_color = (0, 255, 0)

        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            box_color,
            2
        )

        # Representative point

        cv2.circle(
            frame,
            (cx, cy),
            5,
            (0, 0, 255),
            -1
        )

        label = f"{zone} {confidence:.2f}"

        cv2.putText(
            frame,
            label,
            (x1, max(y1 - 8, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 0, 0),
            3
        )

        cv2.putText(
            frame,
            label,
            (x1, max(y1 - 8, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            1
        )

    # -------------------------------------
    # DISPLAY OCCUPANCY COUNTS
    # -------------------------------------

    total_inside = sum(
        counts[zone] for zone in ZONES
    )

    total_detected = len(detections)

    cv2.rectangle(
        frame,
        (10, 10),
        (330, 300),
        (25, 25, 25),
        -1
    )

    lines = [
        f"Total Detected: {total_detected}",
        f"Room Occupancy: {total_inside}",
        ""
    ]

    for zone_name in ZONES:

        lines.append(
            f"{zone_name}: {counts[zone_name]}"
        )

    lines.append(
        f"Outside: {counts['OUTSIDE']}"
    )

    for i, text in enumerate(lines):

        cv2.putText(
            frame,
            text,
            (20, 38 + i * 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2 if i < 2 else 1
        )

    return frame, counts

# -----------------------------------------
# PRINT OCCUPANCY RESULTS
# -----------------------------------------

def print_counts(counts):

    print("\nZone occupancy:")

    for zone, count in counts.items():
        print(f"{zone}: {count}")

    total_inside = sum(
        counts[zone] for zone in ZONES
    )

    print("---------------------------")
    print("Room occupancy:", total_inside)
    print("Total detected:", sum(counts.values()))
    print("Outside:", counts["OUTSIDE"])

# -----------------------------------------
# DISPLAY WINDOW
# -----------------------------------------

def create_window():

    cv2.namedWindow(
        WINDOW_NAME,
        cv2.WINDOW_NORMAL
    )

    cv2.resizeWindow(
        WINDOW_NAME,
        1280,
        720
    )

# -----------------------------------------
# IMAGE / VIDEO / WEBCAM INPUT
# -----------------------------------------

def main():

    # Check whether source is an image

    if not isinstance(SOURCE, int):

        image = cv2.imread(SOURCE)

        if image is not None:

            output, counts = process_frame(image)

            print_counts(counts)

            cv2.imwrite(
                "zone_mapping_result.jpg",
                output
            )

            print("\nOutput saved: zone_mapping_result.jpg")
            print("Press Q or ESC to exit.")

            create_window()

            cv2.imshow(
                WINDOW_NAME,
                output
            )

            while True:

                key = cv2.waitKey(30) & 0xFF

                if key in (ord("q"), ord("Q"), 27):
                    break

                if cv2.getWindowProperty(
                    WINDOW_NAME,
                    cv2.WND_PROP_VISIBLE
                ) < 1:
                    break

            cv2.destroyAllWindows()

            return

    # Video or webcam source

    cap = cv2.VideoCapture(SOURCE)

    if not cap.isOpened():

        print("Error: Could not open input source.")
        return

    create_window()

    try:

        while True:

            ret, frame = cap.read()

            if not ret:
                break

            output, counts = process_frame(frame)

            cv2.imshow(
                WINDOW_NAME,
                output
            )

            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), ord("Q"), 27):
                break

            if cv2.getWindowProperty(
                WINDOW_NAME,
                cv2.WND_PROP_VISIBLE
            ) < 1:
                break

    finally:

        cap.release()
        cv2.destroyAllWindows()

# -----------------------------------------
# ENTRY POINT
# -----------------------------------------

if __name__ == "__main__":
    main()
