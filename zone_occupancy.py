
import cv2
import csv
from pathlib import Path

from zone_mapping import process_frame, ZONES

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

IMAGE_DIR = Path("datasets/airc_person/images/test")

OUTPUT_DIR = Path("runs/airc/zone_occupancy")

ANNOTATED_DIR = OUTPUT_DIR / "annotated"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
ANNOTATED_DIR.mkdir(parents=True, exist_ok=True)

CSV_PATH = OUTPUT_DIR / "zone_occupancy.csv"

# --------------------------------------------------
# PROCESS TEST DATASET
# --------------------------------------------------

def main():

    if not IMAGE_DIR.exists():
        print("Error: Test image directory not found.")
        return

    image_files = sorted([
        path for path in IMAGE_DIR.iterdir()
        if path.suffix.lower() in (
            ".jpg", ".jpeg", ".png"
        )
    ])

    if not image_files:
        print("Error: No test images found.")
        return

    csv_rows = []

    zone_totals = {
        zone: 0 for zone in ZONES
    }

    total_detected = 0
    total_inside = 0
    total_outside = 0

    print("\n" + "=" * 60)
    print("SRACE - SIX ZONE OCCUPANCY EVALUATION")
    print("=" * 60)

    print(f"Test images found: {len(image_files)}")
    print(f"Number of zones: {len(ZONES)}")
    print()

    # ----------------------------------------------
    # PROCESS EACH IMAGE
    # ----------------------------------------------

    for index, image_path in enumerate(
        image_files, start=1
    ):

        image = cv2.imread(str(image_path))

        if image is None:
            print(f"Could not read: {image_path.name}")
            continue

        # Reuse calibrated YOLO mapping

        annotated, counts = process_frame(image)

        inside = sum(
            counts[zone] for zone in ZONES
        )

        outside = counts["OUTSIDE"]

        detected = inside + outside

        # ------------------------------------------
        # STORE OCCUPANCY DATA
        # ------------------------------------------

        row = {
            "image": image_path.name,
            "total_detected": detected,
            "total_occupancy": inside
        }

        for zone in ZONES:

            row[zone] = counts[zone]

            zone_totals[zone] += counts[zone]

        row["outside"] = outside

        csv_rows.append(row)

        total_detected += detected
        total_inside += inside
        total_outside += outside

        # ------------------------------------------
        # SAVE ANNOTATED IMAGE
        # ------------------------------------------

        output_path = (
            ANNOTATED_DIR /
            f"{image_path.stem}_zones.jpg"
        )

        if not cv2.imwrite(
            str(output_path), annotated
        ):
            print(f"Warning: Could not save {output_path}")

        # Save first successfully processed sample

        if len(csv_rows) == 1:

            cv2.imwrite(
                str(OUTPUT_DIR / "zone_sample.jpg"),
                annotated
            )

        # ------------------------------------------
        # PRINT IMAGE RESULTS
        # ------------------------------------------

        print(
            f"[{index}/{len(image_files)}] "
            f"{image_path.name} | "
            f"Detected: {detected} | "
            f"Inside: {inside} | "
            + " ".join(
                f"{zone}:{counts[zone]}"
                for zone in ZONES
            )
            + f" | Outside: {outside}"
        )

    # ----------------------------------------------
    # SAVE CSV RESULTS
    # ----------------------------------------------

    if not csv_rows:

        print("No images were successfully processed.")
        return

    with open(
        CSV_PATH,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "image",
                "total_detected",
                "total_occupancy",
                *ZONES.keys(),
                "outside"
            ]
        )

        writer.writeheader()
        writer.writerows(csv_rows)

    # ----------------------------------------------
    # CALCULATE SUMMARY STATISTICS
    # ----------------------------------------------

    processed = len(csv_rows)

    assignment_rate = (
        100 * total_inside / total_detected
        if total_detected > 0
        else 0.0
    )

    average_occupancy = total_inside / processed

    # ----------------------------------------------
    # PRINT FINAL SUMMARY
    # ----------------------------------------------

    print("\n" + "=" * 60)
    print("FINAL OCCUPANCY SUMMARY")
    print("=" * 60)

    print(f"Images processed: {processed}")
    print(f"Total detections: {total_detected}")
    print(f"Total in-zone detections: {total_inside}")
    print(f"Total outside detections: {total_outside}")

    print(
        f"Average occupancy per image: "
        f"{average_occupancy:.2f}"
    )

    print(
        f"Zone assignment rate: "
        f"{assignment_rate:.2f}%"
    )

    print("\nZone-wise totals:")

    for zone, count in zone_totals.items():

        print(
            f"{zone}: {count} | "
            f"Average: {count / processed:.2f}"
        )

    print("\nOutput files:")
    print(f"CSV: {CSV_PATH}")
    print(f"Annotated images: {ANNOTATED_DIR}")
    print(f"Sample: {OUTPUT_DIR / 'zone_sample.jpg'}")

    print("\nProcessing completed successfully.")


if __name__ == "__main__":
    main()
