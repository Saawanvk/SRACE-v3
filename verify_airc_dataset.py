from pathlib import Path
from PIL import Image

root = Path("datasets/airc_person")

for split in ["train", "val", "test"]:
    images = list((root / "images" / split).glob("*.jpg"))
    labels = list((root / "labels" / split).glob("*.txt"))

    image_stems = {p.stem for p in images}
    label_stems = {p.stem for p in labels}

    missing_labels = image_stems - label_stems
    missing_images = label_stems - image_stems

    invalid = 0
    boxes = 0

    for label in labels:
        for line in label.read_text().splitlines():
            parts = line.split()

            if len(parts) != 5:
                invalid += 1
                continue

            cls, x, y, w, h = map(float, parts)

            if cls != 0 or not all(
                0 <= v <= 1 for v in [x, y, w, h]
            ) or w <= 0 or h <= 0:
                invalid += 1

            boxes += 1

    print(f"\n{split.upper()}")
    print("Images:", len(images))
    print("Labels:", len(labels))
    print("Missing labels:", len(missing_labels))
    print("Missing images:", len(missing_images))
    print("Person boxes:", boxes)
    print("Invalid annotations:", invalid)

print("\nVerification complete.")