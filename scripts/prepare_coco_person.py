
import json
import random
import shutil
from pathlib import Path

# Project paths
ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "datasets" / "coco_person"

IMAGE_DIR = DATASET / "val2017"
ANNOTATION_FILE = DATASET / "annotations" / "instances_val2017.json"

OUTPUT = DATASET / "person_eval"

random.seed(42)

# Load COCO annotations
with open(ANNOTATION_FILE, "r", encoding="utf-8") as f:
    coco = json.load(f)

# COCO category ID for person is 1
person_category_id = next(
    cat["id"] for cat in coco["categories"]
    if cat["name"] == "person"
)

# Find images containing at least one person
person_image_ids = {
    ann["image_id"]
    for ann in coco["annotations"]
    if ann["category_id"] == person_category_id
}

eligible_images = [
    img for img in coco["images"]
    if img["id"] in person_image_ids
]

# Select 140 images deterministically
selected = random.sample(eligible_images, 140)
selected_ids = {img["id"] for img in selected}

# Create output directories
(OUTPUT / "images").mkdir(parents=True, exist_ok=True)
(OUTPUT / "labels").mkdir(parents=True, exist_ok=True)

# Copy images and convert annotations
annotations_by_image = {}

for ann in coco["annotations"]:
    if (
        ann["image_id"] in selected_ids
        and ann["category_id"] == person_category_id
    ):
        annotations_by_image.setdefault(
            ann["image_id"], []
        ).append(ann)

for img in selected:
    filename = img["file_name"]
    shutil.copy2(
        IMAGE_DIR / filename,
        OUTPUT / "images" / filename
    )

    width = img["width"]
    height = img["height"]

    label_file = OUTPUT / "labels" / (
        Path(filename).stem + ".txt"
    )

    with open(label_file, "w", encoding="utf-8") as f:
        for ann in annotations_by_image[img["id"]]:
            x, y, w, h = ann["bbox"]

            # Convert COCO xywh to YOLO normalized xywh
            xc = (x + w / 2) / width
            yc = (y + h / 2) / height
            nw = w / width
            nh = h / height

            f.write(
                f"0 {xc:.6f} {yc:.6f} "
                f"{nw:.6f} {nh:.6f}\n"
            )

print("Dataset preparation completed!")
print("Images selected:", len(selected))
print("Person annotations:", sum(
    len(v) for v in annotations_by_image.values()
))
print("Output directory:", OUTPUT)
