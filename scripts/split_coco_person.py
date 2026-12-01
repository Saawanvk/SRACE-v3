
import random
import shutil
from pathlib import Path

# Original dataset
SOURCE = Path("datasets/coco_person/person_eval")

# New split dataset
DEST = Path("datasets/coco_person/person_split")

SEED = 42

# Split ratios: 70% train, 15% val, 15% test
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15

random.seed(SEED)

image_dir = SOURCE / "images"
label_dir = SOURCE / "labels"

images = sorted(
    p for p in image_dir.iterdir()
    if p.suffix.lower() in [".jpg", ".jpeg", ".png"]
)

# Keep only images that have matching label files
valid_images = [
    img for img in images
    if (label_dir / f"{img.stem}.txt").exists()
]

if len(valid_images) != 140:
    raise ValueError(
        f"Expected 140 matched images, found {len(valid_images)}"
    )

random.shuffle(valid_images)

n = len(valid_images)
train_end = int(n * TRAIN_RATIO)
val_end = train_end + int(n * VAL_RATIO)

splits = {
    "train": valid_images[:train_end],
    "val": valid_images[train_end:val_end],
    "test": valid_images[val_end:]
}

for split_name, split_images in splits.items():
    out_images = DEST / "images" / split_name
    out_labels = DEST / "labels" / split_name

    out_images.mkdir(parents=True, exist_ok=True)
    out_labels.mkdir(parents=True, exist_ok=True)

    for img in split_images:
        label = label_dir / f"{img.stem}.txt"

        shutil.copy2(img, out_images / img.name)
        shutil.copy2(label, out_labels / label.name)

    print(f"{split_name}: {len(split_images)} images")

print("\nDataset split completed!")
print(f"Output: {DEST.resolve()}")
