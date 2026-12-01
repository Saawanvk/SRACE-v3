import zipfile
import os
import random
from pathlib import Path

import numpy as np

ZIP_PATH = os.path.expandvars(
    r"%USERPROFILE%\Downloads\AIRC-SMARTCLASS A Multi-Modal Classroom Dataset fo.zip"
)

ROOT = "AIRC-SMARTCLASS A Multi-Modal Classroom Dataset fo/Data/"
OUTPUT = Path("datasets/airc_person")

SPLITS = {
    "train": {
        "sequences": [f"{i:03d}" for i in range(1, 13)],
        "per_sequence": 30,
    },
    "val": {
        "sequences": ["013", "014"],
        "per_sequence": 25,
    },
    "test": {
        "sequences": ["015", "016", "017"],
        "per_sequence": 25,
    },
}

random.seed(42)


def get_person_labels(content):
    result = []

    for line in content.decode("utf-8").splitlines():
        parts = line.split()

        if len(parts) == 5 and parts[0] == "0":
            result.append("0 " + " ".join(parts[1:]))

    return result


with zipfile.ZipFile(ZIP_PATH) as z:
    for split, config in SPLITS.items():

        image_dir = OUTPUT / "images" / split
        label_dir = OUTPUT / "labels" / split

        image_dir.mkdir(parents=True, exist_ok=True)
        label_dir.mkdir(parents=True, exist_ok=True)

        selected = []

        for sequence in config["sequences"]:
            prefix = ROOT + f"Labels/{sequence}/"

            files = sorted(
                n for n in z.namelist()
                if n.startswith(prefix) and n.endswith(".txt")
            )

            valid = []

            for label_file in files:
                image_file = (
                    ROOT + f"Frames/{sequence}/"
                    + Path(label_file).stem + ".jpg"
                )

                if image_file not in z.namelist():
                    continue

                person_labels = get_person_labels(z.read(label_file))

                if person_labels:
                    valid.append(
                        (image_file, label_file, person_labels)
                    )

            count = min(config["per_sequence"], len(valid))

            if count == 0:
                continue

            indices = np.linspace(
                0, len(valid) - 1, count, dtype=int
            )

            selected.extend(valid[i] for i in sorted(set(indices)))

        for image_file, label_file, person_labels in selected:
            filename = Path(image_file).name

            (image_dir / filename).write_bytes(z.read(image_file))

            (label_dir / f"{Path(filename).stem}.txt").write_text(
                "\n".join(person_labels),
                encoding="utf-8"
            )

        print(f"{split}: {len(selected)} images prepared")

print("\nDataset preparation complete.")